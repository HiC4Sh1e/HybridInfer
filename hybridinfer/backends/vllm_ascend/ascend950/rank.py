"""Ascend rank binding for the pinned vLLM 0.35.0 DS41 model, without an engine."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch

from .pages import Group, Pages
from hybridinfer.models.ds41_single import DS41Single


def _layout(cfg, cache):
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager, FullAttentionManager, SlidingWindowManager,
    )
    groups = []
    for group in cache.kv_cache_groups:
        ring = issubclass(group.manager_cls, CircularBufferManager)
        if not ring and not issubclass(group.manager_cls, (FullAttentionManager, SlidingWindowManager)):
            raise ValueError("unhandled DS41 cache group")
        if group.uses_slot_mapping == ring:
            raise ValueError("unexpected DS41 slot mapping policy")
        width = group.block_table_width(cfg, cfg.model_config.max_model_len)
        groups.append(Group(group.block_size, width, ring, group.sliding_window_reach))
    return groups


def _copy_block(views, cache, index, source, dest):
    """Copy only this group's components, keeping aliased groups independent."""
    for name in cache.kv_cache_groups[index].layer_names:
        value = views[name]
        for tensor in (value if isinstance(value, (tuple, list)) else (value,)):
            if tensor is None:
                continue
            if tensor.ndim == 0 or tensor.shape[0] % cache.num_blocks:
                raise ValueError(f"cannot copy packed KV component for {name}")
            width = tensor.shape[0] // cache.num_blocks
            tensor.narrow(0, dest*width, width).copy_(tensor.narrow(0, source*width, width))


def _allocate(cfg, device, kv_bytes, draft=None):
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import (
        _pool_bytes_per_block_from_builder, get_global_kv_cache_groups,
        get_kv_cache_config_builder, get_kv_cache_configs,
    )
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches, init_attn_backend
    from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages
    import vllm_ascend.worker.v2.attn_utils as attn
    from vllm_ascend.worker.v2.utils import (
        AscendV2KVBlockZeroer, MXFPVScaleBlockZeroer, prepare_v41_source_rope,
    )

    # Use only layer descriptions, layout planning and tensor views. TP ranks
    # have the same layer set and fixed byte budget. No request or block manager.
    layers = [attn.get_kv_cache_layer_configs(cfg)]
    supported = get_supported_kv_cache_layouts(get_current_attn_backends(cfg))
    resolved = resolve_kv_cache_layout(cfg, [[item.name for item in supported]], layers[0].values())
    specs = get_global_kv_cache_groups(cfg, layers)
    cfg.adjust_dcp_kv_cache_interleave_size(specs)
    cache, = get_kv_cache_configs(cfg, layers, [kv_bytes], specs)
    cache.kv_cache_layout = resolved.name
    # The descriptors can be views of the same allocation. Charge the physical
    # block stride selected by the planner exactly once per global block.
    stride = _pool_bytes_per_block_from_builder(get_kv_cache_config_builder(cfg), cfg, cache.kv_cache_groups)
    if stride <= 0 or cache.num_blocks * stride > kv_bytes:
        raise MemoryError("planned KV tensors exceed the rank budget")
    cfg.cache_config.num_gpu_blocks = cache.num_blocks
    groups, _, sizes = init_attn_backend(cache, cfg, device, draft_layer_names=draft.names if draft else None)
    if draft:
        draft.bind(cfg, device, cache, sizes)
    layout = _layout(cfg, cache)
    flat = [item for group in groups for item in group]
    builders = groups + (draft.groups if draft else [])
    attn.initialize_kernel_block_table_buffers((item for row in builders for item in row),
                                               2, [g.width for g in layout])
    forward = cfg.compilation_config.static_forward_context
    tensors = attn.allocate_kv_cache_main(cache, device, resolved, sizes)
    bind_kv_caches(tensors, forward, cache, cfg, flat)
    prepare_v41_source_rope(SimpleNamespace(attn_groups=builders))
    zeroer = AscendV2KVBlockZeroer(device, attn_groups_iter=iter(flat), kernel_block_sizes=sizes,
                                  static_forward_context=forward, num_blocks=cache.num_blocks)
    scales = MXFPScalePages(forward.values(), cache.num_blocks)
    if scales.layouts:
        zeroer = MXFPVScaleBlockZeroer(zeroer, scales)
    pages = Pages(layout, cache.num_blocks, cfg.model_config.max_model_len, device, zeroer.zero_block_ids,
                  copy_block=lambda *args: _copy_block(tensors, cache, *args),
                  max_step=cfg.scheduler_config.max_num_batched_tokens)
    return cache, groups, pages


class RoundMetadata:
    """Bind vLLM 0.35's T6 replay plan and its deferred jobs to a single Direct graph.

    The runner normally replays a captured target graph after updating inputs.
    In Direct, the same Python function is itself run on warmup and capture.
    run_build's hit only refreshes slot/sequence inputs. Its QLI and MQSMLA
    tasks still have to be submitted, waited and joined *in* our graph.
    """

    def __init__(self, producer, stable):
        self.producer, self.stable = producer, stable
        self.plan = None
        self.jobs = ()
        self.builds = self.reused = 0

    def run_build(self, fn, **kwargs):
        worker = self.producer
        cache = worker._replay_cache
        if worker._tasks or worker.executor.submission_in_flight:
            raise RuntimeError("T6 metadata producer has not retired")
        if not self.stable:
            # Never cache graph-local pointers from a transient preparation.
            cache.reset()
        metadata = worker.run_build(fn, **kwargs)
        plan = cache._plan
        self.builds += 1
        if plan is not None and plan is self.plan:
            if (plan.metadata is not metadata or worker._tasks or not self.jobs
                    or worker.executor.submission_in_flight):
                raise RuntimeError("unexpected T6 metadata replay state")
            # Tasks close over the plan's stable inputs and persistent builder
            # buffers. Only restore them on an identity match, never by shape.
            worker._tasks = self.jobs
            self.reused += 1
        else:
            if plan is not None and (plan.metadata is not metadata or not worker._tasks):
                raise RuntimeError("unbound T6 metadata jobs")
            self.plan = plan
            self.jobs = tuple(worker._tasks) if plan is not None else ()
        return metadata

    def begin_forward(self):
        self.producer.begin_forward()

    def finish(self):
        self.producer.finish()


@contextmanager
def _target_forward(producer):
    """Join the producer even if a layer bypasses its metadata or fails."""
    if producer is None:
        yield
        return
    try:
        producer.begin_forward()
        yield
    finally:
        producer.finish()


class RankTarget:
    backend = "vllm-ascend"

    def __init__(self, model, cfg, cache, groups, pages, draft=None, graphs=False, step_graphs=False, round_graph=False, context_graph=False,
                 sharded_heads=False, inline_context=False):
        self.model, self.cfg, self.cache, self.groups, self.pages = model, cfg, cache, groups, pages
        self.lookback_depth = model.token_lookback_depth
        self.paired_engram = None
        self.target_metadata = None
        self.prefill_metadata = None
        self.full_decode_context = False
        self.pinned_round = False
        self.fused_round_io = False
        self.compiled_prefill = False
        self.draft = draft
        self.graphs = {}
        self.steps = None
        self.steps_enabled = False
        self.round_forward = None
        self.inline_start = None
        if graphs:
            self.set_graphs(True)
        self.set_step_graphs(step_graphs, joint=round_graph, context=context_graph, heads=sharded_heads, inline=inline_context)

    def bind_paired_engram(self, runtime):
        # Match the stock graph producer for the immutable B1/T6 layout.
        # Dynamic lookback rows are still supplied by HybridInfer each round.
        if runtime is None or runtime.graph_inputs is None or self.lookback_depth != 3:
            raise ValueError("paired_engram requires the native DS41 TP8 two-table lookup")
        q = runtime.graph_inputs["engram_query_start_loc"]
        count = runtime.graph_inputs["engram_valid_token_count"]
        if self.steps is not None or q.shape != (2,) or count.shape != (1,):
            raise ValueError("bind a B1 Engram producer before capturing any steps")
        q.zero_()
        q[1:].fill_(6)
        count.fill_(6)
        self.paired_engram = runtime

    def _paired_inputs(self, ids, positions, history, mode):
        inputs = dict(self.paired_engram.graph_inputs, input_ids=ids, positions=positions,
                      lookback_token_ids=history)
        self.paired_engram.prepare_before_forward(self.model, mode, (), inputs)
        if "engram_lookups" not in inputs or "engram_mask" not in inputs:
            raise RuntimeError("stock Engram producer did not provide the lookup rows")
        return inputs

    def set_step_graphs(self, enabled, *, joint=False, context=False, heads=False, inline=False):
        if inline and (not joint or context):
            raise ValueError("inline_context requires round_graph without context_graph")
        if heads and not joint:
            raise ValueError("sharded_heads requires round_graph")
        if context and not joint:
            raise ValueError("context_graph requires round_graph")
        if enabled and joint:
            raise ValueError("choose either step_graphs or round_graph")
        if (enabled or joint) and not self.draft:
            raise ValueError("step_graphs requires dspark")
        if (enabled or joint) and self.steps is None:
            from .steps import StepGraphs
            self.steps = StepGraphs(self)
        self.sharded_heads = heads
        self.inline_context = inline
        self.steps_enabled = enabled
        self.round_forward = self.steps.round if joint else None
        self.context_graph = self.steps.graphs["context"] if context else None

    def set_graphs(self, enabled):
        from hybridinfer.hardware.ascend950 import TensorGraphs
        self.graphs.clear()
        if enabled:
            self.graphs["target"] = TensorGraphs(self._head, 2)
            if self.draft:
                self.graphs["draft"] = TensorGraphs(self._sample, 1)

    def graph_stats(self):
        graphs = {**self.graphs, **(self.steps.graphs if self.steps else {})}
        return {k: dict(captures=g.captures, replays=g.replays, eager=g.eager_calls)
                for k, g in graphs.items()}

    def _head(self, hidden):
        return (self._pick(self.model.compute_logits(hidden), hidden.shape[0], hidden.device),)

    def _sample(self, hidden, anchor):
        return self.draft.chain(hidden, anchor, self._pick)

    def propose(self, anchor, start):
        if start != self.pages.committed:
            raise RuntimeError("draft anchor is not at the committed frontier")
        device = self.pages.device
        ids = torch.tensor([anchor] + [self.draft.noise]*4, dtype=torch.int32, device=device)
        positions = torch.arange(start, start+5, dtype=torch.int64, device=device)
        return self.forward("draft", ids, positions, None, start, self.pages.slots(positions, start, 5), 5)

    def store_candidates(self, positions, slots, *aux):
        # The draft cache, like the target cache, is private from the cursor
        # through cursor+5. Writes do not extend the visible sequence.
        from vllm.config import set_current_vllm_config
        with set_current_vllm_config(self.cfg):
            self.draft.store(positions, slots, *aux)

    def commit_context(self, count):
        if self.inline_start is not None:
            start, self.inline_start = self.inline_start, None
            if not 1 <= count <= 6 or self.pages.committed != start + count:
                raise ValueError("inline draft frontier differs from target KV")
            return
        from vllm.config import set_current_vllm_config
        with set_current_vllm_config(self.cfg):
            self.draft.commit(count, full_graph=self.context_graph)

    def forward(self, phase, ids, positions, history, start, slots, logits):
        # Short contexts can select a different L20 candidate path. Do not
        # capture it in a graph shared with the regular long-context path.
        if self.steps_enabled and phase in ("draft", "verify") and start >= 512:
            return self.steps.run(phase, ids, positions, history, slots, logits)
        return self._execute(phase, ids, positions, history, start+ids.numel(), slots, logits)

    def _execute(self, phase, ids, positions, history, end, slots, logits, *, graph_query=None, graph_seq=None):
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata, build_attn_state

        n = ids.numel()
        captured = graph_query is not None
        lengths = np.array([end], dtype=np.int32)
        scheduled = np.array([n], dtype=np.int32)
        drafting = phase == "draft"
        valid = np.array([1], dtype=np.int32) if drafting or phase == "verify" else scheduled
        query = torch.tensor([0, n], dtype=torch.int32)
        q = graph_query if captured else query.to(ids.device)
        # In graph mode the host supplies only an upper bound. The actual
        # sequence length is derived on device from each step's positions.
        if graph_seq is not None:
            if not captured or phase != "verify" or n != 6 or self.target_metadata is None:
                raise ValueError("fixed metadata needs the T6 target producer")
            seq = graph_seq
        else:
            seq = positions[-1:].int() + 1 if captured else torch.from_numpy(lengths).to(ids.device)
        cfg = self.draft.cfg if drafting else self.cfg
        with set_current_vllm_config(cfg):
            update_cos_sin(positions)
            state = build_attn_state(cfg, lengths, 1, scheduled, valid, self.cache)
            # Eager prefill and the captured T6 graph must not share fences
            # or invalidate one another's replay plans. T5 owns neither.
            producer = self.target_metadata if captured and phase == "verify" and n == 6 else None
            if phase == "prefill" and not captured and n > 6:
                producer = self.prefill_metadata
            build = (partial(producer.run_build, build_attn_metadata)
                     if producer is not None else build_attn_metadata)
            meta = build(
                attn_groups=self.draft.groups if drafting else self.groups,
                kv_cache_config=self.cache, parallel_config=cfg.parallel_config,
                num_reqs=1, num_actual_reqs=1, num_tokens=n, num_input_tokens=n, num_actual_tokens=n,
                query_start_loc_cpu=query, query_start_loc_gpu=q, max_query_len=n, positions=positions,
                seq_lens_np=lengths, seq_lens=seq, full_graph_mode=captured,
                max_seq_len=self.pages.capacity, attn_state=state,
                is_prefilling=torch.tensor([phase == "prefill"], dtype=torch.bool),
                block_tables=self.pages.tables, slot_mappings=slots, causal=not drafting)
            mapping = build_slot_mappings_by_layer(slots, self.cache)
            # Use the stock variable-size backbone only on prefill. The two
            # static verification models keep their own T=5/6 graph executors.
            compile_chunk = self.compiled_prefill and phase == "prefill" and n > 6
            full = self.full_decode_context and captured and phase in ("draft", "verify")
            desc = BatchDescriptor(num_tokens=n) if compile_chunk or full else None
            mode = CUDAGraphMode.FULL if full else CUDAGraphMode.NONE
            with set_forward_context(meta, cfg, num_tokens=n, slot_mapping=mapping, batch_descriptor=desc,
                                     cudagraph_runtime_mode=mode, skip_compiled=not compile_chunk):
                if drafting:
                    if captured and self.sharded_heads:
                        from .heads import draft_forward
                        return draft_forward(self.draft.model, ids, positions)
                    hidden = self.draft.model(input_ids=ids, positions=positions, inputs_embeds=None)
                    if captured:
                        return self._sample(hidden, ids[:1])
                    tokens, = self.graphs.get("draft", self._sample)(hidden, ids[:1])
                    return self._read(tokens)
                try:
                    with _target_forward(producer):
                        if captured and phase == "verify" and self.paired_engram is not None:
                            output = self.model(**self._paired_inputs(ids, positions, history, CUDAGraphMode.FULL))
                        else:
                            extra = self.model.prepare_engram_inputs(
                                ids, positions, n, lookback_token_ids=history, query_start_loc=q,
                                cg_mode=CUDAGraphMode.PIECEWISE if captured else CUDAGraphMode.NONE)
                            output = self.model(input_ids=ids, positions=positions, lookback_token_ids=history, **extra)
                finally:
                    # PIECEWISE ran lookup on the capture stream itself. A
                    # stale auxiliary stream from prefill cannot join this graph.
                    if not captured:
                        self.model.retire_engram_lookups()
                if captured:
                    if self.sharded_heads:
                        from .heads import verify
                        return verify(self.model, output, fused=self.fused_round_io and self.inline_context)
                    from .steps import finish_tail
                    hidden, aux = finish_tail(self.model, output)
                    return (*self._head(hidden), *aux)
                if self.draft and phase != "decode":
                    self.draft.stage(output, positions, slots)
                    if phase == "prefill":
                        self.draft.commit(n)
                if not logits:
                    return []
                hidden = output[0] if isinstance(output, tuple) else output
                tokens, = self.graphs.get("target", self._head)(hidden[-logits:])
                return self._read(tokens)

    @staticmethod
    def _pick(scores, rows, device):
        # Some TP heads expose the gathered vocabulary only on rank 0.
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        if tp.rank_in_group == 0 and scores is not None and tuple(scores.shape) == (rows, 129280):
            ids = scores.argmax(-1).int()
        else:
            ids = torch.full((rows,), -1, dtype=torch.int32, device=device)
        return tp.broadcast(ids, src=0)

    @staticmethod
    def _read(ids):
        tokens = ids.tolist()
        if min(tokens) < 0:
            raise RuntimeError("rank zero requires full DS41 logits")
        return tokens

    @classmethod
    def _greedy(cls, scores, rows, device):
        return cls._read(cls._pick(scores, rows, device))

    def close(self):
        self.graphs.clear()
        if self.steps is not None:
            self.round_forward = None
            self.inline_start = None
            self.context_graph = None
            self.steps.graphs.clear()
            self.steps = None
        self.draft = self.paired_engram = None
        # Rank lifetime belongs to the launcher, including its process groups.
        if hasattr(self.model, "close_shared_engram"):
            self.model.close_shared_engram()
        self.cfg.compilation_config.static_forward_context.clear()
        self.target_metadata = self.prefill_metadata = None
        self.model = self.cfg = self.cache = self.groups = self.pages = None


def load_target(cfg, kv_bytes, *, dspark=False, graphs=False, step_graphs=False, round_graph=False, context_graph=False,
                sharded_heads=False, inline_context=False, paired_engram=False, pinned_round=False,
                compiled_prefill=False, fused_round_io=False, target_metadata=False, full_decode_context=False,
                stable_metadata=False, prefill_metadata=False):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_backend() != "hccl" or dist.get_world_size() != 8:
        raise RuntimeError("initialize eight HCCL ranks and Ascend TP groups before loading the model")
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.model_loader import get_model
    from vllm_ascend.ascend_forward_context import set_mc2_mask, set_mc2_tokens_capacity
    from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
    from vllm_ascend.ops.rotary_embedding import set_cos_and_sin
    from vllm_ascend.utils import enable_custom_op
    from .compat import installed

    installed()
    p, model, spec = cfg.parallel_config, cfg.model_config, cfg.speculative_config
    if (vllm.__version__.split("+")[0] != "0.35.0" or cfg.device_config.device_type != "npu"
            or get_tensor_model_parallel_world_size() != 8 or p.tensor_parallel_size != 8
            or (p.pipeline_parallel_size, p.data_parallel_size, p.decode_context_parallel_size,
                p.prefill_context_parallel_size) != (1, 1, 1, 1) or p.enable_expert_parallel
            or model.architecture != "DeepseekV41ForCausalLM" or model.hf_text_config.vocab_size != 129280
            or cfg.scheduler_config.max_num_seqs != 1 or cfg.engram_config is None or cfg.engram_config.cpu_offload
            or cfg.cache_config.enable_prefix_caching or cfg.additional_config.get("decode_backend") != "latency_specialized"
            or spec is None or spec.method != "dspark" or spec.num_speculative_tokens != 5):
        raise ValueError("expected DS41 TP8 B1 with device Engram and the 5-draft model configuration")
    if cfg.compilation_config.static_forward_context:
        raise ValueError("use an unused rank config, never attach to an existing model runner")
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "npu_hc_pre_v3"):
        raise RuntimeError("load the matching vllm_ascend_C extension and custom_transformer operator bundle")
    device = torch.device("npu", torch.npu.current_device())
    with set_current_vllm_config(cfg):
        set_cos_and_sin(cfg, 1, 6, model.dtype, device)
        set_mc2_tokens_capacity(cfg, 1, 6)
        set_mc2_mask(cfg, device)
        network = get_model(vllm_config=cfg).eval()
        from .dspark import load_draft
        draft = load_draft(network, cfg) if dspark else None
        cache, groups, pages = _allocate(cfg, device, kv_bytes, draft)
        # The runner usually initializes the C2 ring launch geometry once.
        for module in network.modules():
            if isinstance(module, DeepseekV41Compressor) and module.ratio == 2:
                module.prepare_ring_compressor(cfg.scheduler_config.max_num_batched_tokens, device)
        target = RankTarget(network, cfg, cache, groups, pages, draft, graphs)
        if compiled_prefill and getattr(getattr(network, "language_model", network).model,
                                        "do_not_compile", True):
            raise ValueError("compiled_prefill requires a compilable DS41 backbone")
        target.compiled_prefill = compiled_prefill
        if target_metadata or prefill_metadata:
            from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
            if target_metadata:
                target.target_metadata = RoundMetadata(TargetDeviceMetadata(), stable_metadata)
            if prefill_metadata:
                target.prefill_metadata = TargetDeviceMetadata()
        target.full_decode_context = full_decode_context
        target.pinned_round = pinned_round
        target.fused_round_io = fused_round_io
        if paired_engram:
            from vllm_ascend.models.deepseek_v41.low_latency.engram import TP8DeviceEngramRuntime
            target.bind_paired_engram(TP8DeviceEngramRuntime.maybe_create(cfg, network, 1, device))
        target.set_step_graphs(step_graphs, joint=round_graph, context=context_graph, heads=sharded_heads,
                               inline=inline_context)
        if stable_metadata:
            target.steps.bind_metadata_inputs()
    eos = model.hf_text_config.eos_token_id
    return (target, cfg.scheduler_config.max_num_batched_tokens, [eos] if isinstance(eos, int) else (eos or ()))


def create(config):
    """Attach to a caller-initialized TP8 rank. No engine or process group is created here."""
    settings = {k: config.pop(k, False) for k in (
        "dspark", "graphs", "step_graphs", "round_graph", "context_graph", "sharded_heads", "inline_context",
        "paired_engram", "pinned_round", "compiled_prefill", "fused_round_io",
        "target_metadata", "full_decode_context", "stable_metadata", "prefill_metadata")}
    if not all(type(value) is bool for value in settings.values()):
        raise ValueError("DSpark and graph options must be booleans")
    if settings["stable_metadata"] and not all(settings[k] for k in
            ("dspark", "target_metadata", "round_graph", "inline_context", "sharded_heads", "fused_round_io")):
        raise ValueError("stable_metadata requires fused T6 inputs, sharded heads and the target producer")
    if (settings["target_metadata"] or settings["full_decode_context"]) and not settings["dspark"]:
        raise ValueError("target_metadata and full_decode_context require DSpark")
    if settings["fused_round_io"] and not settings["dspark"]:
        raise ValueError("fused_round_io requires dspark")
    if settings["pinned_round"] and not settings["dspark"]:
        raise ValueError("pinned_round requires dspark")
    if settings["paired_engram"] and not settings["dspark"]:
        raise ValueError("paired_engram requires dspark")
    if settings["inline_context"] and (not settings["round_graph"] or settings["context_graph"]):
        raise ValueError("inline_context requires round_graph without context_graph")
    if settings["sharded_heads"] and not settings["round_graph"]:
        raise ValueError("sharded_heads requires round_graph")
    if settings["context_graph"] and not settings["round_graph"]:
        raise ValueError("context_graph requires round_graph")
    if settings["step_graphs"] and settings["round_graph"]:
        raise ValueError("choose either step_graphs or round_graph")
    if (settings["step_graphs"] or settings["round_graph"]) and not settings["dspark"]:
        raise ValueError("round_graph or step_graphs requires dspark")
    if set(config) != {"vllm_config", "kv_bytes"} or type(config["kv_bytes"]) is not int or config["kv_bytes"] <= 0:
        raise ValueError("provide an initialized TP8 rank's vllm_config and a positive kv_bytes per rank")
    return DS41Single(*load_target(config["vllm_config"], config["kv_bytes"], **settings))
