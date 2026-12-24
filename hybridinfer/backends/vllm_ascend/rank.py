"""Ascend rank binding for the pinned vLLM 0.35.0 DS41 model, without an engine."""
from types import SimpleNamespace

import numpy as np
import torch

from .pages import Group, Pages
from ...models.ds41_single import DS41Single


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
        groups.append(Group(group.block_size, width, ring))
    return groups


def _allocate(cfg, device, kv_bytes):
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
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
    if sum(t.size for t in cache.kv_cache_tensors) > kv_bytes:
        raise MemoryError("planned KV tensors exceed the rank budget")
    cfg.cache_config.num_gpu_blocks = cache.num_blocks
    groups, _, sizes = init_attn_backend(cache, cfg, device)
    layout = _layout(cfg, cache)
    flat = [item for group in groups for item in group]
    attn.initialize_kernel_block_table_buffers(flat, 2, [g.width for g in layout])
    forward = cfg.compilation_config.static_forward_context
    tensors = attn.allocate_kv_cache_main(cache, device, resolved, sizes)
    bind_kv_caches(tensors, forward, cache, cfg, flat)
    prepare_v41_source_rope(SimpleNamespace(attn_groups=groups))
    zeroer = AscendV2KVBlockZeroer(device, attn_groups_iter=iter(flat), kernel_block_sizes=sizes,
                                  static_forward_context=forward, num_blocks=cache.num_blocks)
    scales = MXFPScalePages(forward.values(), cache.num_blocks)
    if scales.layouts:
        zeroer = MXFPVScaleBlockZeroer(zeroer, scales)
    pages = Pages(layout, cache.num_blocks, cfg.model_config.max_model_len, device, zeroer.zero_block_ids)
    return cache, groups, pages


class RankTarget:
    backend = "vllm_ascend_model"

    def __init__(self, model, cfg, cache, groups, pages):
        self.model, self.cfg, self.cache, self.groups, self.pages = model, cfg, cache, groups, pages
        self.lookback_depth = model.token_lookback_depth

    def forward(self, phase, ids, positions, history, start, slots, logits):
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata, build_attn_state

        n = ids.numel()
        lengths = np.array([start + n], dtype=np.int32)
        scheduled = np.array([n], dtype=np.int32)
        valid = np.array([1], dtype=np.int32) if phase == "verify" else scheduled
        query = torch.tensor([0, n], dtype=torch.int32)
        q = query.to(ids.device)
        cfg = self.cfg
        with set_current_vllm_config(cfg):
            update_cos_sin(positions)
            state = build_attn_state(cfg, lengths, 1, scheduled, valid, self.cache)
            meta = build_attn_metadata(
                attn_groups=self.groups, kv_cache_config=self.cache, parallel_config=cfg.parallel_config,
                num_reqs=1, num_actual_reqs=1, num_tokens=n, num_input_tokens=n, num_actual_tokens=n,
                query_start_loc_cpu=query, query_start_loc_gpu=q, max_query_len=n, positions=positions,
                seq_lens_np=lengths, seq_lens=torch.from_numpy(lengths).to(ids.device),
                max_seq_len=self.pages.capacity, attn_state=state,
                is_prefilling=torch.tensor([phase == "prefill"], dtype=torch.bool),
                block_tables=self.pages.tables, slot_mappings=slots, causal=True)
            mapping = build_slot_mappings_by_layer(slots, self.cache)
            with set_forward_context(meta, cfg, num_tokens=n, slot_mapping=mapping,
                                     cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_compiled=True):
                try:
                    extra = self.model.prepare_engram_inputs(ids, positions, n, lookback_token_ids=history,
                                                            query_start_loc=q, cg_mode=CUDAGraphMode.NONE)
                    output = self.model(input_ids=ids, positions=positions, lookback_token_ids=history, **extra)
                finally:
                    self.model.retire_engram_lookups()
                if not logits:
                    return []
                hidden = output[0] if isinstance(output, tuple) else output
                scores = self.model.compute_logits(hidden[-logits:])
                return self._greedy(scores, logits, ids.device)

    @staticmethod
    def _greedy(scores, rows, device):
        # Some TP heads expose the gathered vocabulary only on rank 0.
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        if tp.rank_in_group == 0 and scores is not None and tuple(scores.shape) == (rows, 129280):
            ids = scores.argmax(-1).int()
        else:
            ids = torch.full((rows,), -1, dtype=torch.int32, device=device)
        tokens = tp.broadcast(ids, src=0).tolist()
        if tokens[0] < 0:
            raise RuntimeError("rank zero requires full DS41 logits")
        return tokens

    def close(self):
        # Rank lifetime belongs to the launcher, including its process groups.
        if hasattr(self.model, "close_shared_engram"):
            self.model.close_shared_engram()
        self.cfg.compilation_config.static_forward_context.clear()
        self.model = self.cfg = self.cache = self.groups = self.pages = None


def load_target(cfg, kv_bytes):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_backend() != "hccl" or dist.get_world_size() != 8:
        raise RuntimeError("initialize eight HCCL ranks and Ascend TP groups before loading the model")
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.model_loader import get_model
    from vllm_ascend.ascend_forward_context import set_mc2_mask, set_mc2_tokens_capacity
    from vllm_ascend.ops.rotary_embedding import set_cos_and_sin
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
    device = torch.device("npu", torch.npu.current_device())
    with set_current_vllm_config(cfg):
        set_cos_and_sin(cfg, 1, 6, model.dtype, device)
        set_mc2_tokens_capacity(cfg, 1, 6)
        set_mc2_mask(cfg, device)
        network = get_model(vllm_config=cfg).eval()
        cache, groups, pages = _allocate(cfg, device, kv_bytes)
    eos = model.hf_text_config.eos_token_id
    return (RankTarget(network, cfg, cache, groups, pages), cfg.scheduler_config.max_num_batched_tokens,
            [eos] if isinstance(eos, int) else (eos or ()))


def create(config):
    """Attach to a caller-initialized TP8 rank. No engine or process group is created here."""
    if set(config) != {"vllm_config", "kv_bytes"} or type(config["kv_bytes"]) is not int or config["kv_bytes"] <= 0:
        raise ValueError("provide an initialized TP8 rank's vllm_config and a positive kv_bytes per rank")
    return DS41Single(*load_target(config["vllm_config"], config["kv_bytes"]))
