"""Untimed DS41 traces. Observe logical positions, physical pages and hashes, never raw tokens."""
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

import torch

from hybridinfer.models.ds41 import digest


def bits(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return sha256(raw.tobytes()).hexdigest()


def spans(value):
    """Report 128-row hashes. Never persist attention values or indices."""
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        return [spans(x) for x in value]
    raw = value.detach().cpu().contiguous()
    return dict(shape=list(raw.shape), dtype=str(raw.dtype),
                chunks=[bits(raw[i:i+128]) for i in range(0, raw.shape[0], 128)])


def index_spans(indices, lengths):
    if indices is None:
        return None
    rows = indices.shape[0]
    live = indices.detach().cpu().reshape(rows, -1)
    if lengths is None:
        return dict(ordered=spans(live), ordered_only=True)
    lengths = lengths[:rows].detach().cpu().reshape(-1)
    if lengths.numel() != rows or lengths.min() < 0 or lengths.max() > live.shape[1]:
        raise ValueError("invalid top-k lengths")
    dead = torch.arange(live.shape[1])[None, :] >= lengths[:, None]
    live = live.masked_fill(dead, -1)
    return dict(ordered=spans(live), sorted=spans(live.sort(dim=-1).values), lengths=spans(lengths))


def describe(cache):
    return [dict(block=g.block_size, ring=not g.uses_slot_mapping, reach=g.sliding_window_reach,
                 names=list(g.layer_names)) for g in cache.kv_cache_groups]


def page_sample(context, cache, tables, end):
    """Hash one complete logical page per layer, excluding null blocks and open/ring blocks.

    Page hashes include any intra-page padding. A mismatch alone cannot establish
    that a later query consumed different mathematical K or V entries.
    """
    result = {}
    for group, table in zip(cache.kv_cache_groups, tables, strict=True):
        logical = end // group.block_size - 1
        if not group.uses_slot_mapping or logical < 0 or not table[logical]:
            continue
        block = table[logical]
        for name in group.layer_names:
            data = getattr(context.get(name), "kv_cache", None)
            parts = data if isinstance(data, (list, tuple)) else (data,)
            hashes = []
            for x in parts:
                if not isinstance(x, torch.Tensor) or not x.ndim or x.shape[0] % cache.num_blocks:
                    continue
                width = x.shape[0] // cache.num_blocks
                if width > 0:
                    hashes.append(bits(x[block*width:(block+1)*width]))
            if hashes:
                result[name] = hashes
    return result


def source_pages(context, cache, tables):
    """Physical bytes in logical order, including any padding, for the first L2 chunk."""
    result = {}
    for group, ids in zip(cache.kv_cache_groups, tables, strict=True):
        if not group.uses_slot_mapping:
            continue
        for name in group.layer_names:
            if ".layers.2.self_attn." not in name:
                continue
            data = getattr(context.get(name), "kv_cache", None)
            for i, x in enumerate(data if isinstance(data, (list, tuple)) else (data,)):
                if not isinstance(x, torch.Tensor) or not x.ndim or x.shape[0] % cache.num_blocks:
                    continue
                stride = x.shape[0] // cache.num_blocks
                if not stride:
                    continue
                result[f"{name}.{i}"] = [bits(x[j*stride:(j+1)*stride]) if j else None for j in ids]
    return result


def mla_metadata(metadata, count):
    """Summarize logical rows and the packed operator's active TND parameters."""
    swa, cmp = metadata.swa, metadata.attention
    plans = getattr(swa, "a5_smla_plans", None) or {}
    params = {
        "plan": plans.get(2),
        "swa_indices": getattr(swa, "ori_sparse_indices", None),
        "swa_lengths": getattr(swa, "ori_topk_length", None),
        "swa_slots": getattr(swa, "flat_slot_mapping", None),
        "cmp_slots": getattr(metadata.compressor.cache, "flat_slot_mapping", None),
        "index_slots": getattr(metadata.indexer.cache, "slot_mapping", None),
        "swa_table": swa.block_table[0, :count//128],
        "cmp_table": cmp.block_table[0, :count//128],
        "swa_seq": swa.seq_lens[:1],
        "cmp_seq": cmp.cache_seq_lens[:1],
        "query_start": swa.query_start_loc[:2],
    }
    return {k: dict(shape=list(v.shape), dtype=str(v.dtype), digest=bits(v))
            for k, v in params.items() if isinstance(v, torch.Tensor)}


def sample_inputs(ids, positions, history):
    n = ids.numel()
    return dict(start=int(positions[0]), count=n, tokens=digest(ids.tolist()),
                positions=digest(positions[:n].tolist()),
                history=digest(history[0].tolist()) if history is not None else None)


def sample_cache(cache, context, tables, slots, item, hidden, detailed):
    end = item["start"] + item["count"]
    rows = []
    for g, table in zip(cache.kv_cache_groups, tables, strict=True):
        width = (end + g.block_size - 1)//g.block_size if g.uses_slot_mapping else 1
        rows.append(table[0, :width].tolist())
    item["tables"] = rows
    slot_rows = slots[:, :item["count"]].tolist()
    item["slot_edges"] = [[r[0], r[-1]] for r in slot_rows]
    item["slot_hash"] = [digest(r) for r in slot_rows]
    if hidden is not None:
        n = item["count"]
        item["hidden"] = [bits(hidden[:1]), bits(hidden[n-1:n])]
        if detailed:
            item["pages"] = page_sample(context, cache, rows, end)


class CacheTrace:
    def __init__(self, cache, cfg, detailed):
        self.stack = ExitStack()
        self.cache = cache
        self.context = cfg.compilation_config.static_forward_context
        self.detailed = detailed
        self.samples = []
        self.steps = []
        self.layers = []

    def _sample(self, ids, positions, history, tables, slots, hidden):
        item = sample_inputs(ids, positions, history)
        if hidden is None:
            self.steps.append(item)
            if len(self.steps) > 1:
                return
        else:
            self.samples.append(item)
        sample_cache(self.cache, self.context, tables, slots, item, hidden, self.detailed)
        if self.layers and item["start"] == 0 and item["count"] == 2048:
            item["source_pages"] = source_pages(self.context, self.cache, item["tables"])

    def attention(self):
        """Diagnostic only. The first three layers bound the earliest page mismatch."""
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
        forward = AscendDSAV41Impl._forward_attention

        def snapshot(impl, attn, q, metadata, compressed_indices, **kwargs):
            out = forward(impl, attn, q, metadata, compressed_indices, **kwargs)
            layer = impl.role.layer_idx
            if layer in (0, 1, 2, 3) and q.shape[0] > 6 and not torch.npu.is_current_stream_capturing():
                lengths = attn.shared_state.topk_lengths if compressed_indices is not None else None
                self.layers.append(dict(start=int(metadata.positions[0]), count=q.shape[0], layer=layer,
                                        query=spans(q), indices=index_spans(compressed_indices, lengths),
                                        output=spans(out)))
                if layer == 2 and self.layers[-1]["start"] == 0 and q.shape[0] == 2048:
                    self.layers[-1]["operator"] = mla_metadata(metadata, q.shape[0])
            return out

        self.stack.enter_context(patch.object(AscendDSAV41Impl, "_forward_attention", snapshot))

    def stock(self, runner):
        sample = runner.sample

        def record(hidden_states, input_batch, grammar_output):
            n = input_batch.num_tokens
            state = runner.model_state
            self._sample(input_batch.input_ids[:n], input_batch.positions[:n], state.lookback_token_ids,
                         state.block_tables, state.slot_mappings, hidden_states if n > 6 else None)
            return sample(hidden_states, input_batch, grammar_output)

        self.stack.enter_context(patch.object(runner, "sample", record))

    def direct(self, target):
        pages = target.pages

        def record(model, args, kwargs, output):
            ids = kwargs.get("input_ids")
            if ids is None or ids.numel() <= 6 or torch.npu.is_current_stream_capturing():
                return
            positions = kwargs["positions"]
            self._sample(ids, positions, kwargs.get("lookback_token_ids"), pages.tables,
                         self._prefill_slots, output[0] if isinstance(output, tuple) else output)

        forward, joint = target.forward, target.round_forward

        def save_slots(phase, ids, positions, history, start, slots, logits):
            self._prefill_slots = slots
            return forward(phase, ids, positions, history, start, slots, logits)

        def step(anchor, start, history, **kwargs):
            draft, prediction = joint(anchor, start, history, **kwargs)
            item = dict(start=start, count=6, tokens=digest([anchor, *draft]),
                        positions=digest(list(range(start, start+6))), history=digest(history))
            if not self.steps:
                positions = torch.arange(start, start+6, device=pages.device)
                sample_cache(self.cache, self.context, pages.tables, pages.indexed_slots(positions),
                             item, None, False)
            self.steps.append(item)
            return draft, prediction

        self.stack.callback(target.model.register_forward_hook(record, with_kwargs=True).remove)
        self.stack.enter_context(patch.object(target, "forward", save_slots))
        self.stack.enter_context(patch.object(target, "round_forward", step))

    def finish(self):
        self.stack.close()
        return dict(prefill=self.samples, decode=self.steps, attention=self.layers)


class CacheStudyWorker:
    """V1 worker extension, active only during separately launched diagnostics."""
    def ds41_cache_info(self):
        if torch.distributed.get_rank() == 0:
            runner = self.model_runner
            cache = runner.kv_cache_config
            return dict(blocks=cache.num_blocks, groups=describe(cache))
        return None

    def ds41_cache_begin(self, detailed, attention=False):
        if torch.distributed.get_rank() == 0:
            runner = self.model_runner
            self._hi_cache_trace = CacheTrace(runner.kv_cache_config, runner.vllm_config, detailed)
            self._hi_cache_trace.stock(runner)
            if attention and detailed:
                self._hi_cache_trace.attention()
        return True

    def ds41_cache_end(self):
        if torch.distributed.get_rank() == 0:
            trace, self._hi_cache_trace = self._hi_cache_trace, None
            return trace.finish()
        return None
