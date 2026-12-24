"""Layer-major TP8 decode for DeepSeek-V4.1-Flash-1017.

Attention and the speculative journal are request-local. At each of the
40 target layers, run the native six-row expert kernels into slices of a
batch workspace. Preserve the verifier's row and request grouping by default.

All operations use the TPOT41 engine's single stream on each rank. Weights
and temporary native scratch may be shared on that stream. The caller owns
each lane's journal, attention state, Engram outputs and graph tensors.
"""
from __future__ import annotations

from copy import copy

import torch


_ROWS = 6
_OUTPUTS = ("res", "out", "next_pre", "next_post", "next_comb")
_PAIRS = {2: 0, 8: 1, 14: 2}


def _bind_outputs(runner, table, outputs):
    """Duplicate only the host bindings for one tile's persistent outputs.

    The native API reads its 39 pointers at launch. The stock runner also
    returns views via its Python dictionary, so both bindings must change.
    Keep the originals intact for prefill and the independent B1 graph.
    """
    slots = tuple(runner.spec_keys.index(k) for k in _OUTPUTS)
    if slots != (33, 23, 36, 37, 38):
        raise ValueError("incompatible TPOT41 MoE output ABI")
    bound = copy(runner)
    entries = []
    for buffers, ptrs, scalars in getattr(runner, table):
        new_ptrs = type(ptrs)(*ptrs)
        local = buffers.copy()
        for name, slot, dest in zip(_OUTPUTS, slots, outputs, strict=True):
            ref = buffers[name]
            if (dest.device != ref.device or dest.dtype != ref.dtype
                    or dest.numel() != ref.numel() or not dest.is_contiguous()
                    or dest.data_ptr() % 32):
                raise ValueError(f"invalid native MoE output buffer {name}")
            local[name] = dest.view_as(ref)
            new_ptrs[slot] = dest.data_ptr()
        entries.append((local, new_ptrs, scalars))
    setattr(bound, table, entries)
    return bound


class _GroupedTiles:
    """No per-layer cat. Write each expert tile directly into [B,6,...]."""
    def __init__(self, runner, batch):
        sample = runner.layers[0][0]
        self.outputs = [sample[k].new_empty((batch, *sample[k].shape)) for k in _OUTPUTS]
        self.runners = [_bind_outputs(runner, "layers", out)
                        for out in zip(*(x.unbind() for x in self.outputs))]

    def __call__(self, index, attention_rows):
        return [runner(index, h, attn.view(_ROWS, 1, -1), post, comb, pre)
                for runner, (h, attn, pre, post, comb) in zip(self.runners, attention_rows, strict=True)]


class _DraftEmbedding:
    """One sharded owner lookup for B anchors plus one common noise token."""
    def __init__(self, lanes):
        first, b = lanes[0], len(lanes)
        noise = first.draft.c.dspark_noise_token_id
        for lane in lanes:
            if (lane.g_draft_ids.shape != (1, 5) or lane.g_token.data_ptr() != lane.g_draft_ids.data_ptr()
                    or lane.draft.c.dspark_noise_token_id != noise
                    or lane.model.embed.data_ptr() != first.model.embed.data_ptr()):
                raise ValueError("unexpected draft embedding layout")
        # The native comm kernel reads the ids rounded up to a 32-byte line.
        self.storage = first.g_draft_ids.new_full((((b + 4) // 4) * 4,), noise)
        self.ids = self.storage[:b + 1]
        self.anchors = [lane.g_token.view(1) for lane in lanes]
        self.gather = first.g_draft_ids.new_tensor([k for j in range(b) for k in (j, b, b, b, b)])
        h = first.g_draft_h
        self.table = h.new_empty((b + 1, *h.shape[1:]))
        self.values = h.new_empty((5 * b, *h.shape[1:]))
        self.rows = self.values.split(5)

    def __call__(self, first):
        torch.cat(self.anchors, out=self.ids[:-1])
        first.comm_ops.sharded_embed(self.ids, first.model.embed, repeat=4, out=self.table)
        torch.index_select(self.table, 0, self.gather, out=self.values)
        return self.rows


class _Workspace:
    def __init__(self, lanes):
        self.lane_ids = tuple(map(id, lanes))
        first = lanes[0]
        if len(first.model.layers) != 40 or len(first.draft.stages) != 3:
            raise ValueError("expected 40 target layers and 3 DSpark stages")
        for e in lanes:
            if (e.rank != first.rank or e.stream != first.stream
                    or e.target_moe is not first.target_moe or e.draft_moe is not first.draft_moe):
                raise ValueError("all lanes must share a TP8 rank, stream and MoE weights")
        for field in ("g_out_pkt", "g_draft_h", "g_block", "g_tails", "g_tap"):
            if len({getattr(e, field).data_ptr() for e in lanes}) != len(lanes):
                raise ValueError(f"shared mutable lane buffer {field}")
        if len({e.journal.bank.data_ptr() for e in lanes}) != len(lanes):
            raise ValueError("lanes must own independent compressed KV storage")
        self.target = _GroupedTiles(first.target_moe, len(lanes))
        self.embedding = _DraftEmbedding(lanes) if hasattr(first.draft, "c") else None
        # Five-row mHC vectors occupy 80 bytes each. Separate allocations
        # preserve their 32-byte base alignment for every request.
        sample = first.draft_moe.stages[0][0]
        self.draft = [_bind_outputs(first.draft_moe, "stages",
                                    [torch.empty_like(sample[k]) for k in _OUTPUTS])
                      for _ in lanes]


def prepare_batch(lanes):
    """Allocate persistent buffers before warmup. Keep lanes alive for replay."""
    if not 1 <= len(lanes) <= 8:
        raise ValueError("expected 1..8 lanes")
    if len(lanes) == 1:
        return None
    owner = lanes[0]
    if not hasattr(owner, "_ds41_workspace"):
        owner._ds41_workspace = {}
    cache = owner._ds41_workspace
    batch = len(lanes)
    if batch not in cache:
        cache[batch] = _Workspace(lanes)
    if cache[batch].lane_ids != tuple(map(id, lanes)):
        raise ValueError("a captured batch requires the same ordered lane objects")
    return cache[batch]


def _propose(lanes, workspace, shared_embed):
    states = []
    for e in lanes:
        e.spec_ops.graph_journal_backup(
            e.journal, e.model.hash.history, e.g_dummy, e.g_cursor, e.g_keep,
            e.draft.table, e.g_window, e.g_tails, start_pos=e.start_pos, stop=e.stop_pos)
    if shared_embed and workspace.embedding is not None:
        hidden = workspace.embedding(lanes[0])
    else:
        hidden = [e.comm_ops.sharded_embed(e.g_draft_ids, e.model.embed, repeat=4, out=e.g_draft_h)
                  for e in lanes]
    for e, h in zip(lanes, hidden, strict=True):
        states.append((h, e.g_draft_pre, None))
    for stage in range(3):
        for j, e in enumerate(lanes):
            h, pre, pending = states[j]
            h, attn, pre, post, comb = e.draft_attn.forward_hc(
                stage, h, pre, e.g_window, pending=pending)
            h, x, pre, post, comb = workspace.draft[j](stage, h, attn, post, comb, pre)
            states[j] = h, pre, (x, post, comb)
    for e, (h, pre, pending) in zip(lanes, states):
        e.spec_ops.draft_tail(e.draft, h, *pending, pre, e.g_token, e.g_proposed, e.g_block)


def _attention(e, i, state, embeddings, pairs, normal=None):
    h, pre, pending = state
    layer = e.model.layers[i]
    a = layer.attn
    pos, cursor = e.start_pos, e.g_cursor

    if layer.engram is not None:
        h, y, pre, post, comb = e.hc_boundary.prepare_after_engram(
            layer.a, h, pending, pre, layer.engram, embeddings[0 if i == 1 else 1])
        y = y.view(1, _ROWS, -1)
        if i == 14:
            pairs[2] = y
            attn = e.indexed_attn.run_standalone(a, y, pos, cursor, e.g_tails[2])
        else:
            attn = e.normal_attn.run_standalone(a, y, pos, cursor)
    elif a.rank_indices:
        slot = _PAIRS.get(i)
        tail = None if slot is None else e.g_tails[slot]
        h, y, attn, pre, post, comb = e.indexed_attn.run_fused_hc(
            layer.a, a, h, pre, pending, pos, cursor, tail)
        if slot is not None:
            pairs[slot] = y
    else:
        h, attn, pre, post, comb = (normal or e.normal_attn).run_fused_hc(
            layer.a, a, h, pre, pending, pos, cursor,
            tap=e.g_tap if i >= 37 else None, tap_index=i - 37)
    return h, attn, pre, post, comb


KERNELS = {
    "both": (0, False), "wire": (1, False),
    "flow": (0, True), "flow_wire": (1, True),
}


@torch.inference_mode()
def batch_step(lanes, *, shared_embed=True, fusion="none", trace=None):
    """Enqueue one speculative round for every request, updating g_out_pkt."""
    workspace = prepare_batch(lanes)
    if workspace is None:
        lanes[0]._graph_step_body()
        return
    if fusion not in KERNELS and fusion not in ("none", "attention", "moe"):
        raise ValueError("invalid fusion plan")
    target = workspace.target
    normal = [None] * len(lanes)
    variant, overlap = KERNELS.get(fusion, (0, False))
    if fusion in KERNELS or fusion == "moe":
        attr = "native_wire" if variant else "native"
        if not hasattr(workspace, attr):
            from .ds41_moe import NativeTiles
            args = {"variant": variant} if variant else {}
            setattr(workspace, attr, NativeTiles(lanes[0].target_moe, len(lanes), **args))
        target = getattr(workspace, attr)
    if fusion in KERNELS or fusion == "attention":
        attr = "flow" if overlap else "normal"
        if not hasattr(workspace, attr):
            from .ds41_fused import NormalBatch
            setattr(workspace, attr, NormalBatch(lanes, overlap=True) if overlap else NormalBatch(lanes))
        normal = getattr(workspace, attr).proxies
    _propose(lanes, workspace, shared_embed)
    embeddings, states = [], []
    pairs = [[None] * 3 for _ in lanes]
    for e in lanes:
        projection, h, pre = e.input_engram(e.g_block)
        embeddings.append(projection)
        states.append((h, pre, None))
    if trace is not None:
        trace.mark()
    for i in range(40):
        if trace is not None:
            trace.layer(i)
        attention = [_attention(e, i, states[j], embeddings[j], pairs[j], normal[j])
                     for j, e in enumerate(lanes)]
        if trace is not None:
            trace.mark()
        outputs = target(i, attention)
        if trace is not None:
            trace.mark()
        states = [(h, pre, (x, post, comb)) for h, x, pre, post, comb in outputs]
    # The verifier returns shared prev_cursor scratch. Consume it in the
    # paired seed kernel before invoking another request's verifier.
    for e, (h, pre, pending), inputs in zip(lanes, states, pairs):
        previous = e.spec_ops.verifier_epilogue(
            e.model, e.journal, h, *pending, pre, e.g_block, e.g_target, e.g_cursor,
            e.g_keep, e.g_accepted, e.g_token, e.g_words, e.model.hash.history,
            inputs, e.g_tails, start_pos=e.start_pos, stop=e.stop_pos)
        e.spec_ops.seed_dynamic(e.draft, e.g_tap.view(1, _ROWS, -1), previous, e.g_keep,
                                start_pos=e.start_pos, stop=e.stop_pos)
