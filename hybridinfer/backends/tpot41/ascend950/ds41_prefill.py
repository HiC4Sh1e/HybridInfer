"""TP8 six-row prefill tiles and helpers. Runtime prefill is serial.

The graph owns a distinct bank on each lane. Only the occupied prefix has
to be installed there. The batched path never concatenates full banks.
"""
from __future__ import annotations

from copy import copy
import ctypes

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .ds41 import _restore_rings, validate
from .ds41_slots import copy_prefix


# No runtime or benchmark option can raise this limit. Keep the old tensor
# layout covered by isolated host tests without exposing it to real requests.
_MAX_PREFILL_BATCH = 1
_WIDTH = 128
_TILE = 6
_PAD = (-_WIDTH) % _TILE
_STRIDE = _WIDTH + _PAD
_SLOTS = (24, 25, 26, 27, 28, 33, 23, 36, 37, 38)
_NAMES = ("h", "attn", "post", "comb", "pre", "res", "out",
          "next_pre", "next_post", "next_comb")


def can_prefill(lanes, cache, prompts):
    """Grouped prefill is unavailable under the current B=1 limit."""
    if len(lanes) > _MAX_PREFILL_BATCH:
        return False
    if len(lanes) not in (2, 4, 8) or len(prompts) != len(lanes):
        return False
    if cache.engine is not lanes[0] or cache.state is None or not cache.tokens:
        return False
    pos = cache.pos
    n = len(cache.tokens)
    return (pos % 2 == 0 and pos + _WIDTH <= lanes[0].stop_pos
            and all(len(ids) == n + _WIDTH and cache.match(ids) == n for ids in prompts))


def _pad(x):
    # The original six-row kernel repeats the FIRST row of its partial tile.
    # Never fill the four spare rows with another request's activations.
    width = x.size(1)
    if width % _TILE == 0:
        return x.contiguous()
    tail = x[:, width - width % _TILE][:, None]
    return torch.cat((x, tail.expand(-1, -width % _TILE, *x.shape[2:])), 1).contiguous()


class _PrefillMoE:
    """Write native six-row tiles directly into continuous output buffers.

    The ctypes launch reads its pointer table by value on the host. Only
    private copies are changed. The next layer finishes its residual before
    reusing these five output tensors on the same stream.
    """
    def __init__(self, runner, batch, paired=False, *, tokens=_WIDTH):
        if tokens not in (32, 64, _WIDTH) or (tokens != _WIDTH and batch != 1):
            raise ValueError("unsupported prefill tile shape")
        self.tokens = tokens
        self.stride = tokens + (-tokens % _TILE)
        self.runner = runner
        self.batch = batch
        if (len(runner.spec_keys) != 39
                or tuple(runner.spec_keys[i] for i in _SLOTS) != _NAMES):
            raise ValueError("incompatible TPOT41 TargetMoE table")
        ref = runner.layers[0][0]
        dim = ref["out"].size(-1)
        self.sizes = ((4, dim), (dim,), (4,), (4,), (4, 4))
        self.outputs = tuple(ref[name].new_empty(batch, self.stride, *shape)
                             for name, shape in zip(_NAMES[5:], self.sizes))
        self.stream = ctypes.c_void_p(runner.stream)
        self.native = None
        if paired:
            from .ds41_moe import NativeTiles
            self.native = NativeTiles(runner, batch)

    def __call__(self, index, h, attention, post, comb, pre):
        src = (h, attention.float(), post, comb, pre)
        inputs = tuple(_pad(x) for x in src)
        runner = self.runner
        buffers, table, scalars = runner.layers[index]
        if len(table) != 39:
            raise ValueError("invalid TargetMoE pointer count")
        ptrs = type(table)(*table)
        strides = []
        for j, x in enumerate(inputs + self.outputs):
            k = (0, 1, 3, 4, 2, 0, 1, 2, 3, 4)[j]
            ref = buffers[_NAMES[5 + k]]
            step = _TILE * x.stride(1) * x.element_size()
            if (x.shape != (self.batch, self.stride, *self.sizes[k])
                    or x.device != ref.device or x.dtype != ref.dtype
                    or not x.is_contiguous() or x.data_ptr() % 32
                    or step != ref.nbytes or step % 32):
                raise ValueError(f"unexpected native prefill layout for {_NAMES[j]}")
            strides.append((_SLOTS[j], x.data_ptr(), step))
        if self.native is None:
            width, offsets, fn = 1, (24,), runner.fn
        else:
            # Consecutive groups of B six-row tiles. The 132-row stride
            # keeps each partial tile entirely inside its own request.
            width, offsets, fn = self.batch, self.native.offsets, self.native.fn
            ptrs = self.native.layers[index][0]
        for tile in range(0, self.batch * (self.stride // _TILE), width):
            for j, offset in enumerate(offsets):
                for k, (_, base, stride) in enumerate(strides[:5]):
                    ptrs[offset + k] = base + (tile + j) * stride
            for slot, base, stride in strides[5:]:
                ptrs[slot] = base + tile * stride
            rc = fn(ptrs, _TILE if width == 1 else width, runner.rank, *scalars, self.stream)
            if rc:
                raise RuntimeError(f"TargetMoE prefill failed at layer {index}, tile {tile} ({rc})")
        return tuple(x[:, :self.tokens].contiguous() for x in self.outputs)


def _selected(attns, x, index_q, pos):
    """Keep each native causal TopK and candidate-block state request-local."""
    rows, masks = None, []
    for j, a in enumerate(attns):
        bank, picks = a._compressed(x[j:j+1], index_q[j:j+1], pos)
        if picks is None:
            raise ValueError("expected a compressed prefix wider than index_topk")
        if rows is None:
            # At B8 a second concatenated copy alone would cost 512 MiB.
            rows = bank.new_empty(len(attns), *picks.shape[1:], bank.size(-1))
        masks.append(picks < 0)
        idx = picks.clamp_min(0).flatten()
        torch.index_select(bank[0], 0, idx, out=rows[j].flatten(0, 1))
    return rows, torch.cat(masks)


def _attention(attns, x, pos, selected):
    """Batch the projections, local windows, sparse attention and TP reduction."""
    from engine.backbone import _attend, _quant, _rmsnorm, _rotate
    a = copy(attns[0])
    b, t, _ = x.shape
    c, w = a.c, a.w
    table = a.table[pos:pos+t]
    qr, kv = F.linear(_quant(x), a.qkv).split((c.q_lora_rank, c.head_dim), -1)
    qr = _quant(_rmsnorm(qr, w["q_norm.weight"], c.norm_eps))
    kv = _quant(_rotate(_rmsnorm(kv, w["kv_norm.weight"], c.norm_eps), table))
    if a.rank_indices:
        q, iq = F.linear(qr, a.joint_q).split(
            (a.h * c.head_dim, w["indexer.wq_b.weight"].size(0)), -1)
        selected = _selected(attns, x, iq, pos)
    else:
        q = F.linear(qr, w["wq_b.weight"])
    q = _rotate(q.view(b, t, a.h, c.head_dim), table)
    a.ring = torch.cat([source.ring for source in attns])
    window, mask = a._window(kv, pos)
    for source, ring in zip(attns, a.ring.split(1)):
        source.ring.copy_(ring)
        source.next_pos, source.batch = pos + t, 1

    # Match TPOT41's token boundaries. The chunk grows along the batch axis
    # only. Reuse selected [B,T,512,D] until a new index source is reached.
    chunk = max(1, min(t, (1 << 23) // ((c.window_size + c.index_topk) * c.head_dim)))
    parts = []
    for start in range(0, t, chunk):
        sl = slice(start, start + chunk)
        bank = window[:, sl]
        bad = None if mask is None else mask[:, sl]
        if a.r:
            rows, invalid = selected
            bad = (F.pad(invalid[:, sl], (bank.size(2), 0), value=False) if bad is None
                   else torch.cat((bad, invalid[:, sl]), 2))
            bank = torch.cat((bank, rows[:, sl]), 2)
        parts.append(_attend(q[:, sl], bank, bad, w["attn_sink"]))
    mixed = torch.cat(parts, 1)
    inp = _quant(_rotate(mixed, table, inverse=True).view(b, t, a.g, -1))
    down = F.linear(inp.squeeze(2), a.wo[0])
    partial = F.linear(_quant(down), w["wo_b.weight"]).float()
    dist.all_reduce(partial)
    return partial.to(x.dtype), selected


def _layer(layer, h, pre, pending, embedding):
    if pending is not None:
        h = layer.a.finish_ref(h, *pending)
    if layer.engram is not None:
        h = layer.engram.inject_ref(h, embedding)
    return h, *layer.a.prepare_ref(h, pre)


def _seed(lanes, taps, pos):
    draft = copy(lanes[0].draft)
    draft.stages = [copy(s) for s in draft.stages]
    for i, stage in enumerate(draft.stages):
        stage.ring = torch.cat([lane.draft.stages[i].ring for lane in lanes])
    draft.seed_prefill(taps, pos)
    for i, stage in enumerate(draft.stages):
        for lane, ring in zip(lanes, stage.ring.split(1)):
            lane.draft.stages[i].ring.copy_(ring)


@torch.inference_mode()
def prefill_batch(lanes, cache, prompts, *, prefix_resident=False, strict=True, paired=False):
    """Return independent anchor tensors and true matched lengths for all lanes.

    Set prefix_resident only after *all* lanes were already prepared at this
    exact pinned prefix, with no intervening overwrite of its compressed rows.
    The default installs those rows before any suffix computation. Strict mode
    preserves single-request HC, attention and DSpark shapes. The diagnostic
    strict=False option changes floating point results on the full checkpoint.
    """
    if not can_prefill(lanes, cache, prompts):
        raise ValueError("grouped prefill unavailable; use DeepSeekBatch.prepare for serial prefill")
    e, b, pos = lanes[0], len(lanes), cache.pos
    if (len({lane.journal.bank.data_ptr() for lane in lanes}) != b or
            any(lane.model.head is not e.model.head or lane.reducer is not e.reducer
                or lane.target_moe is not e.target_moe or lane.stream != e.stream
                or lane.journal.cap != e.journal.cap for lane in lanes)):
        raise ValueError("prefill requires independent slots from one engine")
    for ids in prompts:
        validate(ids, e.cfg.vocab_size, e.journal.cap)
    from engine.backbone import lookup_engrams_prefill
    moe = _PrefillMoE(e.target_moe, b, paired)
    cache.generation += 1
    cache.restore()
    for lane in lanes[1:]:
        if prefix_resident:
            _restore_rings(lane, cache.state, pos)
        else:
            copy_prefix(e, lane, pos)
    ids = torch.tensor([p[-_WIDTH:] for p in prompts], dtype=torch.long, device=e.device)
    history = copy(e.model.hash)
    history.history = torch.cat([lane.model.hash.history for lane in lanes])
    hashes = history.compute_prefill(ids, pos)
    for lane, state in zip(lanes, history.history.split(1)):
        lane.model.hash.history.copy_(state)
    embeddings = lookup_engrams_prefill(e.model.engrams, hashes)
    word = e.model.embed_prefill(ids)
    h = word.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
    pre = e.model.onehot.expand(b, _WIDTH, 4).contiguous()
    pending = selected = None
    taps = []
    for i, layer in enumerate(e.model.layers):
        embedding = embeddings[0 if i == 1 else 1] if layer.engram is not None else None
        attns = [lane.model.layers[i].attn for lane in lanes]
        if strict:
            rows = [_layer(layer, h[j:j+1], pre[j:j+1],
                           None if pending is None else tuple(v[j:j+1] for v in pending),
                           None if embedding is None else embedding[j:j+1]) for j in range(b)]
            h, x, pre, post, comb = (torch.cat(v) for v in zip(*rows))
            result = torch.cat([a.forward_prefill(x[j:j+1], pos) for j, a in enumerate(attns)])
        else:
            h, x, pre, post, comb = _layer(layer, h, pre, pending, embedding)
            if layer.attn.rank_indices:
                selected = None
            result, selected = _attention(attns, x, pos, selected)
        if i in (37, 38, 39):
            taps.append(h.float().mean(dim=2).to(torch.bfloat16))
        h, summed, pre, post, comb = moe(i, h, result, post, comb, pre)
        pending = summed, post, comb
    hidden = torch.cat(taps, dim=-1)
    if strict:
        for lane, values in zip(lanes, hidden.split(1)):
            lane.draft.seed_prefill(values, pos)
    else:
        _seed(lanes, hidden, pos)
    head = e.model.layers[-1].f
    last = head.head_input_ref(h, *pending, pre, e.model.norm)
    pair = e.spec_ops.vocab_top1(last.contiguous(), e.model.head, e.model.vocab_start)
    recv = pair.new_empty((e.world * b, 2))
    dist.all_gather_into_tensor(recv, pair)
    anchors = e.spec_ops.vocab_pick(recv).view(b, 1)
    for lane in lanes:
        lane.model.position = lane.model.hash.position = lane.draft.position = pos + _WIDTH
    return [v.clone() for v in anchors.split(1)], [len(cache.tokens)] * b
