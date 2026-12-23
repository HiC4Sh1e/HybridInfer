"""Private request state for the external TPOT41 TP8 decoder.

One engine owns the weights, communicator and compute stream. A lane is a
non-owning view on that engine. All lanes execute on the owner's stream,
serializing temporary native workspaces while keeping cross-layer data private.
Allocate lanes before graph capture and retain them for the graph's lifetime.
"""
from __future__ import annotations

from copy import copy

import torch


def _workspace(value, memo):
    """Clone scratch, preserving per-engine aliases such as shared score bins."""
    if isinstance(value, torch.Tensor):
        key = id(value)
        if key not in memo:
            memo[key] = value.clone()
        return memo[key]
    if isinstance(value, dict):
        return {k: _workspace(v, memo) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_workspace(v, memo) for v in value)
    return value


def _private_fields(obj, names):
    result = copy(obj)
    for name in names:
        setattr(result, name, getattr(obj, name).clone())
    return result


def _bank_view(view, old, new):
    # The epilogue addresses every compressed cache via a single flat pointer.
    # Recreate its exact offsets instead of allocating separate KV tensors.
    start = view.storage_offset() - old.storage_offset()
    end = start + view.numel()
    if (not view.is_contiguous() or view.dtype != old.dtype or start < 0
            or end > old.numel() or view.data_ptr() != old.data_ptr() + start * old.element_size()):
        raise ValueError("unexpected compressed-bank layout")
    return new.narrow(0, start, view.numel()).view(view.shape)


def _fork_model(engine, lane):
    old, old_j = engine.model, engine.journal
    model = lane.model = copy(old)
    model.hash = copy(old.hash)
    model.hash.history = torch.full_like(old.hash.history, old.hash.pad)
    model.hash.position = model.position = 0
    model.shared = {}
    journal = lane.journal = copy(old_j)
    journal.rings = torch.zeros_like(old_j.rings)
    journal.history = torch.zeros_like(old_j.history)
    journal.log = torch.zeros_like(old_j.log)
    if hasattr(old_j, "paged"):
        journal.paged = old_j.paged.pool.new(engine.model.position)
        journal.bank = journal.paged.bank
    else:
        journal.bank = torch.zeros_like(old_j.bank)
    model.layers = []
    memo = {}
    for src, ring in zip(old.layers, journal.rings.unbind(), strict=True):
        layer = copy(src)
        attn = layer.attn = copy(src.attn)
        attn.ring = ring
        attn.shared = model.shared
        attn.next_pos = attn.batch = 0
        attn.tail = None
        if attn.produce:
            attn.kv = _bank_view(src.attn.kv, old_j.bank, journal.bank)
            attn.keys = _bank_view(src.attn.keys, old_j.bank, journal.bank)
        for name in ("_state", "_hc_state", "_out_f32"):
            if hasattr(attn, name):
                setattr(attn, name, _workspace(getattr(src.attn, name), memo))
        if layer.engram is not None:
            layer.a = copy(src.a)
            bufs = src.a._engram_bufs
            layer.a._engram_bufs = _private_fields(bufs, vars(bufs))
        model.layers.append(layer)

    lane.input_engram = _private_fields(
        engine.input_engram, ("hist_scratch", "out_assembled", "h_out", "pre_out"))
    lane.input_engram.hash_state = model.hash
    lane.hc_boundary = _private_fields(engine.hc_boundary, ("tmp",))
    lane.normal_attn = _private_fields(engine.normal_attn, ("ws",))
    lane.indexed_attn = copy(engine.indexed_attn)


def _fork_draft(engine, lane):
    draft = lane.draft = copy(engine.draft)
    draft.model = lane.model
    draft.position = 0
    draft.stages = []
    lane.draft_attn = copy(engine.draft_attn)
    lane.draft_attn.stage_states = []
    scratch = ("a_x", "sa_x", "both_f32", "a_qr", "sa_qr", "q_f32", "new_kv",
               "tmp_attn", "a_mix", "sa_mix", "down_f32", "a_down", "sa_down",
               "res_out", "out_f32", "next_pre", "next_post", "next_comb", "tmp_hc")
    for stage, state in zip(engine.draft.stages, engine.draft_attn.stage_states, strict=True):
        fork = copy(stage)
        fork.ring = torch.zeros_like(stage.ring)
        draft.stages.append(fork)
        new_state = _private_fields(state, scratch)
        new_state.stage = fork
        lane.draft_attn.stage_states.append(new_state)
    # Verification and seeding can be separated by another lane's verifier.
    lane.spec_ops = _private_fields(engine.spec_ops, ("prev_cursor",))


def _owner_only(*args, **kwargs):
    raise RuntimeError("use the owning engine to stream or release the shared TP8 transport")


def _fork_graph_buffers(engine, lane):
    lane.npu_graph = None
    # Batch workspaces bind pointers to one ordered list of lanes.
    if hasattr(lane, "_ds41_workspace"):
        lane._ds41_workspace = {}
    lane.close = lane.generate_stream = _owner_only
    lane._recv_pairs_1 = torch.empty_like(engine._recv_pairs_1)
    lane.g_draft_ids = engine.g_draft_ids.clone()
    lane.g_token = lane.g_draft_ids[:, :1]
    lane.g_words = torch.empty_like(engine.g_words)
    lane.g_dummy = lane.g_words[:, :6]
    lane.g_out_pkt = torch.zeros_like(engine.g_out_pkt)
    lane.g_ctrl = lane.g_out_pkt[:2].view(torch.int32)[:3]
    lane.g_cursor, lane.g_keep, lane.g_accepted = lane.g_ctrl.split(1)
    lane.g_target = lane.g_out_pkt[4:].view(1, 6)
    for name in ("g_draft_h", "g_draft_pre", "g_tails", "g_window",
                 "g_proposed", "g_block", "g_tap", "g_pkt_ring"):
        setattr(lane, name, getattr(engine, name).clone())
    lane.g_pkt_cpu = torch.empty_like(engine.g_pkt_cpu, pin_memory=engine.g_pkt_cpu.is_pinned())
    lane.g_pkt_ready = [type(event)() for event in engine.g_pkt_ready]
    lane.g_pkt_copied = [type(event)() for event in engine.g_pkt_copied]


@torch.inference_mode()
def fork_lane(engine, *, copy_state=True):
    """Allocate a lane sharing loaded weights and optionally its prefilled prefix.

    With copy_state=False the bank is empty. Initialize it with copy_prefix
    before restoring the base or seeding a graph. Only the owner may close
    the transport. The caller selects the graph and seeds its anchor token.
    """
    lane = copy(engine)
    _fork_model(engine, lane)
    _fork_draft(engine, lane)
    _fork_graph_buffers(engine, lane)
    if copy_state:
        copy_prefix(engine, lane, engine.model.position)
    return lane


@torch.inference_mode()
def copy_prefix(src, dst, pos: int, *, pinned=False):
    """Fork exactly the current prefill boundary, including an odd C2 tail.

    pos includes the system prefix. A live speculative decode is not a prefill
    snapshot. To fork an earlier position, first restore its window and history.
    Reuse all captured addresses and copy only initialized compressed rows.
    """
    if (type(pos) is not int or not 0 < pos <= src.journal.cap or
            any(pos != n for n in (src.model.position, src.model.hash.position, src.draft.position))):
        raise ValueError("expected a complete prefill at the requested position")
    if (src is dst or src.model.head is not dst.model.head
            or src.journal.cap != dst.journal.cap or src.reducer is not dst.reducer
            or src.journal.bank.data_ptr() == dst.journal.bank.data_ptr()):
        raise ValueError("prefix transfer requires distinct slots from the same TP8 engine")
    pairs = [(x.attn, y.attn) for x, y in zip(src.model.layers, dst.model.layers, strict=True)]
    for old, new in pairs:
        if (old.layer, old.produce, old.r) != (new.layer, new.produce, new.r):
            raise ValueError("incompatible KV source layout")
        if old.produce and old.r > 1 and pos % old.r and old.tail is None:
            raise ValueError("missing uncompressed tail at partial compression boundary")

    slot = getattr(dst.journal, "paged", None)
    shared = pinned and slot is not None
    if shared:
        slot.share_from(src.journal.paged, pos)
    elif slot is not None:
        slot.writable(0, pos)
    dst.journal.rings.copy_(src.journal.rings)
    dst.model.hash.history.copy_(src.model.hash.history)
    for old, new in zip(src.draft.stages, dst.draft.stages, strict=True):
        new.ring.copy_(old.ring)
    dst.model.shared.clear()
    for old, new in pairs:
        new.batch, new.next_pos = 1, pos
        new.tail = None
        if old.produce:
            width = pos // old.r
            if not shared:
                new.kv[:, :width].copy_(old.kv[:, :width])
                new.keys[:, :width].copy_(old.keys[:, :width])
            if pos % old.r:
                new.tail = old.tail.clone()
            dst.model.shared["latent"] = new.kv[:, :width]
            dst.model.shared["keys"] = new.keys[:, :width]
    dst.model.position = dst.model.hash.position = dst.draft.position = pos
