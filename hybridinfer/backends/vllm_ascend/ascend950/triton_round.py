"""Optional Ascend Triton helpers for the fixed DS41 B1 verification layout."""
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(packed, tables, sizes, ring, positions, slots, draft, history, seq,
             STRIDE: tl.constexpr, NOISE: tl.constexpr, WRITE_SEQ: tl.constexpr):
    # Each group owns its aligned slot row. Read the live mapping at replay.
    g = tl.program_id(0)
    col = tl.arange(0, 16)
    pos = tl.load(packed) + col
    size = tl.load(sizes + g).to(tl.int32)
    circular = tl.load(ring + g).to(tl.int32)
    page = tl.where(circular != 0, 0, pos // size)
    block = tl.load(tables + g * STRIDE + page, mask=col < 6, other=0)
    slot = block.to(tl.int64) * size + pos % size
    tl.store(slots + 16*g + col, tl.where(circular != 0, -1, slot), mask=col < 6)
    if g == 0:
        if WRITE_SEQ:
            tl.store(seq, tl.load(packed) + 6)
        tl.store(positions + col, pos.to(tl.int64), mask=col < 6)
        token = tl.load(packed + 1)
        tl.store(draft + col, tl.where(col == 0, token, NOISE), mask=col < 5)
        previous = tl.load(packed + 2 + col, mask=col < 3, other=-1)
        tl.store(history + col, previous, mask=col < 3)


@triton.jit
def _select(peers, output):
    # One row per program. Scores and IDs are separate FP32 words.
    row = tl.program_id(0)
    index = tl.arange(0, 64)
    rank = index // 8
    address = rank * 96 + row * 16 + (index % 8) * 2
    scores = tl.load(peers + address)
    win = tl.argmax(scores, axis=0)
    ids = tl.load(peers + address + 1).to(tl.int32) + rank * 16160
    token = tl.sum(tl.where(index == win, ids, 0), axis=0)
    tl.store(output + row, token)


def prepare(packed, pages, noise, *, stable=None):
    if packed.shape != (10,) or packed.dtype != torch.int32:
        raise ValueError("fused round requires three history rows")
    if stable is None:
        pos = packed.new_empty(6, dtype=torch.int64)
        slots = pages._aligned(6)
        seq = packed  # unused for WRITE_SEQ=False
    else:
        pos, slots, seq = stable
    draft, history = packed.new_empty(5), packed.new_empty((1, 3))
    _prepare[(len(pages.groups),)](packed, pages._table, pages._sizes, pages._ring,
                                    pos, slots, draft, history, seq,
                                    STRIDE=pages._table.stride(0), NOISE=noise, WRITE_SEQ=stable is not None)
    return pos, slots, draft, history


def select(peers):
    if peers.dtype != torch.float32 or peers.numel() != 768 or not peers.is_contiguous():
        raise ValueError("expected 8 ranks of 48 FP32 vocabulary pairs")
    result = peers.new_empty(6, dtype=torch.int32)
    _select[(6,)](peers, result)
    return result
