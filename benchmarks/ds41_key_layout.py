"""Interpret a TPOT41 candidate-key probe without reading inactive T6 rows."""
import numpy as np
import torch

MIB = 1 << 20


def owned_rows(abi, rank):
    if abi in (202, 212):
        return range(6)
    if abi not in (302, 312) or not 0 <= rank < 8:
        raise ValueError("expected a supported TP8 diagnostic library")
    lo = (rank % 3) * 2
    return range(lo, lo + 2)


def check_layout(pos, rows, blocks, header, ids, masks):
    """Rebuild all 64 stripes from the original L20 mask, including padding."""
    count = (pos + rows.stop + 7) // 8
    if blocks.shape != (2, count) or len(ids) > 4608 or masks.shape != (2, len(ids)):
        raise ValueError("invalid two-row layout")
    score_pos = pos + (len(ids) - count) * 8
    if header[512:515].tolist() != [score_pos, len(ids), pos]:
        raise ValueError("stale packed cursor or width")
    # The last two blocks share lane 63, even at a causal block boundary.
    groups = (count - 2) // 64
    bounds = np.arange(65) * groups // 64 * 64
    bounds[-1] = count
    live = np.flatnonzero(np.any(blocks > 0, axis=0))
    kept = np.diff(np.searchsorted(live, bounds))
    widths = (kept + 7) // 8 * 8
    if (widths.sum() != len(ids) or not np.array_equal(header[:512:8], widths)
            or not np.array_equal(header[1:512:8], kept)):
        raise ValueError("invalid stripe sizes")
    # ID zero is real data. Only the per-stripe widths identify padding.
    slots = np.arange(len(live)) + np.repeat(np.cumsum(widths - kept), kept)
    holes = np.ones(len(ids), dtype=bool)
    holes[slots] = False
    if (np.any(ids[holes]) or np.any(masks[:, holes]) or not np.array_equal(ids[slots], live)
            or not np.array_equal(masks[:, slots], blocks[:, live])):
        raise ValueError("wrong logical IDs, masks or padding")
    return slots


def check_gather(ws, state, pos, rows, blocks, header, ids, keep):
    """Compare the actual BF16 bytes, excluding holes and the invisible tail."""
    stride = state.pad // 8
    masks = ws[65536:65536+6*stride*4].view(torch.int32).reshape(6, stride)
    local = masks[rows.start:rows.stop, :len(ids)].contiguous().cpu().numpy()
    slots = check_layout(pos, rows, blocks, header, ids, local)
    logical = (ids[slots, None] * 8 + np.arange(8)).ravel()
    logical = logical[logical < pos + rows.stop]
    bank = state.keys[0]
    src = bank.index_select(0, torch.as_tensor(logical, device=bank.device))
    packed = ws[2*MIB:2*MIB+len(ids)*2048].view(torch.int16).reshape(len(ids), 8, 128)
    got = packed.cpu().numpy()[slots].reshape(-1, 128)[:len(logical)]
    # epilogue.asc restores the rejected suffix in the bank before the host
    # can read it. The pre-rollback score planes still cover *all* query rows.
    if not 1 <= keep <= 6:
        raise ValueError("invalid commit width")
    committed = logical < pos + keep
    unequal = np.any(got != src.view(torch.int16).cpu().numpy(), axis=1)
    if np.any(unequal & committed):
        raise ValueError("gathered key bytes differ from committed L20")
    return int(committed.sum()), int((~committed).sum()), int(unequal.sum())
