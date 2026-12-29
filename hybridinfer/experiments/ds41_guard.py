"""Non-timed checks for poisoned graphs and invalid independent references."""
import json

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, sync
from .ds41_multi_bench import _agree
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls


def _finite(lanes):
    pairs = {}
    for j, lane in enumerate(lanes):
        pairs[f"{j}/tap"] = lane.g_tap
        for i in (2, 8, 14, 20, 24, 28, 32, 36):
            st = lane.model.layers[i].attn._state
            pairs[f"{j}/out{i}"] = st["out_f32_16"][:6]
            if i == 2:
                for k in ("hc_y", "new_kv", "q_rot_16", "down_f32_16", "picked", "kv_ring"):
                    pairs[f"{j}/{k}"] = st[k][:6]
    valid = torch.stack([torch.isfinite(v).all() for v in pairs.values()]).tolist()
    return [k for k, ok in zip(pairs, valid) if not ok]


def probe(bench, lanes, graph, name, expected=None):
    e = lanes[0]
    for lane in lanes:
        lane._restore_base_1024()
        lane._seed_graph_state(BASE, lane.base_anchor)
    sync()
    graph.replay()
    sync()
    e.reducer.check()
    pk = torch.stack([l.g_out_pkt.reshape(-1) for l in lanes]).cpu().numpy()
    check = np.concatenate((controls(pk), pk[:, 4:]), axis=-1)
    bad = _finite(lanes)
    fail = _agree(e, bool(bad) or (expected is not None and (check != expected).any()))
    bench.record("capture_check", name=name, nonfinite=bad[:20], bad_ranks=fail,
                 kept=controls(pk)[:, 1].tolist())
    if fail:
        with (bench.OUT/f"capture-failure-{e.rank}.json").open("w") as f:
            json.dump(dict(stage=name, nonfinite=bad, packet=check.tolist()), f)
        raise RuntimeError(f"{name} is non-finite or diverged from the startup TP8 graph")
    for lane in lanes:
        lane._restore_base_1024()
        lane._seed_graph_state(BASE, lane.base_anchor)
    sync()
    return check[:1]


def check_reference(e, refs, starts):
    keep = controls(refs)[:, 0, 1]
    seq = [v for row, count in zip(refs[:, 0], keep) for v in row[4:4+count]]
    valid = (int(starts[0][1].item()) == 35 and
             np.array_equal(seq, np.resize([406, 345, 420, 334], len(seq))))
    if _agree(e, not valid):
        raise RuntimeError("independent TP8 failed the known repeat sequence")
