"""Read AIV counters from the separate profile build, never from timing runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

INDEXED = (2, 8, 14, 20, 24, 28, 32, 36)


def _rate(stamps, host_us):
    count = len(stamps)
    if count < 16 or (np.diff(stamps) <= 0).any():
        raise ValueError("incomplete device trace")
    rate = (int(stamps[-1])-int(stamps[0]))*count/(count-1)/host_us
    if not 900 < rate < 1100:
        raise ValueError(f"unexpected device clock {rate} ticks/us")
    return rate


def phases(data):
    x = data["ticks"]
    if tuple(data["layers"]) != INDEXED or x.shape[1:] != (8, 64, 16):
        raise ValueError("unexpected indexed profile layout")
    rate = _rate(x[:, 0, 0, 0], float(data["elapsed_us"]))
    last = x.max(axis=2)
    # A pure TP8 layer has no exchange marker. Mixing modes is per layer.
    edges = [x[..., 0].min(axis=2), last[..., 1], last[..., 3], last[..., 4],
             np.where(last[..., 6] > 0, last[..., 6], last[..., 4]), last[..., 7], last[..., 9]]
    dt = np.diff(np.stack(edges), axis=0).astype(float)/1000
    if np.any(dt < 0):
        raise ValueError("out-of-order indexed markers")
    # Keep the score/select overlap together with its parallel Q path.
    out = dict(zip(("front", "score", "select_q", "exchange", "gather_mix", "o_reduce"),
                   dt.mean(axis=1), strict=True))
    return dict(out, total=dt.sum(axis=0).mean(axis=0), ticks_us=rate)


def regions(data):
    x = data["ticks"]
    if x.shape[1:] != (85,) or int(data["bad"]):
        raise ValueError("invalid region trace")
    rate = _rate(x[:, 0], float(data["us"]))
    dt = np.diff(x, axis=1)/1000
    if np.any(dt <= 0):
        raise ValueError("unordered region markers")
    gap = float(np.median(dt[:, :2]))
    avg = dt[:, 2:].mean(axis=0)-gap
    by_layer = avg[1:-1].reshape(40, 2)
    normal = np.delete(by_layer[:, 0], INDEXED)
    ref = float(data["reference_ms"])*1000/len(x)
    return dict(draft_embed=avg[0], normal=normal.sum(),
                indexed=by_layer[list(INDEXED), 0].sum(), moe=by_layer[:, 1].sum(),
                verifier=avg[-1], total=avg.sum(), reference=ref, marker=gap,
                residual=avg.sum()/ref-1, ticks_us=rate)


def _average(rows):
    return {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}


def _write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 6) if isinstance(v, np.floating) else v
                        for k, v in row.items()})


def analyze(job, out):
    events = [json.loads(l) for l in (job/"observations.jsonl").read_text().splitlines()]
    if events[-1]["event"] != "profile_complete":
        raise ValueError("missing profile completion")
    lengths = sorted({r["length"] for r in events if r["event"] == "regions"})
    result, indexed = [], []
    for n in lengths:
        for b in (1, 2, 4, 8):
            checks = [r["bad"] for r in events if r["event"] == "regions" and
                      (r["length"], r["batch"]) == (n, b)]
            if checks != [0]:
                raise ValueError("failed region reference")
            ranks = []
            for rank in range(8):
                with np.load(job/f"regions-{n}-{b}-{rank}.npz") as d:
                    ranks.append(regions(d))
            result.append(dict(length=n, batch=b, **_average(ranks)))
        for mode in ("tp8", "rows", "reindex"):
            ranks = []
            for rank in range(8):
                with np.load(job/f"ticks-{n}-{mode}-{rank}.npz") as d:
                    ranks.append(phases(d))
            means = _average(ranks)
            for j, layer in enumerate(INDEXED):
                indexed.append(dict(length=n, mode=mode, layer=layer,
                                    **{k: (v[j] if np.ndim(v) else v) for k, v in means.items()}))
    out.mkdir(exist_ok=True, parents=True)
    _write(out/"regions.csv", result)
    _write(out/"indexed.csv", indexed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    analyze(args.job, args.out)
