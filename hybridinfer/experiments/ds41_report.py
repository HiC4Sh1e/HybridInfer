"""Offline verification of raw TP8 trial artifacts. Requires HybridRSI."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from hybridrsi.experiment import evaluate_replays

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest
from .ds41_multi_bench import flags
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls, single_plan

LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def packets(path, row, size):
    with np.load(path, allow_pickle=False) as f:
        pk, dt = f["packets"], f["latency_ms"]
    steps = row["steps"]
    require(pk.shape == ((steps, size, 10) if size > 1 else (steps, 10))
            and pk.dtype == np.dtype("<i8") and dt.shape == (steps,)
            and (dt > 0).all() and abs(float(dt.sum()) - row["ms"]) < 1e-5
            and row["mismatches"] == 0, f"invalid packet or duration {path.name}")
    pk = pk.reshape(steps, size, 10)
    c = controls(pk)
    kept = c[..., 1].sum(axis=0)
    require(not flags(pk, pk, BASE + row["length"]).any()
            and kept.tolist() == (row["tokens"] if size > 1 else [row["tokens"]])
            and abs(float(c[..., 2].mean() / 5) - row["accept"]) < 1e-8
            and abs(size * row["ms"] / kept.sum() - row["tpot"]) < 1e-8,
            "invalid cursor, acceptance, token count or TPOT")
    return pk, dt


def traces(path, n, mode="rows"):
    signatures = []
    for rank in range(8):
        tr = [t for t in read(path/f"trace-{rank}.jsonl")
              if t["pos"] == n + BASE and t["mode"] == mode]
        require(len(tr) == 1 and not tr[0]["errors"], "missing or failed fixed-input check")
        h = tr[0]["hashes"]
        require(set(h) == {f"index{i}" for i in (2, 8, 14, 20, 24, 28, 32, 36)} | {"candidates"}
                and all(h.values()), "incomplete index trace")
        signatures.append(h)
    require(all(s == signatures[0] for s in signatures), "index hashes differ between ranks")


def single(job, events, prompt, candidate="rows"):
    n = prompt["length"]
    if candidate == "auto":
        plan = single_plan(n)
        # TP8 is the actual baseline replay paired with the rows candidate.
        # Keep the measured TP8 latency and leave inferential fields blank.
        row = single(job, events, prompt, "rows" if plan == "tp8" else plan)
        if plan == "tp8":
            row.update(plan=plan, tpot_ms=row["tp8_ms"], gain=0.0, tok_s=1000/row["tp8_ms"],
                       ci_low=None, ci_high=None, screen=None)
        return row
    if candidate == "reindex":
        job = job / "reindex"
        events = read(job / "observations.jsonl")
        inputs = [r for r in events if r["event"] == "prompt" and r["length"] == n]
        gates = [r for r in events if r["event"] == "gate" and r["length"] == n]
        require(events[-1]["event"] == "complete" and len(inputs) == len(gates) == 1
                and gates[0]["passed"] and gates[0]["mode"] == candidate
                and all(inputs[0][k] == prompt[k] for k in ("input_hash", "anchor", "hits", "hit_rate")),
                "incomplete or incompatible reindex probe")
    traces(job, n, candidate)
    rows = [r for r in events if r["event"] == "sample" and r["length"] == n]
    require(len(rows) >= 6 and len(rows) % 2 == 0, "too few resident pairs")
    expected = None
    pairs = []
    for i in range(len(rows)//2):
        pair = [None, None]
        for order, row in enumerate(rows[2*i:2*i+2]):
            mode = row["mode"]
            j = (i+order) % 2
            require(mode == ("tp8", candidate)[j] and row["rep"] == i
                    and row["pattern_ok"] and not row["eos"], "invalid alternation or repeated sequence")
            pk, dt = packets(job/f"{n}-{i}-{mode}.npz", row, 1)
            if expected is None:
                expected = pk
            require(not flags(pk, expected, BASE+n).any(), "generation changed between replays")
            seq = [int(x) for v, count in zip(pk[:, 0], controls(pk)[:, 0, 1]) for x in v[4:4+count]]
            require(digest(seq) == row["digest"], "committed outputs differ")
            require(prompt["anchor"] == 35 and np.array_equal(seq, np.resize([406, 345, 420, 334], len(seq))),
                    "unexpected repeated sequence")
            metric = dict(case="repeat", length=n, batch_size=1, accuracy=1, passed=True,
                          tokens=len(seq), tpot_ms=row["tpot"], p95_ms=float(np.percentile(dt, 95)),
                          checked_tokens=6*len(pk), timing_scope="graph+packet_d2h_per_round",
                          prefix_hit_rate=prompt["hit_rate"], input_digest=prompt["input_hash"],
                          output_digest=digest([prompt["anchor"], *seq]))
            pair[j] = dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend950DT", rep=i, order=order,
                           topology="TP8", accuracy=1, passed=True, results=[metric])
        pairs.append(pair)
    result = evaluate_replays(pairs, {"min_prefix_hit": .95, "max_p95_growth": .05})
    case = result["cases"][0]
    return dict(length=n, batch=1, plan=candidate, hit=prompt["hit_rate"], reps=len(pairs), steps=len(expected),
                tp8_ms=case["baseline_ms"], tpot_ms=case["candidate_ms"], gain=case["gain"],
                ci_low=case["paired_ci95"][0], ci_high=case["paired_ci95"][1],
                screen=result["screen_passed"], tok_s=1000/case["candidate_ms"],
                accept=rows[0]["accept"], checked=len(rows)*6*len(expected))


def batch(job, events, prompt, size):
    n = prompt["length"]
    require(len(set(prompt["hashes"][:size])) == size and len(prompt["hits"]) >= size
            and all(v == n-128 for v in prompt["hits"]), "duplicate inputs or incomplete hits")
    smoke = [r for r in events if r["event"] == "batch_smoke" and r["batch"] == size]
    require(len(smoke) == 1 and not smoke[0]["mismatches"], "short prompt check failed")
    rows = [r for r in events if r["event"] == "batch_sample"
            and r["length"] == n and r["batch"] == size]
    require(len(rows) >= 3 and [r["rep"] for r in rows] == list(range(len(rows))), "invalid reps")
    with np.load(job/f"reference-{n}.npz", allow_pickle=False) as f:
        expected = f["packets"][:, :size]
    require(prompt["anchors"][0] == 35 and expected.shape[1] == size, "invalid reference")
    checks = [r for r in events if r["event"] == "batch_state" and r["batch"] == size]
    require(checks and all(r["bad_ranks"] == 0 for r in checks), "internal state mismatch")
    separate = [r for r in events if r["event"] == "separate_embed"
                and r["length"] == n and r["batch"] == size]
    if separate:
        require([r["rep"] for r in separate] == list(range(len(rows))), "invalid embedding pairs")
    for i, row in enumerate(rows):
        pk, _ = packets(job/f"batch-{n}-{size}-{i}.npz", row, size)
        require(not flags(pk, expected, BASE+n).any(), "divergence from independent TP8")
        if separate:
            t = separate[i]["ms"]
            baseline = dict(row, ms=t, tpot=t * size / sum(row["tokens"]))
            original, _ = packets(job/f"separate-{n}-{size}-{i}.npz", baseline, size)
            require(not flags(pk, original, BASE+n).any(), "embedding comparison failed")
    # For an embedding trial we have paired measurements of both graphs.
    # Report the deployed policy and retain the comparison in a separate field.
    costs = [r["tpot"] for r in rows]
    extra = {}
    if separate:
        control = [alt["ms"] * size / sum(r["tokens"]) for alt, r in zip(separate, rows, strict=True)]
        extra = dict(shared_embed_gain=1 - sum(costs) / sum(control))
        if size == 2:
            costs = control
    tpot = mean(costs)
    return dict(length=n, batch=size, plan="grouped", hit=prompt["hit_rate"], reps=len(rows), steps=len(expected),
                tpot_ms=tpot, tok_s=1000*size/tpot, accept=rows[0]["accept"],
                checked=len(rows)*size*6*len(expected), **extra)


def summarize(jobs, lengths=LENGTHS, sizes=(1, 2, 4, 8), candidate="rows"):
    require(candidate in ("rows", "reindex", "auto"), "unknown candidate")
    results, hashes = {}, {}
    for job in jobs:
        events = read(job/"observations.jsonl")
        require(events[-1]["event"] in ("complete", "batch_complete"), "incomplete job")
        require(len([e for e in events if e["event"] == "loaded" and e["capacity"] == 526336]) == 1,
                "unexpected capacity")
        if any(e["event"] == "gate" for e in events):
            short = [e for e in events if e["event"] == "sample" and e["length"] < 100]
            require(len(short) == 2 and [r["mode"] for r in short] == ["tp8", "rows"],
                    "missing short prompt")
            n = short[0]["length"]
            traces(job, n)
            ref, trial = [packets(job/f"{n}-0-{s['mode']}.npz", s, 1)[0] for s in short]
            require(not flags(trial, ref, BASE+n).any(), "short prompt mismatch")
        for row in events:
            if row["event"] not in ("gate", "batch_gate"):
                continue
            n, size = row["length"], row.get("batch", 1)
            if n not in lengths or size not in sizes:
                continue
            key = n, size
            require(row["passed"] and key not in results, "duplicate or failed gate")
            name = "prompt" if size == 1 else "batch_inputs"
            prompts = [p for p in events if p["event"] == name and p["length"] == n]
            require(len(prompts) == 1, "missing or duplicate input")
            p = prompts[0]
            require(p["hit_rate"] == (n-128)/n and p["hit_rate"] >= .95, "invalid prefix hits")
            h = p["input_hash"] if size == 1 else p["hashes"][0]
            require(h and h == hashes.setdefault(n, h), "lane zero input changed")
            if size == 1:
                require(p["hits"] == n-128 and h == row["input_hash"], "input mismatch")
                results[key] = single(job, events, p, candidate)
            else:
                results[key] = batch(job, events, p, size)
    missing = {(n, b) for n in lengths for b in sizes} - results.keys()
    require(not missing and results, f"incomplete matrix {sorted(missing)}")
    return [results[k] for k in sorted(results)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    p.add_argument("--sizes", type=int, nargs="+", default=(1, 2, 4, 8))
    p.add_argument("--candidate", choices=("rows", "reindex", "auto"), default="rows")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = summarize(args.jobs, args.lengths, args.sizes, args.candidate)
    with args.out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames="length batch plan hit reps steps tp8_ms tpot_ms gain ci_low ci_high screen tok_s accept checked shared_embed_gain".split())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
