"""Recheck raw independent references and alternating resident trial pairs."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from hybridrsi.experiment import evaluate_replays
import numpy as np

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest
from .ds41_multi_bench import flags
from .ds41_report import LENGTHS, read, require, traces
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import batch_plan, controls


def _report(job, given, expected, row, order):
    n, b, i, mode = (row[k] for k in ("length", "batch", "rep", "mode"))
    path = job/f"decode-{n}-{b}-{mode}-{i}.npz"
    with np.load(path, allow_pickle=False) as data:
        pk, dt, ms = data["packets"], data["latency"], float(data["elapsed"])
    require(row["errors"] == 0 and pk.dtype == np.dtype("<i8") and
            dt.shape == (len(pk),) and (dt > 0).all() and
            abs(dt.sum()-ms) < 1e-5 and abs(ms-row["elapsed"]) < 1e-5,
            f"bad clocks or errors in {path.name}")
    require(not flags(pk, expected, BASE+n).any(), f"bad predictions in {path.name}")
    keep = controls(pk)[..., 1]
    tokens = int(keep.sum())
    require(tokens == row["tokens"], "inconsistent token count")
    hist = []
    for lane in range(b):
        seq = [int(k) for v, count in zip(pk[:, lane], keep[:, lane])
               for k in v[4:4+count]]
        hist.extend([given["anchors"][lane], len(seq), *seq])
        if lane == 0:
            require(given["anchors"][0] == 35 and
                    np.array_equal(seq, np.resize([406, 345, 420, 334], len(seq))),
                    "unexpected repetition on first lane")
    metric = dict(case="repeat", length=n, batch_size=b, accuracy=1, passed=True,
                  tokens=tokens, tpot_ms=b * ms / tokens, p95_ms=float(np.percentile(dt, 95)),
                  checked_tokens=6*len(pk)*b, timing_scope="graph+packet_d2h_per_round",
                  prefix_hit_rate=given["hit_rate"], output_digest=digest(hist),
                  input_digest=sha256("".join(given["hashes"][:b]).encode()).hexdigest())
    return dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend950DT", rep=i, order=order,
                topology="TP8", accuracy=1, passed=True, results=[metric])


def _check(job, events, given, expected, b, plan):
    n = given["length"]
    if b == 1:
        traces(job, n, plan)
    elif any(x["event"] == "smoke" for x in events):
        require([x["errors"] for x in events if x["event"] == "smoke" and
                 (x["batch"], x["mode"]) == (b, plan)] == [0], "failed ragged smoke")
    def relevant(key):
        return [x for x in events if x["event"] == key and x["length"] == n
                and x["batch"] == b and x["mode"] in ("tp8", plan) and x["phase"] == "decode"]
    require([(x["mode"], x["errors"]) for x in relevant("gate")] == [("tp8", 0), (plan, 0)],
            "missing warmup or failed correctness gate")
    rows = relevant("trial")
    require(len(rows) >= 6 and len(rows) % 2 == 0, "incomplete trial")
    pairs = []
    for i in range(len(rows)//2):
        pair = [None, None]
        for order, row in enumerate(rows[2*i:2*i+2]):
            j = (order+i) % 2
            require(row["rep"] == i and row["mode"] == ("tp8", plan)[j], "invalid trial order")
            pair[j] = _report(job, given, expected[:, :b], row, order)
        pairs.append(pair)
    result = evaluate_replays(pairs, {"min_prefix_hit": .95, "max_p95_growth": .05})
    case = result["cases"][0]
    before, after = case["baseline_ms"], case["candidate_ms"]
    return dict(length=n, batch=b, plan=plan, hit=given["hit_rate"], reps=len(pairs),
                steps=len(expected), base_ms=before, tpot_ms=after, gain=case["gain"],
                ci_low=case["paired_ci95"][0], ci_high=case["paired_ci95"][1],
                screen=result["screen_passed"], p95_growth=case["p95_growth"],
                base_tok_s=1000*b/before, tok_s=1000*b/after, throughput_gain=before/after-1,
                checked_predictions=len(pairs)*len(expected)*b*6, mismatches=0,
                accept=float(controls(expected[:, :b])[..., 2].mean()/5))


def analyze(job, plans=None):
    events = read(job/"observations.jsonl")
    require(events and events[-1]["event"] == "trials_complete", "unfinished job")
    require(not any(e.get("bad_ranks") for e in events if e["event"] == "capture_check"),
            "invalid startup or diagnostic graph")
    out = []
    seen = set()
    for given in events:
        if given["event"] != "inputs":
            continue
        n = given["length"]
        k = len(given["hashes"])
        require(n not in seen and k in (2, 4, 8) and len(set(given["hashes"])) == k and
                len(given["anchors"]) == k and
                given["hits"] == [n-128]*k and given["hit_rate"] == (n-128)/n >= .95,
                "inconsistent inputs")
        seen.add(n)
        expected = np.load(job/f"ref-{n}.npy", allow_pickle=False)
        require(len(expected) > 0 and expected.shape[1:] == (k, 10) and expected.dtype == np.dtype("<i8") and
                not flags(expected, expected, BASE+n).any(), "bad reference")
        candidates = sorted({(x["batch"], x["mode"]) for x in events
                             if x["event"] == "gate" and x["length"] == n and x["mode"] != "tp8"
                             and (not plans or x["mode"] in plans)})
        for b, plan in candidates:
            require(b in (1, 2, 4, 8) and b <= k, "bad candidate size")
            out.append(_check(job, events, given, expected, b, plan))
    require(out, "no matching candidates")
    return out


def prefill_report(job):
    events = read(job/"observations.jsonl")
    require(events and events[-1]["event"] == "trials_complete", "unfinished job")
    rows = []
    expected = {r["length"]: r for r in events if r["event"] == "inputs"}
    seen = set()
    for r in events:
        if r["event"] != "prefill_trial":
            continue
        n, b = r["length"], r["batch"]
        mode = r.get("mode", "strict" if r.get("strict") else "grouped")
        key = n, b, mode
        require(key not in seen and n in expected and 0 < r["serial"] and 0 < r["grouped"],
                "invalid prefill trial")
        seen.add(key)
        hits = expected[n]["hits"][:b]
        require(hits == [n-128]*b and hits == r.get("hits", hits) and min(hits)/n >= .95,
                "invalid prefill hits")
        if "by_plan" in r:
            require("tp8" in r["by_plan"] and sum(r["by_plan"].values()) == r["errors"],
                    "inconsistent replay checks")
        passed = not (r["bad_ranks"] or r["errors"] or r["local_diff"])
        rows.append(dict(length=n, batch=b, plan=mode, hit=min(hits)/n,
                         serial_s=r["serial"], batch_s=r["grouped"],
                         reduction=1-r["grouped"]/r["serial"], state_bad_ranks=r["bad_ranks"],
                         mismatched_rounds_over_ranks=r["errors"], passed=passed))
    require(rows, "no prefill trials")
    return rows


def matrix(rows, *, prefill=False, short="v14"):
    """Require every selected plan once. Never pick the fastest row per cell."""
    result = []
    for n in LENGTHS:
        for b in ((2, 4, 8) if prefill else (1, 2, 4, 8)):
            plan = short if n < 65536 else "v11"
            if b > 1:
                plan = "paired" if prefill else batch_plan([n] * b, "adaptive")
            match = [r for r in rows if (r["length"], r["batch"], r["plan"]) == (n, b, plan)]
            require(len(match) == 1, f"missing or duplicate case {n}/{b}/{plan}")
            row = match[0]
            if prefill:
                require(row["passed"], f"prefill mismatch {n}/{b}")
            else:
                require(row["reps"] >= 6 and row["steps"] == 40 and not row["mismatches"],
                        f"incomplete replays {n}/{b}")
            result.append(row)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--plans", nargs="+")
    p.add_argument("--prefill", action="store_true")
    p.add_argument("--matrix", action="store_true",
                   help="require all 24 decode cases or all 18 paired prefill cases")
    p.add_argument("--short", choices=("v13", "v14", "v15", "v16"), default="v14",
                   help="single-request short-context graph in --matrix")
    args = p.parse_args()
    rows = prefill_report(args.job) if args.prefill else analyze(args.job, args.plans)
    if args.matrix:
        rows = matrix(rows, prefill=args.prefill, short=args.short)
    with args.csv.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
