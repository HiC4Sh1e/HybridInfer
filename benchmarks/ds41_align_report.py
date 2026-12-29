"""Validate one pair of resident graphs plus the first-start engine answers. No reset required."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .ds41_align import schedule
from .ds41_four_way import metrics
from .ds41_stock_parity import load, probe_set


def quality(stock, samples):
    checked = probe_set(stock, samples)
    if any(x["stock_cached"] != 7040 or x["direct_cached"] != 7040 for x in checked.values()):
        raise ValueError("both engines must record identical actual hits")
    return dict(exact=all(x["exact"] for x in checked.values()), probes=checked)


def report(path, stock):
    from hybridrsi.experiment import evaluate_replays
    from hybridinfer.experiments.benchmark_lengths import measured_length
    rows, ref = load(path), load(stock)
    for backend, data in (("direct", rows), ("vllm", ref)):
        if (data[0]["event"] != "loaded" or data[-1]["event"] != "completed"
                or any(r["backend"] != backend for r in data)):
            raise ValueError("expected complete matching runs")
    head = rows[0]
    if ref[0]["max_seq_len"] != head["capacity"]:
        raise ValueError("cache capacities differ")
    arms, repeats = head["arms"], head["repeats"]
    if len(arms) < 2 or head["primary"] not in arms or "clean" in arms:
        raise ValueError("need a resident control and candidate graph")
    frozen = load(Path(__file__).parent / "data" / "ds41-stock-repeat.jsonl.gz")
    def get_probes(src):
        probes = [r for r in src if r["event"] == "prompt_probe"]
        if [r["suffix"] for r in probes] != [119,93] or any(r["cached_tokens"] != 7040 for r in probes):
            raise ValueError("incomplete stock probes")
        return probes

    if any(x["input_digest"] != y["input_digest"] or x["prefix_digests"] != y["prefix_digests"]
           for x,y in zip(get_probes(ref), get_probes(frozen), strict=True)):
        raise ValueError("stock answers changed from the frozen first start")
    checks = {"clean":quality(ref, rows)}
    requests = defaultdict(list)
    prefixes = {}
    stock_requests = defaultdict(list)
    for row in ref:
        if row["event"] == "prefix":
            if row["length"] in prefixes:
                raise ValueError("duplicate stock prefix")
            prefixes[row["length"]] = row
        if row["event"] == "request":
            stock_requests[row["length"]].append(row)
    lengths = []
    for row in rows:
        if row["event"] == "prefix":
            n = row["length"]
            if (n in lengths or n not in prefixes or any(row[k] != prefixes[n][k]
                                                        for k in ("full_input", "reference"))):
                raise ValueError("different or duplicate input")
            lengths.append(n)
        if row["event"] in ("paired","request"):
            if not lengths or row["length"] != lengths[-1]:
                raise ValueError("request from a different case")
            requests[row["length"]].append(row)
    if not lengths or lengths[0] != 6144:
        raise ValueError("missing cold control")
    for name in arms:
        checks[name] = quality(ref, [dict(r, event="prompt_probe") for r in rows
                                    if r["event"] == "resident_probe" and r["mode"] == name])
    by_arm = {arm: [dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend 950DT", topology="TP8",
                         accuracy=1, passed=True, rep=i, results=[], order=(i+int(j>0))%2)
                    for i in range(repeats)] for j, arm in enumerate(arms)}
    timings = {}
    for n in lengths:
        prompt = prefixes[n]
        gold = prompt["reference"]
        tokens = measured_length(stock_requests[n])
        clean, trials = requests[n][:6], requests[n][6:]
        if (len(clean) != 6 or any(x["event"] != "request" or x["mode"] != "clean" for x in clean)
                or [r["hits"] for r in clean] != [0]+[n-128]*5):
            raise ValueError("expected one cold and five high-hit clean repeats")
        stock_summary = metrics(stock_requests[n], 5, n, gold)
        if ([t["hits"] for t in stock_requests[n][1:]] != [n-128]*5
                or n == 6144 and stock_requests[n][0]["hits"] != 0):
            raise ValueError("unexpected stock hit pattern")
        timings[n] = dict(clean=metrics(clean, 5, n, gold), stock=stock_summary)
        if (any(t["event"] != "paired" for t in trials)
                or [(x["rep"], x["order"], x["mode"]) for x in trials] != list(schedule(arms, repeats))):
            raise ValueError("non-alternating replay order")
        for name in arms:
            logs = [x for x in trials if x["mode"] == name]
            timings[n][name] = metrics(logs, repeats, n, gold)
            for row in logs:
                if (row["hits"] != n-128 or row["replays"] != len(row["speculative_decoding"]["rounds"])
                        or measured_length([row]) != tokens or row["replays"] != (tokens+4)//6):
                    raise ValueError("unexpected replay count or prefix hits")
                if not row["rep"]:
                    continue
                by_arm[name][row["rep"]-1]["results"].append(dict(
                    case="repeat", length=n, batch_size=1, tokens=tokens, accuracy=1, passed=True,
                    output_digest=row["output_digest"], input_digest=prompt["full_input"], checked_tokens=tokens,
                    timing_scope="host_first_to_last_delivery", prefix_hit_rate=row["hit_rate"],
                    tpot_ms=row["tpot_ms"], p95_ms=row["itl_p95_ms"]))
    gates = dict(required=[["repeat", n, 1] for n in lengths], min_gain=.01,
                 min_prefix_hit=.95, max_p95_growth=.05)
    evaluations = {}
    for arm in arms[1:]:
        pairs = [[a, b] for a, b in zip(by_arm[arms[0]], by_arm[arm], strict=True)]
        evaluations[arm] = evaluate_replays(pairs, gates)
    same = all(x["exact"] for x in checks.values())
    screened = same and all(e["screen_passed"] for e in evaluations.values())
    return dict(arms=arms, primary=head["primary"], timings=timings, evaluations=evaluations, checks=checks,
                probes_passed=same, fresh_screen_passed=screened)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("stock", type=Path)
    args = p.parse_args()
    result = report(args.path, args.stock)
    print(json.dumps(result, indent=2))
    if not result["fresh_screen_passed"]:
        raise SystemExit("clean reference, resident replies or performance did not pass")
