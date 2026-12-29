"""Cross-process DS41 delivery comparison. A strict pairing test still needs ds41_step_screen."""
from collections import defaultdict
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median
import argparse
import gzip
import json

from hybridinfer.core.timing import round_timing
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, measured_length, repeat_reference
from hybridinfer.models.ds41 import digest
if __package__:
    from .ds41_stock_parity import probe_set
else:
    from ds41_stock_parity import probe_set

LABELS = {
    "tp8": "TPOT41-Stock",
    "ascend950": "TPOT41-Optimized",
    "vllm": "vLLM-Ascend-Stock",
    "direct": "vLLM-Ascend-Direct",
}
LENGTHS = (6144, 16384, 65536, 131072, 262144)


def read(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return list(map(json.loads, data.splitlines()))


def count_spec(spec):
    if not spec:
        return None
    if "num_draft_tokens" in spec:
        a, d = spec["num_accepted_draft_tokens"], spec["num_draft_tokens"]
    else:
        a, d = spec["accepted_tokens"], spec["draft_tokens"]
    if "rounds" in spec:
        if (sum(row[1] for row in spec["rounds"]) != a or len(spec["rounds"])*5 != d
                or any(not 0 <= row[1] <= 5 for row in spec["rounds"])):
            raise ValueError("inconsistent round acceptance")
    if "acceptance_histogram" in spec:
        bins = spec["acceptance_histogram"]
        if (len(bins) != 6 or sum(bins)*5 != d or sum(i*k for i,k in enumerate(bins)) != a
                or any(type(k) is not int or k < 0 for k in bins)):
            raise ValueError("inconsistent verification histogram")
    if not 0 <= a <= d or d and not isclose(a/d, spec["draft_acceptance_rate"]):
        raise ValueError("invalid speculative counters")
    return a, d


def metrics(samples, repeats, n, expected):
    if (len(samples) != repeats+1 or [r["rep"] for r in samples] != list(range(repeats+1))
            or [r["phase"] for r in samples] != ["warmup"]+["measure"]*repeats):
        raise ValueError("incomplete or duplicate warmups/requests")
    tokens = measured_length(samples)
    gaps, rates, counts, rounds = [], [], [], []
    for r in samples:
        if r["ok"] is not True or r["output_digest"] != expected:
            raise ValueError("output differs from TPOT41-Stock")
        packets = r["packets"]
        if not packets or sum(k for _, k in packets) != tokens or any(k < 1 or not isfinite(t) for t, k in packets):
            raise ValueError("unexpected number of delivered tokens")
        intervals = [0.]*(packets[0][1]-1)
        for (t, _), (u, k) in zip(packets, packets[1:]):
            intervals.extend([u-t]+[0.]*(k-1))
        if (min(intervals) < 0 or r["tpot_ms"] <= 0 or not isclose(mean(intervals), r["tpot_ms"])
                or not isclose(sorted(intervals)[ceil(.95*(tokens-1))-1], r["itl_p95_ms"], abs_tol=1e-6)
                or not isclose(packets[0][0], r["ttft_ms"])):
            raise ValueError("bad delivery timeline")
        if not r["rep"]:
            continue
        spec = r["speculative_decoding"]
        if spec and "rounds" in spec:
            cursor = n+1024
            for (pos, accepted, delivered), (_, k) in zip(spec["rounds"], packets[1:], strict=True):
                if pos != cursor or k != delivered or not 1 <= k <= accepted+1:
                    raise ValueError("rounds do not match delivered packets")
                cursor += k
        timing = round_timing(packets, r["speculative_decoding"], engine=r["backend"] == "vllm")
        if timing["itl_ms"] is None or ("itl_ms" in r and not isclose(timing["itl_ms"], r["itl_ms"])):
            raise ValueError("missing round times or inconsistent ITL")
        rounds.append(timing)
        gaps.extend(intervals)
        counts.append(count_spec(spec))
        if r["hits"] is not None:
            if not 0 <= r["hits"] <= n or not isclose(r["hits"]/n, r["hit_rate"]):
                raise ValueError("invalid user-prefix accounting")
            rates.append(r["hit_rate"])
    gaps.sort()
    hit = min(rates) if len(rates) == repeats else None
    tp = mean(gaps)
    acceptance = None
    if None not in counts and sum(d for _, d in counts):
        acceptance = sum(a for a, _ in counts)/sum(d for _, d in counts)
    total_rounds = sum(x["decode_rounds"] for x in rounds)
    # Break out a slow transition out of prefill only when delivery and
    # verification counts agree, preserving it in ITL and TPOT.
    matched = all(not t["itl_estimated"] and t["decode_rounds"] == len(r["packets"])-1
                  and r["packets"][0][1] == 1 for t, r in zip(rounds, samples[1:]))
    first_round = mean(r["packets"][1][0]-r["packets"][0][0] for r in samples[1:]) if matched else None
    later_round = ((sum(gaps)-first_round*repeats)/(total_rounds-repeats)
                   if matched and total_rounds > repeats else None)
    slowest = max(((b[0]-a[0], r["rep"], k) for r in samples[1:]
                   for k, (a, b) in enumerate(zip(r["packets"], r["packets"][1:]), 1)),
                  default=None) if matched else None
    return dict(length=n, measured=repeats, output_digest=expected, min_hit_rate=hit,
                median_request_tpot_ms=median(r["tpot_ms"] for r in samples[1:]),
                max_round_ms=slowest[0] if slowest else None,
                max_round_rep=slowest[1] if slowest else None, max_round_index=slowest[2] if slowest else None,
                first_round_ms=first_round, later_round_ms=later_round,
                itl_ms=sum(gaps)/total_rounds, rounds_per_request=total_rounds/repeats,
                tokens_per_round=len(gaps)/total_rounds, itl_estimated=any(x["itl_estimated"] for x in rounds),
                itl_sources=sorted({x["itl_source"] for x in rounds}),
                eligible=hit is not None and hit >= .95, acceptance=acceptance,
                ttft_ms=mean(r["ttft_ms"] for r in samples[1:]), tpot_ms=tp,
                token_gap_p95_ms=gaps[ceil(len(gaps)*.95)-1], token_gap_p99_ms=gaps[ceil(len(gaps)*.99)-1],
                decode_tps=1000/tp, e2e_tps=(tokens*1000)/mean(r["elapsed_ms"] for r in samples[1:]))


def compare(paths, mode, repeats=5, lengths=LENGTHS):
    rows, probes = [], {}
    if set(paths) != set(LABELS) or repeats < 1:
        raise ValueError("need four runs and positive repeats")
    reference = read(Path(__file__).parent / "data" / "ds41-direct.jsonl.gz")
    prompts = {r["length"]: r["full_input"] for r in reference
               if r["backend"] == "tp8" and r["event"] == "prefix"}
    gold = {r["length"]: r["output_digest"] for r in reference
            if r["backend"] == "tp8" and r["event"] == "request" and r["ok"]}
    all_lengths = set()
    for backend, label in LABELS.items():
        samples = defaultdict(list)
        data = read(paths[backend])
        if (not data or data[0]["event"] != "loaded" or data[-1]["event"] != "completed"
                or any(r["backend"] != backend for r in data)):
            raise ValueError(f"{label} missing completed run")
        tokens = measured_length(r for r in data if r["event"] == "request")
        all_lengths.add(tokens)
        if len(all_lengths) != 1:
            raise ValueError("cannot compare different output lengths")
        if tokens >= MIN_OUTPUT:
            gold = dict.fromkeys(gold, digest(repeat_reference(tokens)))
        seen = set()
        for r in data:
            if r["event"] == "prefix":
                n = r["length"]
                if n in seen or r["full_input"] != prompts[n]:
                    raise ValueError(f"{label} input mismatch")
                seen.add(n)
            elif r["event"] == "request" and r["mode"] == (mode if backend == "direct" else backend):
                if r["length"] not in seen:
                    raise ValueError("request before prefix")
                samples[r["length"]].append(r)
            elif r["event"] == "prompt_probe":
                if backend == "direct" and r.get("mode", mode) != mode:
                    raise ValueError("direct probe recorded under a different replay mode")
                size, series = r["suffix"], r["prefix_digests"]
                if len(series) != (32 if tokens == 64 else tokens) or series[-1] != r["output_digest"] or size not in (119, 93):
                    raise ValueError("invalid non-repeat probe")
                if backend == "tp8":
                    probes[size] = dict(prompt=r["input_digest"], reference=series, results={})
                probe = probes[size]
                if r["input_digest"] != probe["prompt"] or label in probe["results"]:
                    raise ValueError("different or duplicate prompts")
                first = next((i for i, (a,b) in enumerate(zip(series, probe["reference"])) if a != b), None)
                spec = r["speculative_decoding"]
                accepted, proposed = count_spec(spec)
                steps = (sum(spec["acceptance_histogram"]) if backend == "vllm" else len(spec["rounds"]))
                if not steps or proposed != steps*5:
                    raise ValueError("inconsistent alternate prompt round count")
                probe["results"][label] = dict(exact=first is None, first_difference=first,
                                               output_digest=r["output_digest"], decode_rounds=steps,
                                               draft_accepted=accepted, proposed=proposed,
                                               acceptance=accepted/proposed, tokens_per_round=(len(series)-1)/steps)
        for n in lengths:
            summary = metrics(samples[n], repeats, n, gold[n])
            rows.append(dict(backend=label, **summary))
    if set(probes) != {119, 93} or any(set(p["results"]) != set(LABELS.values()) for p in probes.values()):
        raise ValueError("both non-repeating probes are required on all four backends")
    # Compare full token-prefix digests, not decoded text, draft schedules
    # or agreement with TPOT41. A different backend may have its own reference.
    engine_parity = probe_set(read(paths["vllm"]), read(paths["direct"]))
    for probe in probes.values():
        del probe["reference"]
        probe["reference_backend"] = LABELS["tp8"]
    for row in rows:
        ref = next(r for r in rows if r["backend"] == LABELS["ascend950"] and r["length"] == row["length"])
        row["tpot_reduction_vs_optimized"] = (1-row["tpot_ms"]/ref["tpot_ms"]
                                              if row["eligible"] and ref["eligible"] else None)
    return dict(direct_mode=mode, results=rows, alternate=probes,
                direct_vs_vllm_stock=engine_parity,
                direct_matches_vllm_stock=all(r["exact"] for r in engine_parity.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in LABELS:
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mode", required=True, help="one Direct graph mode across all lengths")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    summary = compare({k: getattr(args, k) for k in LABELS}, args.mode, args.repeats)
    print(json.dumps(summary, indent=2))
    if not summary["direct_matches_vllm_stock"]:
        raise SystemExit("direct output differs from vLLM-Ascend-Stock")
