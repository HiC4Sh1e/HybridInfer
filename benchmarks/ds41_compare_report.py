"""Validate DS41 rank-zero benchmark logs and compare only equal TP8 inputs."""
import argparse
from collections import defaultdict
import gzip
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from hybridinfer.experiments.benchmark_lengths import measured_length


def summarize(paths, repeats=3):
    if repeats < 1:
        raise ValueError("positive repeat count required")
    buckets, inputs, outputs = defaultdict(list), {}, {}
    modes = {"direct": {"greedy", "dspark", "greedy_graph", "dspark_graph", "dspark_step_graph",
                        "dspark_round_graph", "dspark_context_graph", "dspark_heads_graph",
                        "dspark_inline_graph", "dspark_inline_heads_graph"},
             "tp8": {"tp8"}, "ascend950": {"ascend950"}}
    tokens = None
    for path in paths:
        installed = set()
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        for line in data.decode("utf-8").splitlines():
            row = json.loads(line)
            if row["event"] == "prefix":
                n, full = row["length"], row["full_input"]
                if inputs.setdefault(n, full) != full:
                    raise ValueError(f"different full prompts at {n}")
                installed.add((row["backend"], n))
            if row["event"] != "request":
                continue
            n, mode = row["length"], row["mode"]
            if (row["backend"], n) not in installed or mode not in modes[row["backend"]]:
                raise ValueError(f"missing prefix or wrong mode at {n}/{mode}")
            digest = row["output_digest"]
            if (not row["ok"] or row["hits"] != n-128 or outputs.setdefault(n, digest) != digest
                    or row["phase"] != ("warmup" if row["rep"] == 0 else "measure")):
                raise ValueError(f"invalid run at {n}/{mode}")
            size = measured_length([row])
            if tokens is not None and size != tokens:
                raise ValueError("mixed output lengths")
            tokens = size
            packets = row["packets"]
            if (not packets or packets[0][1] != 1 or sum(count for _, count in packets) != tokens
                    or any(count < 1 or count > 6 for _, count in packets)
                    or any(b[0] < a[0] for a, b in zip(packets, packets[1:]))
                    or not isclose((packets[-1][0]-packets[0][0])/(tokens-1), row["tpot_ms"], abs_tol=1e-6)):
                raise ValueError(f"invalid delivery trace at {n}/{mode}")
            if mode.endswith("_graph"):
                engines = ("target", "draft") if mode == "dspark_graph" else ("target",)
                if mode == "dspark_step_graph":
                    engines = ("draft_step", "verify_step")
                if mode == "dspark_round_graph":
                    engines = ("round",)
                if mode == "dspark_context_graph":
                    engines = ("round", "context")
                if mode == "dspark_heads_graph":
                    engines = ("round_heads", "context")
                if mode == "dspark_inline_graph":
                    engines = ("inline",)
                if mode == "dspark_inline_heads_graph":
                    engines = ("inline_heads",)
                for engine in engines:
                    g = row["graph"][engine]
                    if g["captures"] < 1 or g["replays"] <= g["captures"] or g["eager"]:
                        raise ValueError(f"missing graph reuse at {n}/{mode}/{engine}")
                    previous = buckets[n, mode]
                    if previous and g["replays"] <= previous[-1]["graph"][engine]["replays"]:
                        raise ValueError(f"no new replay at {n}/{mode}/{engine}")
            buckets[n, mode].append(row)
    if not buckets:
        raise ValueError("no verified measurements")
    metrics = {}
    for (n, mode), rows in sorted(buckets.items()):
        if sorted(r["rep"] for r in rows) != list(range(repeats+1)):
            raise ValueError(f"expected one warmup and {repeats} timed requests at {n}/{mode}")
        timed = [r for r in rows if r["rep"] > 0]
        gaps, itl = [], []
        for r in timed:
            packets = r["packets"]
            for (previous, _), (now, count) in zip(packets, packets[1:]):
                gaps.append(now-previous)
                itl.extend([now-previous] + [0.]*(count-1))
        itl.sort()
        spec = [r["speculative_decoding"] for r in timed if r["speculative_decoding"]]
        proposed = sum(s["draft_tokens"] for s in spec)
        accepted = sum(s["accepted_tokens"] for s in spec)
        tpot = mean(r["tpot_ms"] for r in timed)
        rounds = sum(len((r["speculative_decoding"] or {}).get("rounds", r["packets"][1:])) for r in timed)
        metrics[n, mode] = dict(
            length=n, mode=mode, n=repeats, hit_rate=(n-128)/n, ttft_ms=mean(r["ttft_ms"] for r in timed),
            itl_ms=sum(gaps)/rounds, tokens_per_round=len(itl)/rounds,
            tpot_ms=tpot, decode_tps=1000/tpot, e2e_tps=(tokens*1000)/mean(r["elapsed_ms"] for r in timed),
            itl_p50_ms=itl[ceil(len(itl)*.5)-1], itl_p95_ms=itl[ceil(len(itl)*.95)-1],
            itl_p99_ms=itl[ceil(len(itl)*.99)-1], packet_ms=mean(gaps),
            tokens_per_packet=len(itl)/len(gaps), acceptance=accepted/proposed if proposed else None,
            **{k: max(r[k] for r in timed) for k in ("allocated_peak_mib", "reserved_peak_mib", "used_mib")})
    for (n, mode), result in metrics.items():
        stock = metrics.get((n, "tp8"))
        result["speedup_vs_tp8"] = stock["tpot_ms"]/result["tpot_ms"] if stock else None
    return list(metrics.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(summarize(args.logs, args.repeats), indent=2))
