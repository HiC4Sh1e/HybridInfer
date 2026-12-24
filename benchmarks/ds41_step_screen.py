"""Screen one resident TP8 comparison using HybridRSI. Never change service defaults."""
import argparse
import gzip
import json
from math import isclose
from pathlib import Path

if __package__:
    from .ds41_compare_report import summarize
else:
    from ds41_compare_report import summarize


def read(path):
    raw = path.read_bytes()
    return list(map(json.loads, (gzip.decompress(raw) if path.suffix == ".gz" else raw).splitlines()))


def validated_pairs(rows, lengths, repeats, reference):
    """Use the actual log order, never manufacture an A/B order from two runs."""
    if len(set(lengths)) != len(lengths) or not lengths or repeats < 3:
        raise ValueError("expected distinct lengths and at least three pairs")
    joint = any(r.get("mode") == "dspark_round_graph" for r in rows)
    modes = ("dspark_graph", "dspark_round_graph" if joint else "dspark_step_graph")
    keys = ("round",) if joint else ("draft_step", "verify_step")
    pairs = [[dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend 950DT", topology="TP8",
                   accuracy=1, passed=True, rep=i, results=[]) for _ in modes] for i in range(repeats)]
    index = 0

    def take(event, length=None):
        nonlocal index
        if index >= len(rows):
            raise ValueError("incomplete resident log")
        item = rows[index]
        index += 1
        if (item["event"], item["backend"], item.get("length")) != (event, "direct", length):
            raise ValueError("unexpected event, backend or length")
        return item

    take("loaded")
    for n in lengths:
        prompt, expected = reference[n]
        if take("prefix", n)["full_input"] != prompt:
            raise ValueError("input differs from TP8")
        previous = None
        for rep in range(repeats+1):
            for order in (0, 1):
                r = take("request", n)
                arm = modes.index(r["mode"])
                if r["rep"] != rep or arm != (order + max(0, rep-1)) % 2:
                    raise ValueError("non-alternating execution")
                if (r["ok"] is not True or r["output_digest"] != expected or r["hits"] != n-128
                        or not isclose(r["hit_rate"], (n-128)/n)):
                    raise ValueError("output or hits differ from TP8")
                packets = r["packets"]
                rounds = r["speculative_decoding"]["rounds"]
                cursor = n+1024
                gaps, delivered = [], 1
                for (t, _), (u, k), (pos, accepted, committed) in zip(
                        packets[:-1], packets[1:], rounds, strict=True):
                    if (pos != cursor or not 0 <= accepted <= 5 or k != committed
                            or k != min(64-delivered, 1+accepted)):
                        raise ValueError("incorrect committed frontier")
                    delivered += k
                    cursor += k
                    gaps.extend([u-t]+[0.]*(k-1))
                if delivered != 64 or not isclose(sorted(gaps)[59], r["itl_p95_ms"], abs_tol=1e-6):
                    raise ValueError("incomplete delivery or incorrect ITL")
                graph = r["graph"]
                if previous is not None:
                    for key in keys:
                        before = previous.get(key, {}).get("replays", 0)
                        if graph[key]["replays"]-before != arm*len(rounds):
                            raise ValueError("step graph was not used by the intended arm")
                previous = graph
                if not rep:
                    continue
                report = pairs[rep-1][arm]
                if report.setdefault("order", order) != order:
                    raise ValueError("order changed between lengths")
                report["results"].append(dict(case="repeat", length=n, batch_size=1, tokens=64, accuracy=1,
                    passed=True, output_digest=expected, input_digest=prompt, checked_tokens=64,
                    timing_scope="host_first_to_last_delivery", prefix_hit_rate=r["hit_rate"],
                    tpot_ms=r["tpot_ms"], p95_ms=r["itl_p95_ms"]))
        check = take("controlled_rejections", n)
        frontier, wanted = n+1024, []
        for a in list(range(6))*3:
            wanted.append([frontier, a, a+1])
            frontier += a+1
        if check["rounds"] != wanted or check["output_digest"] != expected:
            raise ValueError("failed rollback probe")
    take("completed")
    if index != len(rows):
        raise ValueError("unexpected extra data")
    return pairs


def screen(path, lengths, repeats, baseline):
    from hybridrsi.experiment import evaluate_replays
    summary = summarize([path], repeats)
    reference = {}
    for r in read(baseline):
        if r["backend"] != "tp8":
            continue
        if r["event"] == "prefix":
            prompt = r["full_input"]
        elif r["event"] == "request" and r["ok"]:
            reference[r["length"]] = (prompt, r["output_digest"])
    pairs = validated_pairs(read(path), lengths, repeats, reference)
    gates = dict(required=[["repeat", n, 1] for n in lengths], min_gain=.01,
                 min_prefix_hit=.95, max_p95_growth=.05)
    return dict(gates=gates, summary=summary, evaluation=evaluate_replays(pairs, gates))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("--baseline", type=Path, default=Path(__file__).with_name("ds41-direct.jsonl.gz"))
    cli.add_argument("--lengths", type=int, nargs="+", default=[6144, 16384, 65536, 131072, 262144, 524288])
    cli.add_argument("--repeats", type=int, default=5)
    args = cli.parse_args()
    print(json.dumps(screen(args.log, args.lengths, args.repeats, args.baseline), indent=2))
