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
    context = any(r.get("mode") == "dspark_context_graph" for r in rows)
    if context:
        modes = ("dspark_round_graph", "dspark_context_graph")
        keys = ("context",)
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
                        calls = sum(k == 6 for _, _, k in rounds) if context else len(rounds)
                        if graph[key]["replays"]-before != arm*calls:
                            raise ValueError("step graph was not used by the intended arm")
                    if context and graph["round"]["replays"]-previous["round"]["replays"] != len(rounds):
                        raise ValueError("joint round was skipped")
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



def diagnostics(path, summary, reference):
    from math import isfinite
    from statistics import mean

    suffix = ".jsonl.gz" if path.suffix == ".gz" else ".jsonl"
    prefix = path.name.removesuffix(suffix)
    stages = read(path.with_name(prefix + ".stages" + suffix))
    expected = {(r["length"], r["mode"]) for r in summary}
    records = []
    for r in stages:
        n, mode = r["length"], r["mode"]
        if (n, mode) not in expected:
            raise ValueError("unmatched or duplicate stage trace")
        expected.remove((n, mode))
        if r["rank"] != 0 or r["output_digest"] != reference[n][1]:
            raise ValueError("stage trace has no matching TP8 output")
        names = (("draft", "verify", "commit") if mode in ("dspark_graph", "dspark_step_graph")
                 else ("draft_and_verify", "commit"))
        marks = r["stages"]
        if ([(m["step"], m["stage"]) for m in marks] !=
                [(i, name) for i in range(len(r["rounds"])) for name in names]
                or sum(k for _, _, k in r["rounds"]) != 63):
            raise ValueError("inconsistent stage timeline")
        stats = {}
        for key in ("host_ms", "stream_ms"):
            if not all(isfinite(m[key]) and m[key] >= 0 for m in marks):
                raise ValueError("bad stage duration")
            stats[key] = {name: mean(m[key] for m in marks if m["stage"] == name) for name in names}
        records.append(dict(length=n, mode=mode, **stats))
    if expected:
        raise ValueError("missing instrumented arm")
    probes = read(path.with_name(prefix + ".probes" + suffix))
    if [p["suffix"] for p in probes] != [119, 93]:
        raise ValueError("expected both 6K suffix variants")
    for p in probes:
        greedy, control, trial = p["output_digests"]
        if (not p["rounds_equal"] or not p["control_equal"] or control != trial
                or p["greedy_equal"] != (greedy == trial) or p["control"] != p["candidate"]):
            raise ValueError("inconsistent alternate prompt evidence")
        if "diagnostic" in p and p["diagnostic"]:
            d = p["diagnostic"]
            if not 0 <= d["first_index"] < 32 or p["greedy_equal"]:
                raise ValueError("probe disagrees with recorded split")
        row_ref = p.get("row_reference")
        if row_ref and (row_ref["greedy_equal"] != (row_ref["digest"] == greedy)
                        or row_ref["greedy_equal"] != (row_ref["first_difference"] is None)
                        or sum(k for _, _, k in row_ref["speculation"]["rounds"]) != 31):
            raise ValueError("inconsistent row-wise reference")
        spec = p["candidate"]
        rounds = spec["rounds"]
        if (sum(k for _, _, k in rounds) != 31 or spec["draft_tokens"] != len(rounds)*5
                or spec["accepted_tokens"] != sum(a for _, a, _ in rounds)
                or not isclose(spec["draft_acceptance_rate"], spec["accepted_tokens"]/spec["draft_tokens"])):
            raise ValueError("incorrect probe token count or acceptance")
    return dict(timings=records, probes=probes, all_greedy_equal=all(p["greedy_equal"] for p in probes))


def screen(path, lengths, repeats, baseline, *, include_diagnostics=False):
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
    result = dict(gates=gates, summary=summary, evaluation=evaluate_replays(pairs, gates))
    if include_diagnostics:
        result["diagnostics"] = diagnostics(path, summary, reference)
    result["repeat_screen_passed"] = result["evaluation"]["screen_passed"]
    result["greedy_parity"] = result.get("diagnostics", {}).get("all_greedy_equal")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("--baseline", type=Path, default=Path(__file__).with_name("ds41-direct.jsonl.gz"))
    cli.add_argument("--lengths", type=int, nargs="+", default=[6144, 16384, 65536, 131072, 262144, 524288])
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--diagnostics", action="store_true", help="validate the stage and probe sidecars")
    args = cli.parse_args()
    print(json.dumps(screen(args.log, args.lengths, args.repeats, args.baseline,
                            include_diagnostics=args.diagnostics), indent=2))
