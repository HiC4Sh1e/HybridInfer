"""Compare cache experiments against a fixed, independently captured first-start answer."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

if __package__:
    from .ds41_stock_parity import compare_probe, fingerprint, load
else:
    from ds41_stock_parity import compare_probe, fingerprint, load


def first(left, right):
    for i, (x,y) in enumerate(zip(left, right), 1):
        if x != y:
            return i
    return None if len(left) == len(right) else min(len(left),len(right))+1


def reference(path):
    rows = load(path)
    if rows[-1]["event"] != "completed" or any(r["backend"] != "vllm" for r in rows):
        raise ValueError("not a completed original engine reference")
    reqs = [r for r in rows if r.get("length") == 6144 and r["event"] == "request"]
    probes = [r for r in rows if r["event"] == "prompt_probe"]
    prefix, = [r for r in rows if r.get("length") == 6144 and r["event"] == "prefix"]
    if ([r["rep"] for r in reqs] != list(range(6))
            or any(not r["ok"] or r["output_digest"] != prefix["reference"] for r in reqs)
            or [r["engine_cached_tokens"] for r in reqs] != [0]+[7040]*5
            or [r["suffix"] for r in probes] != [119,93]
            or any(r["cached_tokens"] != 7040 for r in probes)):
        raise ValueError("incomplete clean engine reference")
    return prefix, probes


def cases(path, backend, control):
    prefix, probes = control
    rows = load(path)
    if (rows[0]["event"] != "loaded" or rows[-1]["event"] != "completed"
            or any(r["backend"] != backend for r in rows)):
        raise ValueError("incomplete cache experiment")
    result = defaultdict(list)
    for row in rows[1:-1]:
        if row["event"] == "domain" and backend == "direct":
            continue
        if row["event"] != "sample":
            raise ValueError("unexpected event")
        case, index = row["case"], row["index"]
        expected = 0 if index == 0 and case not in ("resident","return") else 7040
        if row["expected_hits"] != expected or row["cached_tokens"] != expected:
            raise ValueError("incorrect cache hits")
        if index < 6:
            if (row["input_digest"] != prefix["full_input"] or row["output_digest"] != prefix["reference"]
                    or row["suffix"] != 128):
                raise ValueError("incorrect repeated request")
        elif index in (6, 7):
            compare_probe(probes[index-6], row)
        else:
            raise ValueError("extra probes")
        if (len(result[case]) != index or row["length"] != 6144
                or next(reversed(result)) != case):
            raise ValueError("unexpected order or length")
        result[case].append(row)
    if (not result or next(iter(result)) != "initial" or any(len(v) != 8 for v in result.values())):
        raise ValueError("need six repeats and two probes in every domain")
    return rows[0], dict(result)


def attention_diff(a, b):
    if not a or not b:
        return None
    result = []
    for x, y in zip(a, b, strict=True):
        key = ("start", "count", "layer")
        if any(x[k] != y[k] for k in key):
            raise ValueError("incomparable attention call order")
        diff = {}
        for name in ("query", "output", "ordered", "sorted", "lengths"):
            src, dest = (x, y) if name in ("query", "output") else (x["indices"] or {}, y["indices"] or {})
            if name not in src and name not in dest:
                continue
            left, right = src.get(name), dest.get(name)
            if left == right:
                continue
            if (not isinstance(left,dict) or not isinstance(right,dict) or
                    left["shape"] != right["shape"] or left["dtype"] != right["dtype"]):
                diff[name] = "layout"
            else:
                changed = first(left["chunks"],right["chunks"])
                diff[name] = x["start"]+128*(changed-1)
        if "operator" in x and "operator" in y:
            fields = sorted(k for k in set(x["operator"])|set(y["operator"])
                            if x["operator"].get(k) != y["operator"].get(k))
            if fields:
                diff["operator_fields"] = fields
        if diff:
            result.append(dict(layer=x["layer"], start=x["start"], first_changed_chunk=diff))
    return result


def trace_diff(a, b):
    if not a or not b:
        return None
    fields = ("start", "count", "positions", "tokens", "history", "tables", "slot_hash", "hidden")
    result = {}
    for label, keys in (("prefill", fields), ("decode", fields[:5])):
        left, right = a[label], b[label]
        result[label] = {k: first([x[k] for x in left], [x[k] for x in right]) for k in keys}
    pages = []
    for left, right in zip(a["prefill"], b["prefill"]):
        x, y = left.get("pages",{}), right.get("pages",{})
        common = set(x).intersection(y)
        changed = [k for k in common if x[k] != y[k]]

        def order(name):
            layer = re.search(r"layers\.(\d+)", name)
            return int(layer[1]) if layer else 1000, name

        pages.append(dict(comparable=len(common), missing=len(set(x)^set(y)), different=len(changed),
                          first=min(changed, key=order) if changed else None))
    if a["prefill"] and b["prefill"]:
        x, y = (t["prefill"][0].get("source_pages") for t in (a,b))
        if x and y:
            result["first_source_page_difference"] = {
                k:first(x.get(k,[]),y.get(k,[])) for k in sorted(set(x)|set(y))}
    result["closed_pages"] = pages
    # The first request in a resident group is a 128-row hit rather
    # than a four-chunk cold fill. There is no common stage to compare.
    same_shape = all(result["prefill"][k] is None for k in ("start","count"))
    result["attention"] = attention_diff(a.get("attention"), b.get("attention")) if same_shape else None
    return result


def answer_report(control, case):
    results = []
    for gold, trial in zip(control[1],case[6:],strict=True):
        spec = trial["speculative_decoding"]
        rounds = spec["num_spec_steps"] if "num_spec_steps" in spec else len(spec["rounds"])
        if (sum(trial["packet_counts"]) != len(trial["prefix_digests"])
                or not 1 <= rounds < len(trial["prefix_digests"])
                or any(x <= 0 for x in trial["packet_counts"])):
            raise ValueError("incorrect probe packet or round count")
        results.append(dict(suffix=trial["suffix"], digest=trial["output_digest"], rounds=rounds,
                            acceptance=spec["draft_acceptance_rate"],
                            first_difference=first(fingerprint(gold),fingerprint(trial))))
    return results


def compare(stock, direct, gold):
    control = reference(gold)
    head, base = cases(stock, "vllm", control)
    report = {}
    trials = {}
    if direct:
        other, trials = cases(direct, "direct", control)
        if (other["capacity"], other["chunk"]) != (head["capacity"], head["chunk"]):
            raise ValueError("different capacity or chunk size")
    for label, result in (("vllm", base), ("direct", trials)):
        if not result:
            continue
        report[label] = {}
        for case, requests in result.items():
            report[label][case] = dict(
                answers=answer_report(control, requests),
                vs_initial={str(k):trace_diff(base["initial"][k]["trace"], requests[k]["trace"])
                            for k in (0,5,6,7)},
            )
    first_start = all(r["first_difference"] is None for r in report["vllm"]["initial"]["answers"])
    direct_match = (all(r["first_difference"] is None for r in report["direct"]["initial"]["answers"])
                    if direct else None)
    return dict(capacity=head["capacity"], chunk=head["chunk"], domains=report,
                stock_reproduced=first_start, direct_reproduced=direct_match,
                cold_pair_exact=first_start and direct_match if direct else None)


def source_comparison(profile, direct, gold):
    """Compare the untimed stock controls in a performance run with a placement study."""
    frozen = reference(gold)
    reference_header = load(profile)[0]
    prefix, probes = reference(profile)
    if (any(prefix[k] != frozen[0][k] for k in ("full_input", "reference"))
            or not all(compare_probe(x, y)["exact"] for x, y in zip(frozen[1], probes, strict=True))):
        raise ValueError("stock controls differ from clean reference")
    info, runs = cases(direct, "direct", frozen)
    if (reference_header.get("groups") != info["groups"] or reference_header["chunk"] != info["chunk"]
            or reference_header["max_seq_len"] != info["capacity"]):
        raise ValueError("different cache layout, chunk size or capacity")
    cold, = [r for r in load(profile) if r["event"] == "request" and r["length"] == 6144 and r["rep"] == 0]
    observed = {0: cold["trace"], 6: probes[0]["trace"], 7: probes[1]["trace"]}
    checked = {}
    for name, samples in runs.items():
        compare_to_stock, compare_to_initial = {}, {}
        for i, trace in observed.items():
            live = samples[i]["trace"]
            if not live or not live.get("attention") or not trace.get("attention"):
                raise ValueError("expected both sets of attention observations")
            compare_to_stock[i] = trace_diff(trace, live)
            compare_to_initial[i] = trace_diff(runs["initial"][i]["trace"], live)
        checked[name] = dict(answers=answer_report(frozen, samples), vs_stock=compare_to_stock,
                             vs_direct_initial=compare_to_initial)
    return dict(stock_blocks=reference_header["blocks"], direct_blocks=info["blocks"],
                after_clean=info.get("resident", False), cases=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("direct", type=Path, nargs="?")
    parser.add_argument("--gold", type=Path, default=Path(__file__).parent / "data" / "ds41-stock-repeat.jsonl.gz")
    parser.add_argument("--require-repeatable", action="store_true")
    parser.add_argument("--profile-trace", action="store_true",
                        help="read stock warmup and probe traces from ds41_vllm_stock --trace-prefill")
    args = parser.parse_args()
    if args.profile_trace:
        if not args.direct:
            parser.error("need the placement study")
        details = source_comparison(args.stock, args.direct, args.gold)
        print(json.dumps(details, indent=2))
        cases_to_check = details["cases"] if args.require_repeatable else {"initial": details["cases"]["initial"]}
        if any(a["first_difference"] is not None for c in cases_to_check.values() for a in c["answers"]):
            raise SystemExit("placement answers differ from the frozen reference")
        raise SystemExit(0)
    summary = compare(args.stock, args.direct, args.gold)
    print(json.dumps(summary, indent=2))
    if not summary["stock_reproduced"] or summary["direct_reproduced"] is False:
        raise SystemExit("clean startup does not match the frozen engine probes")
    if args.require_repeatable and any(r["first_difference"] is not None
                                      for arm in summary["domains"].values()
                                      for group in arm.values() for r in group["answers"]):
        raise SystemExit("a later cache domain does not reproduce the clean reference")
