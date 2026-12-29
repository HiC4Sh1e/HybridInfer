"""Audit two TPOT41 revisions using TP8 delivery, not profiler durations."""
from pathlib import Path
import argparse
import json
from statistics import stdev

from hybridinfer.experiments.benchmark_lengths import measured_length, repeat_reference
from hybridinfer.models.ds41 import digest

if __package__:
    from .ds41_four_way import LENGTHS, count_spec, metrics, read
else:
    from ds41_four_way import LENGTHS, count_spec, metrics, read


ROOT = Path(__file__).parent / "data"
CASES = {
    "old_stock": ("four-stock", "tp8", None),
    "old_optimized": ("four-optimized", "ascend950", None),
    "initial": ("five-initial", "ascend950", "five_rows"),
    "stock": ("five-stock", "tp8", "five"),
    "optimized": ("five-optimized", "ascend950", "five_rows"),
    "default": ("five-default", "tp8", "upstream"),
}


def select(rows, event):
    return [r for r in rows if r["event"] == event]


def check_header(rows, backend, profile):
    if ([r["event"] for r in rows if r["event"] in ("loaded", "completed")] != ["loaded", "completed"]
            or rows[0]["event"] != "loaded" or rows[-1]["event"] != "completed"
            or any(r["backend"] != backend for r in rows)):
        raise ValueError("expected a completed run on the specified backend")
    header = rows[0]
    if header.get("tpot41_profile") != profile:
        raise ValueError("unexpected graph profile")
    if profile:
        enabled = profile != "upstream"
        if (header.get("capacity") != 524288 or header.get("row_split") is not (profile == "five_rows")
                or any(header.get(k) is not enabled for k in
                       ("target_40l", "draft_chain", "verifier_seed", "draft_tail_input"))):
            raise ValueError("native graph did not use the requested switches")
    return header


def probes(rows):
    found = {}
    size = measured_length(select(rows, "request"))
    probe_size = 32 if size == 64 else size
    for r in select(rows, "prompt_probe"):
        k = r["suffix"]
        ids = r["prefix_digests"]
        if (k in found or r["length"] != 6144 or len(ids) != probe_size or ids[-1] != r["output_digest"]
                or r.get("cached_tokens", 6016) != 6016):
            raise ValueError("incorrect probe length, hit or hash chain")
        count_spec(r["speculative_decoding"])
        found[k] = r
    if set(found) != {93, 119}:
        raise ValueError("expected both diagnostic suffixes")
    return found


def compare_probes(ref, rows):
    result = []
    for k, r in probes(rows).items():
        if ref[k]["input_digest"] != r["input_digest"]:
            raise ValueError("changed probe input")
        mismatch = next((i for i, (a, b) in enumerate(
            zip(ref[k]["prefix_digests"], r["prefix_digests"], strict=True), 1) if a != b), None)
        result.append(dict(suffix=k, first_difference=mismatch, output_digest=r["output_digest"],
                           same_rounds=ref[k]["speculative_decoding"]["rounds"] == r["speculative_decoding"]["rounds"]))
    return result


def summarize(rows, backend, profile, reference, repeats=5):
    header = check_header(rows, backend, profile)
    prefixes = select(rows, "prefix")
    if ([r["length"] for r in prefixes] != list(LENGTHS)
            or [(r["length"], r["full_input"]) for r in prefixes] !=
               [(r["length"], r["full_input"]) for r in select(reference, "prefix")]):
        raise ValueError("missing, reordered or changed inputs")
    gold = {r["length"]: r["output_digest"] for r in select(reference, "request")}
    requests = select(rows, "request")
    if measured_length(requests) != measured_length(select(reference, "request")):
        raise ValueError("cannot pool legacy and current output lengths")
    if len(requests) != len(LENGTHS)*(repeats+1):
        raise ValueError("incomplete matrix")
    table = []
    for p in prefixes:
        n = p["length"]
        group = [r for r in requests if r["length"] == n]
        if any(r["mode"] != backend or r["hits"] != n-128 for r in group):
            raise ValueError("unexpected plan or prefix hit")
        m = metrics(group, repeats, n, gold[n])
        if not m["eligible"] or m["itl_estimated"] or m["acceptance"] is None:
            raise ValueError("a comparison needs measured rounds and 95% prefix hits")
        m.update(install_s=p["install_s"], warmup_ttft_ms=group[0]["ttft_ms"],
                 warmup_tpot_ms=group[0]["tpot_ms"],
                 samples_ms=[r["tpot_ms"] for r in group[1:]],
                 stdev_tpot_ms=stdev(r["tpot_ms"] for r in group[1:]))
        table.append(m)
    return dict(profile=profile, startup_s=header["startup_s"], used_mib=header["used_mib"],
                rows=table, probes_vs_old_stock=compare_probes(probes(reference), rows))


def delta(a, b):
    """Positive means a shorter elapsed time with b."""
    out = []
    for x, y in zip(a["rows"], b["rows"], strict=True):
        if x["length"] != y["length"] or x["output_digest"] != y["output_digest"]:
            raise ValueError("mismatched scenarios")
        change = {k[:-3]+"_drop_pct": 100*(1-y[k]/x[k]) for k in ("tpot_ms", "itl_ms", "ttft_ms")}
        out.append(dict(length=x["length"], **change))
    return out


def compare(root=ROOT, include_default=False, include_initial=False):
    paths = {k: root / f"ds41-{v[0]}.jsonl.gz" for k, v in CASES.items()
             if (k != "default" or include_default) and (k != "initial" or include_initial)}
    data = {k: read(p) for k, p in paths.items()}
    profiles = {k: summarize(v, *CASES[k][1:], data["old_stock"]) for k, v in data.items()}
    pairs = [("old_stock", "stock"), ("old_optimized", "optimized"), ("stock", "optimized")]
    if include_initial:
        pairs.extend((("stock", "initial"), ("initial", "optimized")))
    if include_default:
        pairs.append(("default", "stock"))
    probes_by_case = {k: compare_probes(probes(data["stock"]), v) for k, v in data.items() if k != "stock"}
    return dict(runs=profiles, probes_vs_new_stock=probes_by_case,
                comparisons={f"{a}_to_{b}": delta(profiles[a], profiles[b]) for a, b in pairs})


def paired_report(records, reference):
    from hybridrsi.experiment import evaluate_replays
    if not records or records[0]["event"] != "loaded" or records[-1]["event"] != "completed":
        raise ValueError("expected a complete pair log")
    header = records[0]
    modes = ["local", "rows"]
    reps = header["repeats"]
    tokens = measured_length(select(records, "request"))
    if tokens != header.get("output_tokens",64):
        raise ValueError("pair output contract mismatch")
    if header["modes"] != modes or reps < 3 or header["ranks"] != 8:
        raise ValueError("expected TP8 with alternating local and row-sharded targets")
    lengths = [r["length"] for r in select(records, "prefix")]
    if tuple(lengths) not in (LENGTHS, (*LENGTHS, 524288)):
        raise ValueError("unexpected pair matrix")
    if header["capacity"] != max(524288, max(lengths)+2048):
        raise ValueError("wrong pair capacity")
    prompts = {r["length"]: r["full_input"] for r in select(reference, "prefix")}
    gold = {r["length"]: r["output_digest"] for r in select(reference, "request")}
    if 524288 in lengths:
        # The first slot-zero reference is the repeated input used by comparison_input.
        gold[524288] = next(row["output_digest"] for event in read(ROOT.parent / "ds41-timeline.jsonl.gz")
                            if event.get("phase") == "reference" and event["plan"] == "tp8"
                            for row in event["rows"] if row["length"] == 524288 and row["slot"] == 0)
    if tokens != 64:
        gold = dict.fromkeys(lengths, digest(repeat_reference(tokens)))
    pairs = [[dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend 950DT", topology="TP8",
                   accuracy=1, passed=True, rep=i, results=[]) for _ in modes] for i in range(reps)]
    gates = dict(required=[["repeat", n, 1] for n in lengths], min_gain=.01,
                 min_prefix_hit=.95, max_p95_growth=.05)
    pos = 1

    def take(event, n):
        nonlocal pos
        r = records[pos]
        pos += 1
        if (r["event"], r.get("length"), r["backend"]) != (event, n, "ascend950"):
            raise ValueError("unexpected event, length or backend")
        return r

    consistent = True
    rows = []
    for n in lengths:
        p = take("prefix", n)
        if p["expected"] != gold[n] or (n in prompts and p["full_input"] != prompts[n]):
            raise ValueError("unexpected prompt or output reference")
        samples = {k: [] for k in modes}
        for rep in range(reps+1):
            for order in (0, 1):
                arm = (order + max(rep-1, 0)) % 2
                r = take("request", n)
                if r["mode"] != modes[arm] or r["rep"] != rep or r["hits"] != n-128:
                    raise ValueError("bad execution order or prefix length")
                samples[r["mode"]].append(r)
                if not rep:
                    continue
                report = pairs[rep-1][arm]
                if report.setdefault("order", order) != order:
                    raise ValueError("execution order changed between lengths")
                report["results"].append(dict(case="repeat", length=n, batch_size=1, tokens=tokens, accuracy=1,
                    passed=True, output_digest=r["output_digest"], input_digest=p["full_input"], checked_tokens=tokens,
                    timing_scope="host_first_to_last_delivery", prefix_hit_rate=r["hit_rate"],
                    tpot_ms=r["tpot_ms"], p95_ms=r["itl_p95_ms"]))
        stats = {k: metrics(samples[k], reps, n, p["expected"]) for k in modes}
        trace = take("indices", n)
        counts = trace["max_different_ids"]
        if (set(counts) != {"2", "8", "14", "20", "24", "28", "32", "36"}
                or trace["ranks"] != 8 or trace["ids_per_layer_per_rank"] != trace["rounds"]*6*512
                or trace["rounds"] != len(samples["rows"][-1]["speculative_decoding"]["rounds"])):
            raise ValueError("incomplete index diagnostics")
        probes = [take("probe", n) for _ in range(2)]
        if [r["suffix"] for r in probes] != [119, 93]:
            raise ValueError("incomplete probe diagnostics")
        same = all(a["speculative_decoding"]["rounds"] == b["speculative_decoding"]["rounds"]
                   for a, b in zip(samples["local"], samples["rows"], strict=True))
        ok = (same and not any(counts.values()) and not trace["packet_differences"] and
              all(r["ok"] and r["rounds_equal"] and len(r["outputs"]) == 2 and len(set(r["outputs"])) == 1 for r in probes))
        consistent &= ok
        rows.append(dict(length=n, consistent=ok, same_rounds=same, indices=trace, probes=probes, **stats))
    if pos != len(records)-1:
        raise ValueError("unexpected extra events")
    timing = evaluate_replays(pairs, gates)
    return dict(consistent=consistent, screen_passed=consistent and timing["screen_passed"],
                results=rows, gates=gates, timing=timing)


def order_report(records):
    """Count matched rounds only. Never treat an empty common prefix as a pass."""
    names = ("first", "second", "reverse_first", "reverse_second")
    layers = {"2", "8", "14", "20", "24", "28", "32", "36"}
    order = ["local", "local", "rows", "rows", "rows", "rows", "local", "local"]
    if (not records or records[0].get("order") != order or records[0]["event"] != "loaded"
            or records[0]["ranks"] != 8 or records[-1]["event"] != "completed"):
        raise ValueError("need the complete eight-rank order check")
    rows = records[1:-1]
    tokens = measured_length(records[:1])
    lengths = (*LENGTHS, 524288) if tokens == 64 else LENGTHS
    expected = [(n, k) for n in lengths for k in (128, 119, 93)]
    if [(r["length"], r["suffix"]) for r in rows] != expected:
        raise ValueError("incomplete order matrix")
    counts = {k: dict(pairs=0, compared=0, rounds=0) for k in ("repeat", "probe")}
    excluded, changed = [], []
    for r in rows:
        repeat = r["suffix"] == 128
        digests = r["output_digests"]
        if (r["event"] != "order" or len(digests) != 8 or len(r["kept"]) != 8 or
                not r["ok"] or len(set(digests)) != 1 or (repeat and r["reference"] != digests[0])):
            raise ValueError("failed order output check")
        if tokens != 64 and (any(not bins or sum(bins[:-1]) >= tokens-1 or sum(bins) < tokens-1
                                  for bins in r["kept"])
                             or repeat and digests[0] != digest(repeat_reference(tokens))):
            raise ValueError("incorrect order output length or reference")
        group = counts["repeat" if repeat else "probe"]
        for name, (i, j) in zip(names, ((0, 2), (1, 3), (4, 6), (5, 7)), strict=True):
            d = r["comparisons"][name]
            common = d["common_rounds"]
            limit = min(len(r["kept"][i]), len(r["kept"][j]))
            if (d["output_changed"] or set(d["max_different_ids"]) != layers or
                    not 0 <= common <= limit or bool(d["target_input_changed"]) != (common < limit)):
                raise ValueError("inconsistent common prefix")
            if d["target_differences"] or any(d["max_different_ids"].values()):
                raise ValueError("different target or selected indices on aligned inputs")
            case = [r["length"], r["suffix"], name]
            if d["schedule_changed"] or d["target_input_changed"]:
                changed.append(case)
            if not common:
                excluded.append(case)
            group["pairs"] += 1
            group["compared"] += int(common > 0)
            group["rounds"] += common
    rounds = sum(g["rounds"] for g in counts.values())
    return dict(counts=counts, aligned_rounds=rounds, checked_indices=rounds*8*8*6*512,
                diverged=changed, no_common_rounds=excluded, output_checks=len(rows)*8)


def default_report(records, reference):
    if (not records or {k:v for k,v in records[0].items() if k != "output_tokens"} !=
            dict(event="loaded", profile="upstream", target_40l=False, mx4=False)
            or records[-1]["event"] != "completed"):
        raise ValueError("not a complete default audit")
    modes = ("native", "fresh", "snapshot", "snapshot_graph")
    rows = records[1:-1]
    if [(r["mode"], r["suffix"]) for r in rows] != [(m, k) for m in modes for k in (128, 119, 93)]:
        raise ValueError("bad default audit matrix")
    tokens = records[0].get("output_tokens",64)
    gold = select(reference, "request")[0]["output_digest"] if tokens == 64 else digest(repeat_reference(tokens))
    inputs = {k: p["input_digest"] for k, p in probes(reference).items()}
    inputs[128] = select(reference, "prefix")[0]["full_input"]
    native, checks = {}, []
    for r in rows:
        k, mode = r["suffix"], r["mode"]
        chain = r["prefix_digests"]
        if (r["event"] != "check" or r["length"] != 6144 or r["input_digest"] != inputs[k]
                or r["tokens"] != (tokens if k == 128 or tokens != 64 else 32) or len(chain) != r["tokens"]
                or r["hits"] != (0 if mode == "native" else 6016) or chain[-1] != r["output_digest"]
                or (k == 128 and r["repeat_ok"] and chain[-1] != gold)):
            raise ValueError("invalid default audit request")
        if mode == "native":
            native[k] = chain
        mismatch = next((i for i, (a, b) in enumerate(zip(native[k], chain, strict=True), 1) if a != b), None)
        if mismatch and r["same_as_native"]:
            raise ValueError("rank zero disagrees with all-rank output check")
        checks.append(dict(mode=mode, suffix=k, repeat_ok=r["repeat_ok"], same_as_native=r["same_as_native"],
                           rank_zero_first_difference=mismatch))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-default", action="store_true", help="also audit an unmodified no-flags launch")
    parser.add_argument("--include-initial", action="store_true", help="include the original row-split pipeline")
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--order", type=Path, help="verify matched-input index checks")
    audit.add_argument("--default-audit", type=Path, help="inspect untimed no-flags checks")
    audit.add_argument("--paired", type=Path, help="audit an alternating 40-layer comparison with HybridRSI")
    args = parser.parse_args()
    if args.order:
        result = order_report(read(args.order))
    elif args.default_audit:
        result = default_report(read(args.default_audit), read(ROOT/"ds41-five-stock.jsonl.gz"))
    elif args.paired:
        result = paired_report(read(args.paired), read(ROOT/"ds41-four-stock.jsonl.gz"))
    else:
        if args.include_default and not (ROOT/"ds41-five-default.jsonl.gz").exists():
            parser.error("no completed default benchmark, use --default-audit benchmarks/data/ds41-default-audit.jsonl.gz")
        result = compare(include_default=args.include_default, include_initial=args.include_initial)
    print(json.dumps(result, indent=2, allow_nan=False))
