"""Audit token parity with the vLLM engine, independent of TPOT41 and draft acceptance."""
import argparse
import gzip
import json
from pathlib import Path


def load(path):
    data = path.read_bytes()
    return list(map(json.loads, (gzip.decompress(data) if path.suffix == ".gz" else data).splitlines()))


def fingerprint(r):
    seq = r["prefix_digests"]
    if ((len(seq) != 32 and len(seq) < 1024) or seq[-1] != r["output_digest"]
            or any(len(t) != 64 or len(bytes.fromhex(t)) != 32 for t in [*seq, r["input_digest"]])):
        raise ValueError("invalid probe digest chain")
    return seq


def compare_probe(stock, direct):
    if stock["input_digest"] != direct["input_digest"] or stock["suffix"] != direct["suffix"]:
        raise ValueError("different probe prompts")
    if len(stock["prefix_digests"]) != len(direct["prefix_digests"]):
        raise ValueError("mixed probe lengths")
    first = next((i for i, (a, b) in enumerate(zip(fingerprint(stock), fingerprint(direct), strict=True))
                  if a != b), None)
    return dict(reference="vLLM-Ascend-Stock", candidate="vLLM-Ascend-Direct",
                exact=first is None, first_difference=first, tokens=len(stock["prefix_digests"]),
                stock_cached=stock.get("cached_tokens"), direct_cached=direct.get("cached_tokens"),
                stock_digest=stock["output_digest"], direct_digest=direct["output_digest"])


def probe_set(stock, direct, *, boundaries=False):
    def index(rows, backend):
        by_key = {}
        for row in rows:
            if not boundaries and row["event"] != "prompt_probe":
                continue
            if row.get("backend", backend) != backend or row["length"] != 6144:
                raise ValueError("unexpected backend or prefix")
            cached = row.get("cached_tokens")
            if boundaries and (type(cached) is not int or cached != row["requested_prefix"]):
                raise ValueError(f"{backend} did not hit the requested cache boundary")
            if not boundaries and cached is not None and (type(cached) is not int or cached != 7040):
                raise ValueError(f"{backend} main probe did not hit 7040 positions")
            key = (row["requested_prefix"], row["suffix"]) if boundaries else row["suffix"]
            if key in by_key:
                raise ValueError("duplicate probe")
            by_key[key] = row
        return by_key

    a, b = index(stock, "vllm"), index(direct, "direct")
    expected = {(n, suffix) for n in (7040, 6912, 6784, 6144, 0) for suffix in (119, 93)} if boundaries else {119, 93}
    if set(a) != expected or set(b) != expected:
        raise ValueError("incomplete parity matrix")
    return {k: compare_probe(a[k], b[k]) for k in a}


def trace_report(stock, direct):
    """Localize a disagreement without treating timing, hidden rows or drafts as answers."""
    def index(path):
        records = load(path)
        result = {(r["requested_prefix"], r["suffix"]): r for r in records}
        if len(records) != 4 or set(result) != {(n, k) for n in (7040, 0) for k in (119, 93)}:
            raise ValueError("expected both warm and cold diagnostic prompts")
        return result

    left, right = index(stock), index(direct)
    output = []
    for (cut, size), row in left.items():
        trial = right[cut, size]
        if row["input_digest"] != trial["input_digest"]:
            raise ValueError("different diagnostic prompts")
        a, b = row["prefill"], trial["prefill"]
        first = None
        location = None
        chunks = [[(r["start"], r["count"]) for r in seq] for seq in (a, b)]
        if not a or not b:
            first = "no_layer_capture"
        elif chunks[0] != chunks[1]:
            first = "chunk_layout"
        else:
            for ca, cb in zip(a, b, strict=True):
                if ca["initial"] != cb["initial"]:
                    first, location = "input", ca["start"]
                    break
                indices = {str(i) for i in range(40)}
                if any(set(x["layers"]) != indices for x in (ca, cb)):
                    first, location = "incomplete_layers", ca["start"]
                    break
                for i in range(40):
                    if ca["layers"][str(i)] != cb["layers"][str(i)]:
                        first, location = "L"+str(i), ca["start"]
                        break
                if first:
                    break
        v, w = row["verify"], trial["verify"]
        difference = next((i for i, (x, y) in enumerate(zip(v, w)) if x != y),
                          min(len(v), len(w)) if len(v) != len(w) else None)
        output.append(dict(prefix=cut, suffix=size, stock_chunks=chunks[0], direct_chunks=chunks[1],
                           first_prefill_difference=first, chunk_start=location,
                           verified_round_counts=[len(v), len(w)], first_verify_input_difference=difference,
                           exact_output=row["output_digest"] == trial["output_digest"]))
    return output


def sidecar(path, kind):
    suffix = ".jsonl.gz" if path.suffix == ".gz" else ".jsonl"
    if not path.name.endswith(suffix):
        raise ValueError("expected a JSONL or gzipped JSONL run")
    return path.with_name(path.name.removesuffix(suffix)+"."+kind+suffix)


def stock_rechecks(stock):
    """Compare original-engine APC resets to its own first pair, never to TPOT41."""
    base = load(stock)
    results = load(sidecar(stock, "rechecks"))
    if (not base or base[-1]["event"] != "completed"
            or any(x["backend"] != "vllm" for x in base)):
        raise ValueError("expected a completed original engine run")
    ref = [x for x in base if x["event"] == "prompt_probe"]
    if ([x["suffix"] for x in ref] != [119, 93] or len(results) < 4 or len(results) % 2
            or [x["rep"] for x in results] != [n//2 for n in range(len(results))]):
        raise ValueError("missing or reordered original probes")
    checks = []
    for i, trial in enumerate(results):
        control = ref[i%2]
        if trial["cached_tokens"] != control["cached_tokens"] or trial["cached_tokens"] != 7040:
            raise ValueError("changed cache hit count across resets")
        left, right = fingerprint(control), fingerprint(trial)
        if (trial["suffix"] != control["suffix"] or trial["input_digest"] != control["input_digest"]
                or trial["length"] != control["length"]):
            raise ValueError("changed prompt across resets")
        first = next((k for k, (a, b) in enumerate(zip(left, right, strict=True)) if a != b), None)
        checks.append(dict(rep=trial["rep"], suffix=trial["suffix"], exact=first is None,
                           first_difference=first, output_digest=trial["output_digest"]))
    return dict(repeatable=all(x["exact"] for x in checks), checks=checks)


def audit(stock, direct, *, boundaries=False):
    left, right = load(stock), load(direct)
    if not boundaries and any(not run or run[-1]["event"] != "completed" for run in (left, right)):
        raise ValueError("unfinished run")
    result = probe_set(left, right, boundaries=boundaries)
    return dict(passed=all(r["exact"] for r in result.values()),
                checks=[dict(prefix=k[0], suffix=k[1], **r) if boundaries else dict(suffix=k, **r)
                        for k, r in result.items()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stock", type=Path)
    cli.add_argument("direct", type=Path, nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--boundaries", action="store_true")
    mode.add_argument("--trace", action="store_true", help="compare additional trace sidecars for diagnosis")
    mode.add_argument("--stock-rechecks", action="store_true", help="check original engine APC resets in isolation")
    args = cli.parse_args()
    if args.stock_rechecks:
        if args.direct is not None:
            cli.error("--stock-rechecks needs only the original engine run")
        report = stock_rechecks(args.stock)
        print(json.dumps(report, indent=2))
        if not report["repeatable"]:
            raise SystemExit("original engine changed output after APC reset")
        raise SystemExit(0)
    if args.direct is None:
        cli.error("missing direct model run")
    if args.trace:
        print(json.dumps(trace_report(args.stock, args.direct), indent=2))
        raise SystemExit(0)
    report = audit(args.stock, args.direct, boundaries=args.boundaries)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("direct output differs from vLLM-Ascend-Stock")
