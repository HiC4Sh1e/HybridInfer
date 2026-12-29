"""Offline validation for the matched B1 TPOT41-Stock experiment. No timing of other engines."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, repeat_reference
from hybridinfer.models.ds41 import BASE, digest

if __package__:
    from .ds41_four_way import count_spec, metrics, read
    from .ds41_stock_1k import SIZES, VERSIONS, flags
else:
    from ds41_four_way import count_spec, metrics, read
    from ds41_stock_1k import SIZES, VERSIONS, flags


ROOT = Path(__file__).resolve().parent / "data"
TRACES = (6144, 262144)
PROBES = (119, 93)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_packets(r, tokens):
    packets, spec = r["packets"], r["speculative_decoding"]
    rounds = spec["rounds"]
    check(r["tokens"] == tokens and packets and packets[0][1] == 1 and
          0 <= r["eos_count"] <= tokens and r["hits"] == r["length"]-128 and
          len(rounds) == r["decode_rounds"] == len(packets)-1 > 0 and
          len(packets) == r["delivery_count"] and r["itl_samples"] == tokens-1, "incomplete delivery")
    count_spec(spec)
    cursor = BASE + r["hits"] + r.get("suffix", 128)
    left = tokens-1
    last = packets[0][0]
    for (at, accepted, delivered), (now, k) in zip(rounds, packets[1:], strict=True):
        check(at == cursor and 0 < k == delivered == min(accepted+1, left) and last <= now,
              "invalid verification step")
        left -= k
        last = now
        cursor += accepted+1
    span = last - packets[0][0]
    check(left == 0 and 0 < last <= r["elapsed_ms"] and isclose(r["ttft_ms"], packets[0][0]) and
          isclose(span/(tokens-1), r["tpot_ms"]) and isclose(span/len(rounds), r["itl_ms"]),
          "inconsistent post-first-token timing")


def audit(rows, version, archived):
    check(rows and all(x["mode"] == version for x in rows), "expected one stock version")
    it = iter(rows)

    def take(event, **fields):
        r = next(it, {})
        check(r.get("event") == event and all(r.get(k) == v for k, v in fields.items()),
              f"missing or invalid {event} {fields}")
        return r

    header = take("loaded", revision=VERSIONS[version], graphs=2 if version == "four" else 1,
                  flags=flags(version), capacity=524288, ranks=8, lengths=list(SIZES))
    tokens = header["output_tokens"]
    repeats = header["repeats"]
    check(tokens == MIN_OUTPUT and repeats == 5, "expected 1024 tokens and five measurements")
    expected = digest(repeat_reference(tokens))
    inputs = {r["length"]: r["full_input"] for r in archived if r["event"] == "prefix"}
    probe_inputs = {r["suffix"]: r["input_digest"] for r in archived if r["event"] == "prompt_probe"}
    samples, prefixes, probes, traces = {}, {}, {}, {}
    for n in SIZES:
        prefix = take("prefix", length=n, prompt=inputs[n], expected=expected)
        prefixes[n] = prefix["prefix"]
        requests = []
        for rep in range(repeats+1):
            r = take("request", length=n, rep=rep, ok=True, output_digest=expected,
                     phase="measure" if rep else "warmup")
            audit_packets(r, tokens)
            check(r.get("first_difference") is None and isclose(r["hit_rate"], (n-128)/n),
                  "incorrect output or prefix")
            requests.append(dict(r, backend="tp8", output_tokens=tokens))
        stats = metrics(requests, repeats, n, expected)
        check(stats["eligible"], "insufficient hit rate")
        samples[n] = dict(stats, warmup_ms=requests[0]["tpot_ms"], install_s=prefix["install_s"],
                          trials_ms=[x["tpot_ms"] for x in requests[1:]])
        if n == SIZES[0]:
            for size in PROBES:
                probe = take("probe", length=n, suffix=size, prompt=probe_inputs[size])
                audit_packets(probe, tokens)
                hashes = probe["prefix_digests"]
                check(len(hashes) == tokens and hashes[-1] == probe["output_digest"] and
                      all(len(bytes.fromhex(h)) == 32 for h in hashes), "invalid probe digest chain")
                probes[size] = probe
        if n in TRACES:
            r = take("device_trace", length=n, ranks=8, output_digest=expected)
            audit_packets(r, tokens)
            traces[n] = r["decode_rounds"]
    native = take("native", length=6144, ok=True, prompt=inputs[6144], hits=0,
                  tokens=tokens, output_digest=expected)
    check(native["rounds"] == native["delivery_count"]-1 > 0 and
          isclose(native["itl_ms"]*native["rounds"], native["tpot_ms"]*(tokens-1)),
          "incorrect native stream duration")
    take("completed")
    check(next(it, None) is None, "unexpected extra results")
    return dict(version=version, revision=header["revision"], startup_s=header["startup_s"],
                tokens=tokens, samples=samples, prefixes=prefixes, probes=probes, traces=traces, native=native)


def check_device(device, data):
    check([d["length"] for d in device] == list(TRACES), "missing captures")
    for d in device:
        check(d["rounds"] == data["traces"][d["length"]] and d["mode"] == data["version"] and
              d["max_span_us"] >= d["span_us"] > 0 and d["tasks_per_round"] > 0 and
              isclose(d["span_us"], d["busy_us"]+d["uncovered_us"], abs_tol=0.002),
              "device profile does not match measured model")
        kernels = {key for key in d["op_us"] if key.startswith("ag_")}
        four = data["version"] == "four"
        check(len(kernels) == (4 if four else 5) and len(d["op_counts_by_rank"]) == 8 and
              any("je_draft_chain" in key for key in kernels) == four,
              "unexpected stock kernel set")
        for counts in d["op_counts_by_rank"]:
            check(set(counts) == set(d["op_us"]) and
                  all(counts[k] == d["rounds"] for k in kernels) and
                  all(k in {"ZerosLike", "Fill"} and v == 1 for k,v in counts.items() if k not in kernels) and
                  isclose(sum(counts.values())/d["rounds"], d["tasks_per_round"], abs_tol=.00051),
                  "incomplete per-rank kernel coverage")


def report(root=ROOT):
    archived = read(ROOT / "ds41-five-stock.jsonl.gz")
    results = {}
    for version in VERSIONS:
        path = root / ("ds41-stock-1k-" + version)
        data = audit(read(path.with_suffix(".jsonl.gz")), version, archived)
        device = json.loads(path.with_name(path.name+"-device.json").read_text(encoding="utf8"))
        check_device(device, data)
        data["device"] = device
        results[version] = data
    a, b = results["four"], results["five"]
    check(a["prefixes"] == b["prefixes"] and a["tokens"] == b["tokens"], "different snapshots or budgets")
    diff = {}
    for n in SIZES:
        x, y = a["samples"][n], b["samples"][n]
        diff[n] = 1-x["tpot_ms"]/y["tpot_ms"]
    probes = {}
    for size in PROBES:
        x, y = a["probes"][size], b["probes"][size]
        first = next((j for j, (p, q) in enumerate(zip(x["prefix_digests"], y["prefix_digests"], strict=True), 1)
                      if p != q), None)
        probes[size] = dict(first_difference=first, exact=first is None)
    for data in (a, b):
        data["probes"] = {size: {k: row[k] for k in ("output_digest", "tokens", "decode_rounds", "eos_count")}
                          for size, row in data["probes"].items()}
    return dict(runs=results, tpot_reduction=diff, mean_reduction=mean(diff.values()), probe_comparison=probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(report(parser.parse_args().root), indent=2, allow_nan=False))
