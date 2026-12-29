"""Build a compact CPU cost model from pinned TP8 measurements, without an NPU."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from hybridinfer.experiments.benchmark_lengths import repeat_reference
from hybridinfer.models.ds41 import digest
from .ds41_stock_1k_report import audit_packets, check_device

DATA = Path(__file__).resolve().parent / "data"
DEST = DATA.parents[1] / "hybridinfer/backends/cpu/calibration.json"
SIZES = (6144, 16384, 65536, 131072, 262144, 524288)
MIXED = (6144, 524288, 16384, 262144, 65536, 131072, 524288, 6144)
GOLD = digest(repeat_reference())
SOURCES = (
    "main29/screen.jsonl.gz",
    "ds41-scale-profile.csv",
    "ds41-scale-layers.csv",
    "ds41-scale.jsonl.gz",
    *("ds41-stock-1k-" + v + tail for v in ("four", "five") for tail in ("-device.json", ".jsonl.gz")),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def records(root, name):
    with gzip.open(root / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def repeat_rows(rows, variant, length, count):
    """Check warmup too, then exclude it from every fit and comparison."""
    group = [
        r
        for r in rows
        if r["event"] == "request" and r["length"] == length and r.get("variant", r["mode"]) == variant
    ]
    require([r["rep"] for r in group] == list(range(count + 1)), "unexpected request count")
    for r in group:
        require(
            r["ok"]
            and r["phase"] == ("measure" if r["rep"] else "warmup")
            and r["output_digest"] == GOLD
            and r["hits"] == length - 128
            and r["eos_count"] == 0
            and r["ttft_ms"] > 0,
            "changed repeat fixture",
        )
        audit_packets(r, 1024)
    return group[1:]


def single(root):
    rows = records(root, "main29/screen")
    head = rows[0]
    require(
        head["event"] == "loaded"
        and head["mode"] == "local"
        and head["ranks"] == 8
        and head["graphs"] == 2
        and head["capacity"] == 526848
        and head["output_tokens"] == 1024
        and rows[1]["keys"] == 65536
        and rows[1]["group"] == 132096
        and rows[-1]["event"] == "completed"
        and rows[-1]["ok"],
        "wrong screen",
    )
    plans = {}
    for variant in ("local", "shared", "group"):
        plan = plans[variant] = {}
        for n in SIZES:
            samples = repeat_rows(rows, variant, n, 8)

            def cost(r):
                p = r["packets"]
                return (p[1][0] - p[0][0], (p[-1][0] - p[1][0]) / (len(p) - 2), r["ttft_ms"])

            first, later, prefill = zip(*(cost(r) for r in samples))
            plan[str(n)] = dict(
                first=round(mean(first) * 1000, 6),
                later=round(mean(later) * 1000, 6),
                prefill=round(mean(prefill) * 1000, 6),
            )
    return dict(source="main29/screen", capacity=526848, plans=plans)


def kernels(root, version):
    stem = "ds41-stock-1k-" + version
    device = json.loads((root / (stem + "-device.json")).read_text("utf8"))
    rows = records(root, stem)
    head = rows[0]
    revision = {"four": "241bc55", "five": "66e099a"}[version]
    require(
        head["revision"].startswith(revision)
        and head["mode"] == version
        and head["ranks"] == 8
        and head["capacity"] == 524288
        and head["output_tokens"] == 1024
        and rows[-1]["event"] == "completed",
        "unexpected stock version",
    )
    traces = {}
    for row in rows:
        if row["event"] == "device_trace":
            audit_packets(row, 1024)
            require(
                row["length"] not in traces and row["output_digest"] == GOLD and row["ranks"] == 8,
                "incomplete stock capture",
            )
            traces[row["length"]] = row["decode_rounds"]
    check_device(device, dict(version=version, traces=traces))
    names = {
        "ag_fused_target_40l_mx4direct_kernel": "target",
        "ag_fused_je_draft_chain_mx4direct_kernel": "draft",
        "ag_fused_draft_chain_mx4direct_kernel": "draft",
        "ag_comm_journal_and_sharded_embed_bf16_k": "journal",
        "ag_fused_draft_tail_input_mte_k": "tail",
        "ag_fused_verifier_seed_mte_k": "verify",
    }
    points = {}
    for d in device:
        n = d["length"]
        # Normalize only exposed busy time, not the sum of overlapping intervals.
        weight = d["busy_us"] / sum(d["op_us"].values())
        ops = {names[key]: round(val * weight, 7) for key, val in d["op_us"].items() if key in names}
        require(len(ops) == (4 if version == "four" else 5), "unknown kernel")
        ops["gap"] = d["uncovered_us"]
        setup = weight * sum(d["op_us"][k] for k in ("Fill", "ZerosLike")) * d["rounds"]
        samples = repeat_rows(rows, version, n, 5)
        points[str(n)] = dict(
            ops=ops, setup=round(setup, 6), prefill=round(mean(r["ttft_ms"] for r in samples) * 1000, 6)
        )
    return dict(source=revision, capacity=524288, points=points)


def layer_costs(row, layers):
    """Partition (never add) two exposed communication segments within their parent."""

    def part(name, total, prefix):
        other = total
        if prefix:
            for field in ("wait_local", "poll"):
                t = float(layer[f"{prefix}_{field}_us"])
                ops[name + "." + field] = t
                other -= t
        ops[name + ".body"] = other

    ops = {"draft": float(row["draft"]), "verify": float(row["verify"])}
    require([int(layer["layer"]) for layer in layers] == list(range(40)), "incomplete layers")
    for i, layer in enumerate(layers):
        kind = layer["kind"]
        expect = "engram" if i == 1 else "indexed" if i in (2, 8, 14, 20, 24, 28, 32, 36) else "normal"
        require(kind == expect, "unexpected attention type")
        part(f"L{i}.{kind}", float(layer["attn_us"]), "normal" if kind == "normal" else None)
        part(f"L{i}.moe", float(layer["moe_us"]), "moe")
    total = float(row["total"])
    require(
        math.isclose(sum(ops.values()), total, abs_tol=0.01)
        and all(math.isfinite(t) and t >= 0 for t in ops.values()),
        "invalid layer profile",
    )
    # Project marked stage ratios onto an independently timed unmarked replay.
    return {k: round(t * float(row["unmarked_us"]) / total, 6) for k, t in ops.items()}


def replay_pair(rows, case, size):
    """Require identical useful work on all ranks and exclude paired warmups."""
    times = {}
    runs = [r for r in rows if r["event"] == "scale_replay" and r["case"] == case and r["batch"] == size]
    require(
        len(runs) == 16 and len({r["digest"] for r in runs}) == 1 and len({r["tokens"] for r in runs}) == 1,
        "unmatched scale replays",
    )
    for arm in ("stock", "tuned"):
        group = [r for r in runs if r["arm"] == arm]
        require(
            [r["rep"] for r in group] == list(range(8))
            and all(
                not r["bad_ranks"]
                and len(r["intervals"]) == 24
                and r["ms"] > 0
                and math.isclose(sum(r["intervals"]), r["ms"])
                for r in group
            ),
            "bad 24-round replay",
        )
        times[arm] = [r["ms"] / 24 for r in group[1:]]
    return times


def batch(root):
    def read(name):
        with (root / ("ds41-scale-" + name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    profile, layers = read("profile"), read("layers")
    rows = records(root, "ds41-scale")
    require(
        len(profile) == 9 and len(layers) == 360 and rows[-1]["event"] == "scale_complete",
        "incomplete scaling evidence",
    )
    require(
        rows[0]["kernel"] == "flow_wire"
        and rows[0]["batch_long_index"] == "v19"
        and rows[0]["batch_index_min_tokens"] == 65536
        and rows[0]["steps"] == 24
        and rows[0]["reps"] == 7,
        "different batch policy",
    )
    result = dict(source="scale/stock", capacity=1048576, mixed=list(MIXED), points={}, tuned_ratios={})
    for size in (2, 4, 8):
        points = result["points"][str(size)] = {}
        ratios = result["tuned_ratios"][str(size)] = {}
        for label, case in (("6K", "6144"), ("512K", "524288"), ("mixed", "mixed")):

            def select(records):
                return [x for x in records if x["case"] == label and int(x["batch"]) == size]

            (row,) = select(profile)
            ops = layer_costs(row, select(layers))
            if "keys" not in result:
                result["keys"] = list(ops)
            require(list(ops) == result["keys"], "different layer order")
            points[case] = list(ops.values())
            # No per-layer counters for this policy. Estimate the combined effect
            # directly from matched runs, never add isolated kernel speedups.
            times = replay_pair(rows, case, size)
            ratios[case] = round(mean(times["tuned"]) / mean(times["stock"]), 10)
    # Use only prefill timestamps from short historical runs. No 64-token
    # generation timings are treated as 1K, or used to train decode costs.
    prefill = {}
    for n in SIZES:
        runs = [
            r
            for r in rows
            if r["event"] == "scale_request"
            and r["case"] == str(n)
            and r["arm"] == "stock"
            and r["phase"] == "measure"
            and r["limit"] == 64
        ]
        require(
            sorted((r["batch"], r["rep"]) for r in runs if r["batch"] > 1)
            == [(s, i) for s in (2, 4, 8) for i in (1, 2, 3)],
            "incomplete prefill set",
        )
        for r in runs:
            require(
                r["hits"] == [n - 128] * r["batch"] and not r["bad_ranks"] and r["first"][0] > r["begin"],
                "unexpected prefill",
            )
        prefill[str(n)] = round(
            mean((r["first"][0] - r["begin"]) / r["batch"] for r in runs if r["batch"] > 1) * 1000, 6
        )
    result["prefill"] = prefill
    return result


def source_digest(path):
    raw = path.read_bytes()
    if path.suffix != ".gz":
        raw = raw.replace(b"\r\n", b"\n")  # git may check text out as CRLF
    return sha256(raw).hexdigest()


def build(root=DATA):
    return dict(
        schema=1,
        unit="us",
        device="Ascend 950DT TP8",
        suffix=128,
        sha256={s: source_digest(root / s) for s in SOURCES},
        single=single(root),
        four=kernels(root, "four"),
        five=kernels(root, "five"),
        batch=batch(root),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--write", type=Path, help="write a regenerated calibration file")
    args = parser.parse_args()
    data = build(args.data)
    if args.write:
        args.write.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
            newline="\n",
        )
    else:
        require(data == json.loads(DEST.read_text(encoding="utf8")), "outdated calibration")
        print("calibration reproduced from", len(data["sha256"]), "inputs")


if __name__ == "__main__":
    main()
