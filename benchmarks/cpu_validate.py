"""Compare CPU timing predictions with separate TP8 runs, lengths and 32K generations."""

import argparse
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from hybridinfer.backends.cpu.simulate import simulate
from hybridinfer.backends.cpu.cost import calibration
from .cpu_calibrate import DATA, SIZES, MIXED, records, repeat_rows, replay_pair, require, source_digest


def distribution(samples):
    ordered = sorted(samples)
    return dict(
        n=len(ordered),
        mean=mean(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        **{f"p{p}": ordered[ceil(len(ordered) * p / 100) - 1] for p in (50, 90, 99)},
    )


def comparison(truth, prediction):
    actual = mean(truth)
    return dict(observed=distribution(truth), estimate=prediction, error_pct=100 * (prediction / actual - 1))


def single_runs(root, mode):
    stock = mode in ("four", "five")
    name = "ds41-stock-1k-" + mode if stock else "main29/" + mode
    data = records(root, name)
    count = 5 if stock else 6 if mode == "capacity" else 4
    require(
        data[-1]["event"] == "completed"
        and data[-1].get("ok", True)
        and data[0]["mode"] == mode
        and data[0]["output_tokens"] == 1024
        and data[0]["ranks"] == 8
        and data[0]["repeats"] == count
        and data[0]["capacity"] == (524288 if stock else 526848),
        "invalid held-out run",
    )
    # Stock endpoints were used for kernel calibration. Do not score them.
    for n in SIZES[1:4] if stock else SIZES:
        group = repeat_rows(data, mode, n, count)
        traces = [r["speculative_decoding"]["rounds"] for r in group]
        require(all(t == traces[0] for t in traces), "input requires per-rep conditioning")
        accepted = [[r[1] for r in traces[0]]]
        pred = simulate(
            n,
            profile=mode if stock else "single",
            accepted_steps=accepted,
            plan="local" if mode == "capacity" else "default",
        )
        require(pred["rounds"] == len(accepted[0]), "different verification count")
        yield dict(
            case=n,
            batch=1,
            source=mode,
            output_tokens=1024,
            rounds=pred["rounds"],
            acceptance=pred["acceptance"],
            decode_tps=comparison([1000 / r["tpot_ms"] for r in group], pred["decode_tps"]),
            e2e_tps=comparison([1024000 / r["elapsed_ms"] for r in group], pred["e2e_tps"]),
            **{
                key: comparison([r[key] for r in group], pred[key])
                for key in ("tpot_ms", "itl_ms", "ttft_ms")
            },
        )


def long_requests(data, arm):
    """Hold out every 32K generation. Use the observed schedule, not the timing, as input."""
    for case, size in (("mixed", 2), ("mixed", 4), ("mixed", 8), ("524288", 8)):
        lengths = MIXED[:size] if case == "mixed" else (524288,) * size
        (stock,) = [
            r
            for r in data
            if r["event"] == "scale_request"
            and r["case"] == case
            and r["batch"] == size
            and r["limit"] == 32768
            and r["arm"] == "stock"
        ]
        (paired,) = [
            r
            for r in data
            if r["event"] == "scale_request"
            and r["case"] == case
            and r["batch"] == size
            and r["limit"] == 32768
            and r["arm"] == "tuned"
        ]
        require(
            stock["kept"] == paired["kept"]
            and stock["output"] == paired["output"]
            and all(
                not r["bad_ranks"]
                and not any(r["eos"])
                and r["phase"] == "measure"
                and r["hits"] == [n - 128 for n in lengths]
                and len(r["kept"]) == size
                and len(r["stamps"]) == r["rounds"]
                for r in (stock, paired)
            ),
            "invalid long request or unmatched outputs",
        )
        request = stock if arm == "stock" else paired
        prediction = simulate(
            lengths,
            profile="batch",
            plan=arm,
            output_tokens=32768,
            accepted_steps=[[keep - 1 for keep in slot] for slot in request["kept"]],
        )
        require(prediction["rounds"] == request["rounds"], "different number of batch rounds")
        times, steps = [], []
        for j, slot in enumerate(request["kept"]):
            remaining = 32767
            for i, keep in enumerate(slot, 1):
                remaining -= keep
                if remaining <= 0:
                    break
            span = request["stamps"][i - 1] - request["first"][j]
            require(
                i == prediction["requests"][j]["rounds"]
                and remaining <= 0
                and isclose(span / 32767, request["tpot"][j]),
                "wrong slot finish",
            )
            times.append(span)
            steps.append(i)
        end = request["stamps"][-1]
        decode_tps = size * 32767 * 1000 / (end - min(request["first"]))
        require(
            isclose(size * 32768 * 1000 / (end - request["begin"]), request["throughput"], rel_tol=1e-5),
            "throughput does not cover the whole batch",
        )
        row = dict(
            case=case,
            batch=size,
            source="scale/" + arm,
            output_tokens=32768,
            decode_tps=comparison([decode_tps], prediction["decode_tps"]),
            e2e_tps=comparison([request["throughput"]], prediction["e2e_tps"]),
            rounds=request["rounds"],
            acceptance=prediction["acceptance"],
            tpot_ms=comparison(request["tpot"], prediction["tpot_ms"]),
            itl_ms=comparison([sum(times) / sum(steps)], prediction["itl_ms"]),
            ttft_ms=comparison(
                [first - request["begin"] for first in request["first"]], prediction["ttft_ms"]
            ),
        )
        yield row


def replay_checks(data, arm):
    # Pure, fixed-work 24-round hardware replays. Never treat as generated requests.
    for size in (2, 4, 8):
        for n in SIZES[1:-1]:
            runs = replay_pair(data, str(n), size)
            estimate = simulate([n] * size, profile="batch", plan=arm)
            yield dict(
                case=n, batch=size, source="scale/" + arm, round_ms=comparison(runs[arm], estimate["itl_ms"])
            )


def summarize(rows):
    result = {}
    for name in ("tpot_ms", "itl_ms", "ttft_ms", "decode_tps", "e2e_tps", "round_ms"):
        if name in rows[0]:
            errors = [abs(row[name]["error_pct"]) for row in rows]
            result[name] = dict(mape_pct=mean(errors), max_abs_pct=max(errors))
    return result


def compare_plans(baseline, candidate, metric="tpot_ms"):
    for base, changed in zip(baseline, candidate, strict=True):
        for key in ("case", "batch", "output_tokens", "acceptance", "rounds"):
            require(base.get(key) == changed.get(key), "unmatched paired inputs")
        b, d = base[metric], changed[metric]
        predicted = 100 * (1 - d["estimate"] / b["estimate"])
        observed = 100 * (1 - d["observed"]["mean"] / b["observed"]["mean"])
        yield dict(
            length=base["case"],
            batch=base["batch"],
            predicted_gain_pct=predicted,
            observed_gain_pct=observed,
            error_pp=predicted - observed,
        )


def report(root=DATA):
    for name, sha in calibration()["sha256"].items():
        require(source_digest(root / name) == sha, "calibration does not match archived data")
    data = records(root, "ds41-scale")
    groups = dict(
        single=[*single_runs(root, "capacity"), *single_runs(root, "optimized")],
        kernels=[*single_runs(root, "four"), *single_runs(root, "five")],
        long_batch=list(long_requests(data, "stock")),
        long_tuned=list(long_requests(data, "tuned")),
        replay=list(replay_checks(data, "stock")),
        replay_tuned=list(replay_checks(data, "tuned")),
    )
    return dict(
        kind="historical_validation",
        inputs="observed acceptance, no predicted answers",
        validation_sha256={
            mode: source_digest(root / "main29" / (mode + ".jsonl.gz")) for mode in ("capacity", "optimized")
        },
        summary={k: summarize(v) for k, v in groups.items()},
        gather=list(compare_plans(groups["single"][:6], groups["single"][6:])),
        batch_gain=list(compare_plans(groups["long_batch"], groups["long_tuned"])),
        replay_gain=list(compare_plans(groups["replay"], groups["replay_tuned"], "round_ms")),
        cases=groups,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = report()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
        )
    print(json.dumps(result["summary"], indent=2))
