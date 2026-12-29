"""Deterministic TPOT41 timing simulation. No model answers, sleeps, or device calls."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from statistics import mean

from ...experiments.benchmark_lengths import MIN_OUTPUT, output_length
from ...models.ds41 import BASE, ROUNDS
from .cost import Costs, nonnegative


def _vector(value, size, what, upper):
    values = [value] * size if type(value) is int else value
    if (
        not isinstance(values, (list, tuple))
        or len(values) != size
        or any(type(v) is not int or not 0 <= v <= upper for v in values)
    ):
        raise ValueError(f"expected {size} {what} values within 0..{upper}")
    return list(values)


def _trajectory(accepted, steps, size):
    if steps is None:
        return _vector(ROUNDS - 1 if accepted is None else accepted, size, "acceptance", ROUNDS - 1)
    if accepted is not None or not isinstance(steps, (list, tuple)) or len(steps) != size:
        raise ValueError("provide one acceptance trajectory per slot or constant acceptance")
    if any(not isinstance(row, (list, tuple)) or not row for row in steps):
        raise ValueError("empty acceptance trajectory")
    if len({len(row) for row in steps}) != 1:
        raise ValueError("a fixed batch needs the same number of packets on every lane")
    for row in steps:
        _vector(row, len(row), "accepted draft", ROUNDS - 1)
    return None


def simulate(
    lengths,
    *,
    profile="single",
    plan="default",
    output_tokens=MIN_OUTPUT,
    prefix_hits=None,
    accepted=None,
    accepted_steps=None,
    lookahead=2,
    dispatch_us=0.0,
    copy_us=0.0,
    host_us=0.0,
    factors=None,
    trace=False,
):
    """Estimate a single synchronous TP8 batch. Times start at first delivery.

    accepted_steps[slot][round] contains RAW accepted drafts, even on the
    truncated last delivery. Inactive slots still occupy their original graph.
    Host and copy costs are additional, user-supplied what-if delays in us.
    """
    if type(lengths) is int:
        lengths = [lengths]
    if not isinstance(lengths, (list, tuple)) or not lengths or any(type(n) is not int for n in lengths):
        raise ValueError("expected input lengths in tokens")
    size = len(lengths)
    if (
        type(lookahead) is not int
        or lookahead not in (1, 2)
        or type(trace) is not bool
        or not all(nonnegative(v) for v in (dispatch_us, copy_us, host_us))
    ):
        raise ValueError("need one or two packet slots and finite non-negative host delays")
    limit = output_length(output_tokens)
    costs = Costs(profile, lengths, limit, plan, {} if factors is None else factors)
    hits = (
        [n - 128 for n in lengths]
        if prefix_hits is None
        else _vector(prefix_hits, size, "prefix hits", max(lengths))
    )
    if any(h > n for n, h in zip(lengths, hits)):
        raise ValueError("prefix exceeds prompt")
    fixed = _trajectory(accepted, accepted_steps, size)
    notes = costs.notes
    if fixed is not None:
        notes.append("assumed_acceptance")
    if any((dispatch_us, copy_us, host_us)) or lookahead != 2:
        notes.append("hypothetical_pipeline")
    if limit != output_tokens:
        notes.append("promoted_to_1024")
    # A single prefill owner. The graph delivers anchors together after all
    # prompts are ready. Only the archived 128-token suffix has calibrated TTFT.
    prefill = []
    ttft = None
    if all(n - h == 128 for n, h in zip(lengths, hits)):
        total = 0.0
        for j in reversed(range(size)):
            prefill.append(dict(slot=j, start_ms=total / 1000, end_ms=(total + costs.prefill[j]) / 1000))
            total += costs.prefill[j]
        ttft = total / 1000
    else:
        notes.append("uncalibrated_prefill")
    # Dispatch, device compute and D2H are separate serialized resources.
    # Only acknowledged progress can justify another speculative enqueue.
    cursors = [BASE + n for n in lengths]
    left = [limit - 1] * size
    finish = [None] * size
    useful_rounds = [0] * size
    draft_counts = [0] * size
    totals, plans = defaultdict(float), Counter()
    host = device = copy = 0.0
    issued = 0
    pending, timeline = deque(), []
    while max(left):
        while len(pending) < lookahead and max(left) > ROUNDS * len(pending):
            if fixed is None:
                if issued >= len(accepted_steps[0]):
                    raise ValueError("acceptance trace ended before delivery")
                accepted_now = [row[issued] for row in accepted_steps]
            else:
                accepted_now = fixed
            name, ops = costs.step(cursors[0], issued)
            plans[name] += 1
            for key, duration in ops.items():
                totals[key] += duration
            dispatch = host
            host += dispatch_us
            start = max(device, host)
            device = start + sum(ops.values())
            transfer = max(copy, device)
            copy = transfer + copy_us
            pending.append((issued, cursors, accepted_now, name, dispatch, start, device, transfer, copy))
            cursors = [p + a + 1 for p, a in zip(cursors, accepted_now)]
            issued += 1
        step, before, raw, name, dispatch, start, end, transfer, ready = pending.popleft()
        consume = max(host, ready)
        host = consume + host_us
        delivered = [min(a + 1, remaining) for a, remaining in zip(raw, left)]
        for j, count in enumerate(delivered):
            if count:
                useful_rounds[j] += 1
                draft_counts[j] += raw[j]
                left[j] -= count
                if left[j] == 0:
                    finish[j] = host
        if trace:
            timeline.append(
                dict(
                    round=step + 1,
                    slot=step % lookahead,
                    plan=name,
                    cursor=before,
                    accepted=list(raw),
                    delivered=delivered,
                    dispatch_start_us=dispatch,
                    dispatch_end_us=dispatch + dispatch_us,
                    compute_start_us=start,
                    compute_end_us=end,
                    copy_start_us=transfer,
                    copy_end_us=ready,
                    consume_start_us=consume,
                    delivery_us=host,
                )
            )
    if pending or (fixed is None and issued != len(accepted_steps[0])):
        raise ValueError("unused verification packets")
    rows = []
    for j, (n, stop, rounds, count) in enumerate(zip(lengths, finish, useful_rounds, draft_counts)):
        rows.append(
            dict(
                slot=j,
                input_tokens=n,
                prefix_hits=hits[j],
                hit_rate=hits[j] / n,
                rounds=rounds,
                output_tokens=limit,
                acceptance=count / ((ROUNDS - 1) * rounds),
                tokens_per_round=(limit - 1) / rounds,
                post_first_ms=stop / 1000,
                tpot_ms=stop / 1000 / (limit - 1),
                itl_ms=stop / 1000 / rounds,
            )
        )
    result = dict(
        kind="simulation",
        profile=profile,
        calibration=costs.source,
        plan=plan,
        acceptance_source="constant" if fixed is not None else "trajectory",
        assumed_accepted=fixed,
        requested_output_tokens=int(output_tokens),
        shape=costs.shape,
        batch_size=size,
        output_tokens=limit,
        rounds=issued,
        plan_rounds=dict(plans),
        acceptance=sum(draft_counts) / ((ROUNDS - 1) * sum(useful_rounds)),
        inputs=list(lengths),
        requests=rows,
        notes=notes,
        ttft_ms=ttft,
        prefill=prefill,
        tpot_ms=mean(r["tpot_ms"] for r in rows),
        itl_ms=sum(finish) / 1000 / sum(useful_rounds),
        decode_ms=host / 1000,
        decode_tps=size * (limit - 1) * 1e6 / host,
        e2e_tps=size * limit * 1000 / (ttft + host / 1000) if ttft is not None else None,
        operator_us=dict(totals),
        exposed_us=max(0.0, host - sum(totals.values())),
        subsets_us={k: v * issued for k, v in costs.subsets.items()},
        layers=[{k: v * issued for k, v in layer.items()} for layer in costs.layers],
        pipeline=dict(lookahead=lookahead, dispatch_us=dispatch_us, copy_us=copy_us, host_us=host_us),
        factors=dict(factors or {}),
    )
    if trace:
        result["trace"] = timeline
    return result


def simulate_result(result, **options):
    """Transfer only observed CPU workload shapes. Never use CPU time or logits to fit TP8."""
    stats = result["stats"]
    if result["backend"] != "cpu" or stats["source"] != "cpu_wall":
        raise ValueError("expected a CPU backend result")
    ids = result["token_ids"]
    rows = [ids] if ids and type(ids[0]) is int else ids
    lengths, limit = stats["input_lengths"], stats["output_tokens"]
    if (
        len(rows) != len(lengths)
        or limit < MIN_OUTPUT
        or any(len(row) != limit for row in rows)
        or not isinstance(result["cache_hits"], list)
        or len(result["cache_hits"]) != len(rows)
    ):
        raise ValueError("need complete, fixed-length output for every slot")
    options.setdefault("profile", "single" if len(lengths) == 1 else "batch")
    return simulate(lengths, output_tokens=limit, prefix_hits=result["cache_hits"], **options)


def _tokens(value):
    return int(value[:-1]) * 1024 if value.lower().endswith("k") else int(value)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=("single", "four", "five", "batch"), default="single")
    cli.add_argument(
        "--plan", choices=("default", "local", "shared", "group", "stock", "tuned"), default="default"
    )
    cli.add_argument("--lengths", type=_tokens, nargs="+", default=[6144], help="one prompt length per slot")
    cli.add_argument("--output-tokens", type=_tokens, default=MIN_OUTPUT)
    cli.add_argument("--prefix-hits", type=int, nargs="+")
    acceptance = cli.add_mutually_exclusive_group()
    acceptance.add_argument("--accepted", type=int, nargs="+", help="0..5 drafts per round (one or per slot)")
    acceptance.add_argument(
        "--accepted-steps", type=Path, help="JSON matrix of raw accepted drafts [slot][round]"
    )
    cli.add_argument("--scale", action="append", default=[], metavar="OP=FACTOR")
    cli.add_argument("--lookahead", type=int, default=2)
    cli.add_argument("--dispatch-us", type=float, default=0.0)
    cli.add_argument("--copy-us", type=float, default=0.0)
    cli.add_argument("--host-us", type=float, default=0.0)
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--output", type=Path)
    opts = vars(cli.parse_args())
    output, scales = opts.pop("output"), opts.pop("scale")
    if opts["accepted"] and len(opts["accepted"]) == 1:
        opts["accepted"] = opts["accepted"][0]
    try:
        path = opts.get("accepted_steps")
        if path is not None:
            opts["accepted_steps"] = json.loads(path.read_text(encoding="utf8"))
        factors = {}
        for entry in scales:
            key, value = entry.split("=", 1)
            if key in factors:
                raise ValueError("duplicate cost multiplier")
            factors[key] = float(value)
        body = json.dumps(simulate(**opts, factors=factors), allow_nan=False, indent=2)
    except (OSError, ValueError) as err:
        cli.error(str(err))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(body + "\n", encoding="utf8")
    else:
        print(body)


if __name__ == "__main__":
    main()
