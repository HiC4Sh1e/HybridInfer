"""Reduce Level1 op_summary CSVs by rank, without adding concurrent device times."""
import argparse
import csv
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean


def label(name):
    # Drop C++ type arguments, not the model/kernel identity.
    match = re.match(r"^_Z(?:N7ag_comm)?(\d+)(\w+)", name)
    if match:
        return match[2][:int(match[1])][:88]
    return name[:88]


def reduce_rank(rows, rounds):
    events = []
    for r in rows:
        op = r["OP Type"]
        # msprof emits the fused HCCL interval in addition to its stream
        # kernels. Keep the physical entries, including AI_CPU operators.
        if (r["Task Type"] == "COMMUNICATION" and r["Stream ID"] == "N/A"
                and not op.lower().startswith("hcom_allreduce")):
            continue
        t = int(Decimal(r["Task Start Time(us)"].strip())*1000)
        d = int(Decimal(r["Task Duration(us)"].strip())*1000)
        if d < 0:
            raise ValueError("negative duration")
        events.append((t, t+d, label(op)))
    events.sort()
    # ds41_compare starts capture after prefill with a ones+all_reduce
    # barrier. A slow rank arriving at that barrier is not decode time.
    start = next((i for i, (_, _, op) in enumerate(events[:10])
                  if op.lower().startswith("hcom_allreduce")), None)
    if start is None or rounds < 1 or start+1 >= len(events):
        raise ValueError("missing capture barrier, rounds or decode tasks")
    sync_end = max(b for _, b, op in events[:start+1] if op.lower().startswith("hcom_allreduce"))
    events = [event for event in events[start+1:] if event[0] >= sync_end]
    if not events:
        raise ValueError("empty post-barrier capture")
    first = last = events[0][0]
    active, totals, gaps = 0, defaultdict(int), defaultdict(int)
    for t, end, op in events:
        if t > last:
            gaps[op] += t-last
        active += max(0, end-max(t, last))
        totals[op] += end-t
        last = max(last, end)
    span = last-first
    if span != active + sum(gaps.values()):
        raise AssertionError("device timeline does not balance")
    scale = 1000*rounds
    return dict(span_us=span/scale, busy_us=active/scale, uncovered_us=(span-active)/scale,
                tasks_per_round=len(events)/rounds,
                op_us={k: v/scale for k,v in totals.items()},
                gap_before_us={k: v/scale for k,v in gaps.items()})


def summarize(folder):
    results = []
    records = [json.loads(line) for line in (folder/"results.jsonl").read_text().splitlines()]
    if records[-1]["event"] != "completed":
        raise ValueError("incomplete run")
    for record in records:
        if record["event"] != "device_trace":
            continue
        n = record["length"]
        steps = len(record["speculative_decoding"]["rounds"])
        if record["ranks"] != 8 or n in [r["length"] for r in results]:
            raise ValueError("expected one eight-rank trace per length")
        ranks = []
        for rank in range(8):
            csv_file, = (folder/f"device-{n}"/f"rank-{rank}").rglob("op_summary*.csv")
            with csv_file.open(encoding="utf-8-sig", newline="") as f:
                ranks.append(reduce_rank(csv.DictReader(f), steps))
        summary = dict(length=n, mode=record["mode"], rounds=steps,
                       max_span_us=round(max(r["span_us"] for r in ranks), 3))
        for key in ("span_us", "busy_us", "uncovered_us", "tasks_per_round"):
            summary[key] = round(mean(r[key] for r in ranks), 3)
        for key in ("op_us", "gap_before_us"):
            keys = set().union(*(r[key] for r in ranks))
            values = {k:round(mean(r[key].get(k, 0.) for r in ranks), 3) for k in keys}
            summary[key] = dict(sorted(values.items(), key=lambda x: (-x[1], x[0])))
        results.append(summary)
    if not results:
        raise ValueError("no device traces")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(summarize(parser.parse_args().capture), indent=2))
