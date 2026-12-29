"""Evaluate the resident runs with the sibling HybridRSI package (not promotion)."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from hybridrsi.experiment import evaluate
from hybridinfer.experiments.ds41_timeline_report import audit, batch_metrics, p95, read


def signature(items):
    return sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def report(t):
    rows, metrics = t["rows"], batch_metrics(t)
    gaps = []
    for row in rows:
        prev = row["first"]
        for when, _ in row["packets"]:
            gaps.append(when-prev)
            prev = when
    ok = not metrics["errors"] and not t["bad_ranks"]
    result = dict(case=t["case"], length=max(r["length"] for r in rows), batch_size=len(rows),
                  passed=ok, accuracy=int(ok), input_lengths=[r["length"] for r in rows],
                  prefix_hits=[r["hit"] for r in rows], tokens=metrics["tokens"],
                  checked_tokens=metrics["tokens"], tpot_ms=metrics["tpot_ms"], p95_ms=p95(gaps),
                  timing_scope="anchor-to-last-host-packet", prefix_hit_rate=min(
                      r["hit"]/r["length"] for r in rows),
                  input_digest=signature([r["input_digest"] for r in rows]),
                  output_digest=signature([r["output_digest"] for r in rows]))
    return dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend950DT", topology="TP8",
                dtype="bf16", passed=ok, accuracy=int(ok), results=[result])


def check(events):
    # Audit validates real chronological A/B alternation, including cases that
    # start with the candidate. Never relabel reps to synthesize an A-first run.
    audit(events)
    groups = defaultdict(list)
    for t in events:
        if t["event"] == "timeline" and t["phase"] == "measure":
            groups[t["case"], len(t["rows"]), t["variant"]].append(t)
    rows = []
    for (case, b, arm), group in groups.items():
        if arm == "eager128":
            continue
        base = groups[case, b, "eager128"]
        pairs = [(report(a), report(c)) for a, c in zip(base, group, strict=True)]
        try:
            result = evaluate(pairs, {"min_prefix_hit": .95, "min_gain": 0, "max_p95_growth": .05})
            outcome = result["cases"][0]
        except ValueError as error:
            outcome = {"passed": False, "rejections": [str(error)]}
        rows.append(dict(workload=case, batch=b, arm=arm, **outcome))
    return {"scope": "resident", "promotion": False, "tail": "p95 host packet gap",
            "decisions": rows}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(check(read(sys.argv[1])), indent=2), encoding="utf8")
