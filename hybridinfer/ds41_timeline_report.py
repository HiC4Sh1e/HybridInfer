"""Audit per-request evidence before aggregating full-model graph measurements."""
from collections import defaultdict
import argparse
import csv
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median

from .ds41_timeline import workloads


def p95(xs):
    return sorted(xs)[ceil(len(xs)*.95)-1]


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def batch_metrics(trial):
    rows = trial["rows"]
    first, last = [r["first"] for r in rows], [r["last"] for r in rows]
    tokens = sum(r["tokens"] for r in rows)
    prefill = sum(r["ready"]-r["begin"] for r in rows)
    new_tokens = sum(r["length"]-r["hit"] for r in rows)
    return dict(ttft_ms=mean(first)-trial["begin"],
                tail_ttft_ms=max(first)-trial["begin"],
                prefill_ms=prefill, prefill_tps=new_tokens*1000/prefill,
                tpot_ms=sum(b-a for a, b in zip(first, last))/(tokens-len(rows)),
                e2e_tps=tokens*1000/(trial["end"]-trial["begin"]),
                decode_tps=(tokens-len(rows))*1000/(max(last)-min(first)),
                tokens=tokens, errors=sum(r["errors"] for r in rows))


def request_metrics(t):
    for r in t["rows"]:
        if r["tokens"] < 2:
            raise ValueError("TPOT requires at least two tokens")
        points = [t["begin"], r["begin"], *(v[0] for v in r["chunks"]),
                  r["ready"], r["first"], *(v[0] for v in r["packets"]), t["end"]]
        if (not all(map(isfinite, points)) or points != sorted(points)
                or r["last"] != r["packets"][-1][0]
                or 1 + sum(count for _, count in r["packets"]) != r["tokens"]
                or any(not 1 <= count <= 6 for _, count in r["packets"])):
            raise ValueError("invalid token or time ledger")
        w = 128 if t["variant"] == "direct128" else int(t["variant"][5:])
        if ([v for _, v in r["chunks"]] != [w]*(128//w)
                or r["hit"] != r["length"] - 128 or r["hit"]/r["length"] < .95):
            raise ValueError("invalid prefill shape or hit count")
        yield dict(serial=t["serial"], phase=t["phase"], case=t["case"], rep=t["rep"],
                   variant=t["variant"], batch=len(t["rows"]), slot=r["slot"],
                   sequence=r["sequence"], length=r["length"], hit=r["hit"],
                   hit_rate=r["hit"]/r["length"], start_ms=t["begin"], begin_ms=r["begin"],
                   ready_ms=r["ready"], first_ms=r["first"], last_ms=r["last"], end_ms=t["end"],
                   wait_ms=r["begin"]-t["begin"], prefill_ms=r["ready"]-r["begin"],
                   after_prefill_ms=r["first"]-r["ready"], ttft_ms=r["first"]-t["begin"],
                   tpot_ms=(r["last"]-r["first"])/(r["tokens"]-1),
                   tokens=r["tokens"], errors=r["errors"], bad_ranks=t["bad_ranks"],
                   chunks_ms=json.dumps(r["chunks"]), packets_ms=json.dumps(r["packets"]),
                   input_digest=r["input_digest"], output_digest=r["output_digest"],
                   reference_digest=r["reference_digest"])


def audit(events, lengths=(6144, 16384, 65536, 131072, 262144, 524288)):
    if not events or events[-1]["event"] != "timeline_complete":
        raise ValueError("incomplete run")
    setups = [e for e in events if e["event"] == "timeline_setup"]
    if len(setups) != 1 or setups[0]["repeats"] < 3:
        raise ValueError("missing setup or paired repetitions")
    reps = setups[0]["repeats"]
    trials = [e for e in events if e["event"] == "timeline"]
    if len(trials) != events[-1]["trials"]:
        raise ValueError("missing trials")
    cases = {k: (ns, bs) for k, ns, bs in workloads(lengths)}
    variants = ("eager128", "graph128", "graph64", "graph32")
    refs, warmed, measured, requests = {}, set(), {}, []
    end = 0
    for index, t in enumerate(trials, 1):
        rows, arm = t["rows"], t["variant"]
        batch = len(rows)
        case = t["case"]
        ns, bs = cases[case]
        if (index != t["serial"] or t["begin"] < end or arm not in variants
                or [r["slot"] for r in rows] != list(range(batch))
                or [r["length"] for r in rows] != ns[:batch]
                or t["plan"] != ("tp8" if batch == 1 else "both")):
            raise ValueError("invalid trial identity or chronology")
        end = t["end"]
        for r in rows:
            key = (r["length"], r["sequence"])
            if t["phase"] == "reference":
                if batch != 1 or arm != "eager128" or key in refs or r["errors"]:
                    raise ValueError("invalid TP8 reference")
                refs[key] = r["input_digest"], r["output_digest"]
            elif r["sequence"] != r["slot"]:
                raise ValueError("prompt order changed")
            if (refs[key] != (r["input_digest"], r["reference_digest"])
                    or bool(r["errors"]) != (r["reference_digest"] != r["output_digest"])):
                raise ValueError("TP8 evidence mismatch")
        requests.extend(request_metrics(t))
        if t["phase"] == "warmup":
            warmed.add((case, arm, batch))
        elif t["phase"] == "measure":
            k = case, batch, arm, t["rep"]
            if k in measured or t["captured"] or batch not in bs:
                raise ValueError("duplicate, captured or invalid measurement")
            measured[k] = t
        elif t["phase"] != "reference":
            raise ValueError("unknown phase")
    expected = {(c, b, a, r) for c, (_, bs) in cases.items() for b in bs
                for a in variants for r in range(1, reps+1)}
    required_warmups = {(c, a, b) for c, (_, bs) in cases.items() for a in variants
                        for b in (bs if c == str(lengths[0]) else bs[:1])}
    if (set(measured) != expected or warmed != required_warmups or len(refs) != 8*len(lengths)
            or sum(t["phase"] == "warmup" for t in trials) != len(required_warmups)):
        raise ValueError("incomplete scenario matrix")
    groups = defaultdict(list)
    for key in sorted(measured):
        groups[key[:3]].append(measured[key])
    results = []
    for (case, b, arm), group in groups.items():
        base = groups[case, b, "eager128"]
        if arm != "eager128":
            order = [x["serial"] < y["serial"] for x, y in zip(base, group)]
            if any(x == y for x, y in zip(order, order[1:])):
                raise ValueError("non-alternating pairs")
        metrics = [batch_metrics(t) for t in group]
        base_ms = [batch_metrics(t)["ttft_ms"] for t in base]
        summary = {k: median(m[k] for m in metrics) for k in
                   ("ttft_ms", "tail_ttft_ms", "prefill_ms", "prefill_tps",
                    "tpot_ms", "e2e_tps", "decode_tps")}
        results.append(dict(case=case, batch=b, variant=arm, repetitions=reps,
                            hits=sum(r["hit"] for r in group[0]["rows"]),
                            input_tokens=sum(r["length"] for r in group[0]["rows"]),
                            checked=sum(m["tokens"] for m in metrics),
                            errors=sum(m["errors"] for m in metrics),
                            bad_ranks=sum(t["bad_ranks"] for t in group),
                            ttft_gain=1-summary["ttft_ms"]/median(base_ms),
                            ttft_p95_ms=p95([r["first"]-t["begin"] for t in group for r in t["rows"]]),
                            **summary))
    return results, requests


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


def check_ablation(events, primary):
    """Check independent B1 state comparisons and the chronology of direct-write trials."""
    if events[-1]["event"] != "timeline_complete":
        raise ValueError("unfinished ablation")
    reps, = [e["repeats"] for e in events if e["event"] == "timeline_setup"]
    targets = {(r["length"], r["sequence"]): (r["input_digest"], r["reference_digest"])
               for r in primary if r["phase"] == "reference"}
    trials = [e for e in events if e["event"] == "timeline"]
    if reps < 3 or events[-1]["trials"] != len(trials) or len(targets) != 48:
        raise ValueError("incomplete reference or repeated run")
    arms = ["eager128", "direct128", "graph128"]
    plan = [("reference", "eager128", 0)]
    plan.extend(("warmup", a, 0) for a in [*arms[1:], "graph64", "graph32"])
    for i in range(reps):
        plan.extend(("measure", a, i+1) for a in arms[::1 if i%2==0 else -1])
    expected = []
    for n in sorted({n for n, _ in targets}):
        expected.extend((n, *p, 0) for p in plan)
        if n in (262144, 524288):
            expected.extend((n, "diagnostic", a, 0, j) for j in range(8)
                            for a in ("eager128", "graph128", "eager64", "graph64",
                                      "align64", "eager32", "graph32", "align32"))
    groups, checks, requests = defaultdict(list), {}, []
    previous = 0
    for serial, (trial, control) in enumerate(zip(trials, expected, strict=True), 1):
        row, = request_metrics(trial)
        n, arm = row["length"], row["variant"]
        if ((n, row["phase"], arm, row["rep"], row["sequence"]) != control or row["serial"] != serial
                or row["start_ms"] < previous or trial["plan"] != "tp8"
                or (row["input_digest"], row["reference_digest"]) != targets[n, row["sequence"]]
                or bool(row["errors"]) != (row["output_digest"] != row["reference_digest"])):
            raise ValueError("B1 trial, order or reference mismatch")
        if row["phase"] == "warmup":
            if trial["fields"] <= 6:
                raise ValueError("missing compressed KV and index evidence")
            checks[n, arm] = trial
        elif row["phase"] == "measure" and (trial["captured"] or trial["fields"]):
            raise ValueError("state inspection or graph capture inside measurement")
        row.update(different_fields=len(trial["state_diff"]),
                   state_diff=json.dumps(trial["state_diff"], sort_keys=True),
                   same_width_diff=json.dumps(trial["same_width_diff"], sort_keys=True))
        requests.append(row)
        if row["phase"] != "diagnostic":
            groups[n, arm].append(row)
        previous = row["end_ms"]
    summary = []
    for (n, arm), check in checks.items():
        trials = groups[n, arm]
        measured = [r for r in trials if r["phase"] == "measure"]
        summary.append(dict(length=n, variant=arm, compared_fields=check["fields"],
                            different_fields=len(check["state_diff"]),
                            differing_ranks_by_field=json.dumps(check["state_diff"], sort_keys=True),
                            errors=sum(r["errors"] for r in trials),
                            bad_ranks=sum(r["bad_ranks"] for r in trials),
                            eager_ttft_ms=median(r["ttft_ms"] for r in groups[n, "eager128"]
                                                 if r["phase"] == "measure"),
                            ttft_ms=median(r["ttft_ms"] for r in measured) if measured else None))
    return summary, requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ablation", type=Path)
    args = parser.parse_args()
    results, rows = audit(read(args.source))
    args.destination.mkdir(parents=True, exist_ok=True)
    write_csv(args.destination/"ds41-graph-matrix.csv", results)
    write_csv(args.destination/"ds41-graph-requests.csv", rows)
    if args.ablation:
        checks, extra = check_ablation(read(args.ablation), rows)
        write_csv(args.destination/"ds41-ablation.csv", checks)
        write_csv(args.destination/"ds41-ablation-requests.csv", extra)
        rows.extend(extra)
        print("State comparisons with differences:", sum(bool(r["different_fields"]) for r in checks))
    print(len(results), "cases", len(rows), "requests", sum(r["tokens"] for r in rows), "tokens")
    if any(r["errors"] or r["bad_ranks"] for r in rows):
        raise SystemExit("quality check failed; inspect affected cases")


if __name__ == "__main__":
    main()
