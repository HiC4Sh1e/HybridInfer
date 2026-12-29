"""Summarize TP41 B1 repeated-output trials. Keep diagnostic failures visible.

Run with HybridRSI and HybridInfer on PYTHONPATH. Every group is a resident
screen, including balanced four-arm orders which are not strict A/B alternation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from hybridrsi.experiment import evaluate, evaluate_replays
if __package__:
    from .ds41_four_way import metrics, read
    from .ds41_stock_1k_report import audit_packets
else:
    from ds41_four_way import metrics, read
    from ds41_stock_1k_report import audit_packets


from hybridinfer.models.ds41 import digest
from hybridinfer.experiments.benchmark_lengths import repeat_reference, MIN_OUTPUT

ROOT = Path(__file__).parent / "data"
LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)


def stages(root, item):
    n, mode = item["length"], item["mode"]
    values = {}
    for rank in range(8):
        with np.load(root / f"ticks-{n}-{mode}-{rank}.npz") as data:
            for arm in ("local", "test"):
                clock = data[arm]
                if clock.shape not in ((12,8,64,4),(32,8,64,4)) or (np.diff(clock, axis=-1)<0).any():
                    raise ValueError("unexpected lane clocks")
                # Take the last lane of each stage within a rank, not a sum of lane times.
                us = np.diff(clock.max(axis=2), axis=-1) / 1000.
                values.setdefault(arm, []).append(us)
    result = {}
    for arm, rows in values.items():
        x = np.stack(rows)
        if (x < 0).any():
            raise ValueError("non-monotone clocks")
        total = x.sum(axis=-1)
        result[arm] = dict(by_layer_us={layer: dict(
            prepare_score_select=x[:, :, i].mean(axis=(0,1)).tolist(),
            mean_us=float(total[:,:,i].mean()),
            max_rank_mean_us=float(total[:,:,i].mean(axis=1).max()),
            min_rank_mean_us=float(total[:,:,i].mean(axis=1).min()))
            for i,layer in enumerate(LAYERS)},
            consumers_us=float(total[:,:,4:].sum(axis=2).mean()),
            all_us=float(total.sum(axis=2).mean()),
            consumers_critical_proxy_us=float(total[:,:,4:].max(axis=0).sum(axis=1).mean()))
    return result


def screen(samples, arms, n, prefix, a, b):
    pairs = []
    for i in range(1, len(samples[a])):
        pair = []
        if set(arms[i]) != set(samples) or len(arms[i]) != len(samples):
            raise ValueError("missing arm in rotation")
        for k in (a, b):
            row = samples[k][i]
            if row["hits"] != n-128 or not row["ok"]:
                raise ValueError("invalid request")
            rel = int(arms[i].index(k) > arms[i].index(b if k == a else a))
            pair.append(dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend 950DT", topology="TP8",
                             rep=i-1, order=rel, passed=True, accuracy=1,
                             results=[dict(case="repeat", length=n, batch_size=1, tokens=row["tokens"],
                               accuracy=1, passed=True, output_digest=row["output_digest"],
                               input_digest=prefix["prompt"], checked_tokens=row["tokens"],
                               timing_scope="host_first_to_last_delivery",
                               prefix_hit_rate=row["hit_rate"], tpot_ms=row["tpot_ms"],
                               p95_ms=row["itl_p95_ms"])]))
        pairs.append(pair)
    gates = dict(required=[["repeat", n, 1]], min_gain=.01, min_prefix_hit=.95, max_p95_growth=.05)
    orders = [p[0]["order"] for p in pairs]
    if abs(2*sum(orders)-len(orders)) > 1:
        raise ValueError("unbalanced resident order")
    alternating = all(x == i%2 for i,x in enumerate(orders))
    report = (evaluate_replays if alternating else evaluate)(pairs, gates)
    row, = report["cases"]
    return dict(row, baseline=a, candidate=b, order=orders, alternating=alternating,
                scope="resident", pairs=len(pairs))


def probe_order(records):
    """Check the equal-predecessor probes, including an independent final local."""
    probes = [r for r in records if r["event"] == "probe_order"]
    tags = ("en", "zh_after_en", "zh_after_zh")
    expected = [(i, mode, tag) for i, mode in enumerate(
        ("local", "rows", "l24", "shared", "local"), 1) for tag in tags]
    stats = []
    for n in sorted({r["length"] for r in probes}):
        samples = [r for r in probes if r["length"] == n]
        if [(r["rep"],r["mode"],r["tag"]) for r in samples] != expected:
            raise ValueError("missing or reordered probe")
        for row in samples:
            tag = row["tag"]
            last = 119 if tag == "en" else 93
            if row["suffix"] != last or row["hits"] != n-128:
                raise ValueError("unexpected probe token count")
            left, pos = records[0]["tokens"]-1, 1024+n-128+last
            for at, acc, k in row["rounds"]:
                if at != pos or not 0 <= acc <= 5 or not 0 < k == min(acc+1,left):
                    raise ValueError("invalid probe cursor")
                left -= k
                pos += acc+1
            if left:
                raise ValueError("incomplete probe delivery")
            same = samples[tags.index(tag)]
            first = samples[0 if last == 119 else 1]
            for ref,entry in ((same,row),(first,row["vs_first"])):
                diff = entry["first_difference"]
                if not (ref["prompt"] == row["prompt"] and
                        (diff is None) == (ref["ids"] == row["ids"]) and
                        (diff is None or 1 <= diff <= records[0]["tokens"]) and
                        entry["same_rounds"] == (ref["rounds"] == row["rounds"])):
                    raise ValueError("inconsistent probe comparison")
        for tag in tags:
            s = [r for r in samples if r["tag"]==tag]
            stats.append(dict(length=n, tag=tag, output_variants=len({r["ids"] for r in s}),
                              same_rounds=all(r["same_rounds"] for r in s),
                              local_repeat_ok=s[-1]["ids"]==s[0]["ids"] and s[-1]["same_rounds"],
                              differs_from_first=sum(r["vs_first"]["first_difference"] is not None for r in s),
                              first_differences=[r["first_difference"] for r in s],
                              rounds=[len(r["rounds"]) for r in s]))
    return stats


def analyze(records, folder):
    if records[0]["event"]!="loaded" or records[0]["ranks"]!=8:
        raise ValueError("invalid header")
    five = records[0].get("profile")=="five"
    revision = ("66e099a4f36d3f59a108edb8943033993e4aaaf0" if five else
                "241bc55346e30d94a2f7b1467bee33129d0c062d")
    if records[0]["revision"] != revision:
        raise ValueError("unexpected stock graph revision")
    tokens = records[0]["tokens"]
    if tokens < MIN_OUTPUT or records[0]["graphs"]!=(1 if five else 2):
        raise ValueError("wrong per-request length or graph count")
    gold = digest(repeat_reference(tokens))
    archived = read(ROOT / "ds41-stock-1k-four.jsonl.gz")
    inputs = {r["length"]:r["prompt"] for r in archived if r["event"]=="prefix"}
    for r in records:
        if r["event"] in ("request","device_trace","settling"):
            audit_packets(r,tokens)
            if not r["ok"] or r["output_digest"]!=gold:
                raise ValueError("reference mismatch")
    ordered = probe_order(records)
    if records[0].get("profile")=="four":
        expected_lengths = {r["length"] for r in records if r["event"]=="prefix"}
        if not ordered or {r["length"] for r in ordered} != expected_lengths:
            raise ValueError("missing fixed-order probes")
    diagnostics = [r for r in records if r["event"] not in {"request","prefix"}]
    clocks = []
    results = []
    for r in records:
        if r["event"] == "clock":
            clocks.append(dict(length=r["length"], mode=r["mode"], ok=r["ok"], **stages(folder, r)))
    groups = dict.fromkeys((r["group"],r["length"]) for r in records if r["event"]=="request")
    for name,n in groups:
        if name=="audit" and not five:
            continue  # All four-kernel audit requests are repeated warmups.
        if five and name!="audit":
            raise ValueError("unexpected five-kernel group")
        p = next(r for r in records if r["event"]=="prefix" and r["length"]==n)
        if p["reference"]!=gold or inputs.get(n,p["prompt"])!=p["prompt"]:
            raise ValueError("changed input or gold digest")
        samples, arms = {}, {}
        for r in records:
            if r["event"]=="request" and (r["group"],r["length"])==(name,n):
                samples.setdefault(r["mode"], []).append(dict(r,backend="tp8",output_tokens=tokens))
                arms.setdefault(r["rep"], []).append(r["mode"])
        reps = 4 if name=="prefill" else records[0]["repeats"]
        expected = {"original","restore"} if name=="prefill" else (
            {"local","l24"} if name=="pilot" else {"local","l24","shared"})
        if five:
            expected = {"five"}
        if not expected.issubset(samples) or (five and set(samples)!=expected):
            raise ValueError("one or more requested test arms are missing")
        if any(len(rows)!=1+reps for rows in samples.values()):
            raise ValueError(f"incomplete group {name}/{n}")
        stats = {k:metrics(rows,reps,n,p["reference"]) for k,rows in samples.items()}
        for k, rows in samples.items():
            stats[k].update(accepted=sum(r["speculative_decoding"]["accepted_tokens"] for r in rows[1:]),
                            drafts=sum(r["speculative_decoding"]["draft_tokens"] for r in rows[1:]),
                            warmup_tp_ms=rows[0]["tpot_ms"])
        tests = []
        for base in ("local", "rows", "original"):
            if base not in samples:
                continue
            for cand in samples:
                if cand==base or cand=="local":
                    continue
                t = screen(samples, arms, n, p, base, cand)
                t["same_round_count"] = sum(
                    a["speculative_decoding"]["rounds"] == b["speculative_decoding"]["rounds"]
                    for a,b in zip(samples[base][1:],samples[cand][1:],strict=True))
                tests.append(t)
        results.append(dict(group=name,length=n,modes=stats,tests=tests,orders=arms))
    lengths = {x["length"] for x in results if x["group"]=="matrix"}
    probe_bad = [(d["length"],d["suffix"],m) for d in diagnostics if d["event"]=="probe"
                 for m,v in d["same_rounds"].items() if not v or d["first_difference"][m] is not None]
    same_inputs = all(d["aa"] and all(d["same_order"]) and d["output_ok"]
                      for d in diagnostics if d["event"]=="replay")
    shadows = [v for v in diagnostics if v["event"]=="shadow_pair"]
    stable = bool(shadows) and all(s["ok"] and not any(s["aa"]+s["bb"]) for s in shadows)
    differing = [(r["group"],r["length"],t["baseline"],t["candidate"])
                 for r in results for t in r["tests"] if t["same_round_count"]!=t["pairs"]]
    return dict(results=results,diagnostics=diagnostics,clocks=clocks,probe_order=ordered,
                completed=records[-1]["event"]=="completed",scope="resident",
                six_lengths=lengths=={6144,16384,65536,131072,262144,524288},
                matched_replays=same_inputs,stable_shadows=stable,probe_differences=probe_bad,
                round_differences=differing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=analyze(read(args.trial),args.trial.parent)
    args.output.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf-8")
