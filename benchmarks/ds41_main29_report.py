"""Audit complete 1024-token HybridInfer runs and screen resident pairs with HybridRSI."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

if __package__:
    from .ds41_cold_report import GOLD, LENGTHS, delivery, require, screen
else:
    from ds41_cold_report import GOLD, LENGTHS, delivery, require, screen


def trajectory(row):
    codes = row["speculative_decoding"]["rounds"]
    return sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest()


def summarize(rows, length):
    sums = list(map(sum, zip(*(delivery(row, length) for row in rows))))
    span, accepted, _, rounds = sums
    return dict(measured=len(rows), tpot_ms=span/(1023*len(rows)), itl_ms=span/rounds,
                acceptance=accepted/(5*rounds), rounds=rounds/len(rows),
                ttft_ms=mean(r["ttft_ms"] for r in rows),
                hit_rate=(length-128)/length, tpot_samples=[r["tpot_ms"] for r in rows],
                trajectories=sorted({trajectory(r) for r in rows}))


def key_checks(rows, n, samples, order, workspace_bytes):
    """Audit count, position and outcome of every diagnostic, including warmup."""
    events = [r for r in rows if r.get("length") == n]
    checks = [r for r in events if r["event"] == "key_audit"]
    expected = ["local", "l24", "shared", "shared", "group"]
    if n == 131072:
        expected.append("shared")
    require([r["variant"] for r in checks] == expected, "missing or reordered T6 diagnostics")
    for index, row in enumerate(checks):
        crossing = index == 5
        active = [] if n < 131072 or row["variant"] == "local" else [24, 28, 32, 36]
        if row["variant"] == "l24":
            active = active[:1]
        require(row["steps"] == 16 and row["crossing"] == crossing and row["sample"] == int(crossing)
                and row["active"] == active and row["ok"] and row["differences"] == [0]*19
                and row["compared_codes"] > 0, "failed T6 diagnostic")
        require(132096 <= row["pos"] <= 132101 if crossing else row["pos"] == n+1024,
                "wrong snapshot position")
        if active:
            require(0 < row["union_blocks"] <= 8*4096 and row["union_blocks"] <= row["padded_blocks"] <= 8*4608
                    and 0 <= 8*row["union_blocks"]-row["key_records"]-row["rolled"] <= 8*7
                    and 1 <= row["kept"] <= 6 and 0 <= row["restored"] <= row["rolled"]
                    and row["rolled"] <= sum(max(0, 2*(i%3)+2-row["kept"]) for i in range(8)),
                    "invalid gather counts")
        else:
            require(row["key_records"] == row["union_blocks"] == row["padded_blocks"] == row["rolled"] == row["restored"] == 0, "unexpected gather")
    summary = dict(workspace_bytes=workspace_bytes, probes=checks)
    require(len({trajectory(x) for group in samples.values() for x in group}) == 1, "acceptance drift")
    picks = [r for r in events if r["event"] == "prefill_indices"]
    questions = [119, 93] if rows[0]["probes"] and n >= 65536 else []
    expected_picks = [0, *questions] if n >= 65536 else []
    require([r["question"] for r in picks] == expected_picks, "missing or unexpected sparse prefill")
    probes = [r for r in events if r["event"] == "sparse_probe"]
    require([r["question"] for r in probes] == questions and all(
        r["ok"] and r["hits"] == n-128 and r["tokens"] == 1024 for r in probes), "invalid question probes")
    for p in picks:
        require(p["ok"] and p["ids_per_rank"] == 4*128*512 and p["diff"] == [0]*4
                and 1 <= p["tile_rows"] <= 16 and p["products"] == 4*((127//p["tile_rows"])+1),
                "invalid sparse prefill selection")
    if picks:
        require(all(order[rep] == (["optimized", "sparse"] if rep%2 else ["sparse", "optimized"])
                    for rep in order), "unpaired prefill")
        dense, sparse = ([x["ttft_ms"] for x in samples[name][1:]] for name in ("optimized", "sparse"))
        summary.update(prefill=picks[0], questions=probes, ttft_gain=1-mean(sparse)/mean(dense),
                       wins=sum(y < x for x,y in zip(dense, sparse, strict=True)))
    return summary


def audit(rows):
    head = rows[0]
    require(head["event"] == "loaded" and head["graphs"] == 2 and head["ranks"] == 8
            and head["output_tokens"] == 1024 and head["repeats"] >= 1, "invalid TP8 control")
    require(head["capacity"] == (524288 if head["mode"] == "stock" else 526848),
            "unexpected KV capacity")
    require(head["mode"] != "stock" or 524288 not in head["lengths"], "stock overruns its KV capacity")
    require(sum(r["event"] == "loaded" for r in rows) == 1
            and sum(r["event"] == "completed" for r in rows) == 1, "mixed startups")
    require(all(r.get("mode") == head["mode"] and r.get("length") in [None, *head["lengths"]]
                for r in rows), "mixed mode or lengths")
    require(rows[-1]["event"] == "completed" and rows[-1]["ok"], "unfinished run")
    require(len(set(head["lengths"])) == len(head["lengths"]) and set(head["lengths"]) <= set(LENGTHS),
            "unexpected length")
    resident = any(r["event"] == "captured" for r in rows)
    diagnostic = head.get("audit_keys", False)
    if diagnostic:
        require(not resident and head["mode"] == "optimized" and head["repeats"] >= 3
                and head["workspace_bytes"] in (11 << 20, 29 << 20), "invalid key audit configuration")
    require(not resident or head["mode"] == "local", "missing local control")
    result = dict(flags=head["flags"], mode=head["mode"], options=head["options"], startup_s=head["startup_s"],
                  capacity=head["capacity"], cases={}, probes={})
    for n in head["lengths"]:
        variants = ["local", "shared", "group"] if resident else [head["mode"]]
        if diagnostic and n >= 65536:
            variants.append("sparse")
        prefix, = [r for r in rows if r["event"] == "prefix" and r["length"] == n]
        require(prefix["expected"] == GOLD, "changed output reference")
        samples, order = defaultdict(list), defaultdict(list)
        for row in rows:
            if row["event"] != "request" or row["length"] != n:
                continue
            rep, name = row["rep"], row["variant"]
            require(row["phase"] == ("measure" if rep else "warmup") and row["output_digest"] == GOLD
                    and row["first_difference"] is None and row["ok"] and row["hits"] == n-128
                    and isclose(row["hit_rate"], (n-128)/n) and row["hit_rate"] >= .95,
                    "incorrect output or prefix")
            delivery(row, n)
            require(row["order"] == len(order[rep]) and name in variants, "bad order")
            samples[name].append(row)
            order[rep].append(name)
        for name in variants:
            require([r["rep"] for r in samples[name]] == list(range(head["repeats"]+1)), "missing rep")
        item = dict(prompt=prefix["prompt"], prefix=prefix["prefix"],
                    variants={k: summarize(v[1:], n) for k,v in samples.items()},
                    warmup={k: summarize(v[:1], n) for k,v in samples.items()})
        if diagnostic:
            item["key_audit"] = key_checks(rows, n, samples, order, head["workspace_bytes"])
        if resident:
            for a,b in (("local","shared"), ("shared","group"), ("local","group")):
                same = len({trajectory(r) for name in (a,b) for r in samples[name]}) == 1
                gate = screen(samples, order, n, prefix, a, b)
                require(gate["alternating"], "not alternating")
                if not same:
                    gate["passed"] = False
                    gate["rejections"].append("acceptance_trajectory")
                item[a+"_"+b] = gate
        result["cases"][n] = item
    for row in rows:
        if row["event"] == "probe":
            require(row["suffix"] not in result["probes"] and row["tokens"] == 1024
                    and len(row["prefix_digests"]) == row["tokens"]
                    and row["prefix_digests"][-1] == row["output_digest"], "bad probe")
            delivery(dict(row, ok=True), row["length"])
            result["probes"][row["suffix"]] = {k:row[k] for k in
                ("prompt","first_eos","output_digest","prefix_digests","itl_ms","tpot_ms","decode_rounds")}
    return result


def compare(base, trial, name):
    require(base["flags"] == trial["flags"], "different graph settings")
    keys = set(base["cases"]) & set(trial["cases"])
    require(keys, "no shared lengths")
    comparisons = {}
    for n in sorted(keys):
        x, y = base["cases"][n], trial["cases"][n]
        require((x["prompt"],x["prefix"]) == (y["prompt"],y["prefix"]), "different input")
        a, b = x["variants"][base["mode"]], y["variants"][name]
        paths = a["trajectories"] + b["trajectories"] + x["warmup"][base["mode"]]["trajectories"]
        paths += y["warmup"][name]["trajectories"]
        if "key_audit" in x and "key_audit" in y:
            require(x["key_audit"].get("questions") == y["key_audit"].get("questions"),
                    "different long-context output or acceptance")
        comparisons[n] = dict(tpot_gain=1-b["tpot_ms"]/a["tpot_ms"],
                              itl_gain=1-b["itl_ms"]/a["itl_ms"], same_rounds=len(set(paths)) == 1)
    probes = {}
    for n in set(base["probes"]) & set(trial["probes"]):
        a, b = base["probes"][n], trial["probes"][n]
        require(a["prompt"] == b["prompt"], "different probe")
        diff = next((i for i,(p,q) in enumerate(zip(a["prefix_digests"],b["prefix_digests"]),1)
                     if p != q), None)
        probes[n] = dict(first_difference=diff, eos=[a["first_eos"], b["first_eos"]])
    return dict(cases=comparisons, probes=probes)


def report(files):
    runs = {}
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as stream:
            runs[path.name] = audit([json.loads(line) for line in stream])
    require(len(runs) == len(files), "use distinct filenames")
    control = next(iter(runs.values()))
    comparisons = {name:compare(control, trial, trial["mode"]) for name,trial in list(runs.items())[1:]}
    for trial in runs.values():
        for probe in trial["probes"].values():
            del probe["prefix_digests"]
    return dict(runs=runs, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="first run is the control")
    print(json.dumps(report(parser.parse_args().files), indent=2))
