"""Audit the DS41 page experiment. Requires the matching HybridRSI checkout."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from hybridrsi.experiment import evaluate, evaluate_replays
from hybridrsi.timeline import read_events, summarize

LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)
MIXED = [LENGTHS[i] for i in (0,5,1,4,2,3,5,0)]
SCENES = {(str(n), b): [n]*b for n in LENGTHS for b in (1,2,4,8)}
SCENES.update({("mixed", b): MIXED[:b] for b in (2,4,8)})
KINDS = ("contiguous","paged")
GATES = dict(min_prefix_hit=.95, min_gain=0, max_p95_growth=.05)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(items):
    return sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def p95(samples):
    return sorted(samples)[ceil(.95*len(samples))-1]


def metrics(trial, replay=None):
    rows = trial["rows"]
    lengths = [r["length"] for r in rows]
    b = len(lengths)
    ok = not (trial["errors"] or trial["bad_ranks"] or trial["bad_states"])
    if replay is not None:
        ok &= not replay["bad_ranks"]
        scope = "fixed-speculative-steps-including-first-packet"
        tokens = replay["tokens"]
        checked = b*6*replay["steps"]
        ms = b*replay["ms"]/tokens
        tail = p95(replay["intervals"])
        output = replay["digest"]
    else:
        scope = "anchor-to-last-host-packet"
        checked = tokens = trial["tokens"]
        ms = trial["tpot_ms"]
        gaps = []
        for r in rows:
            start = r["ttft_ms"]
            for end, _ in r["packets"]:
                gaps.append(end-start)
                start = end
        tail = p95(gaps)
        output = fingerprint([r["output_digest"] for r in rows])
    row = dict(case=trial["case"], length=max(lengths), batch_size=b,
               input_lengths=lengths, passed=ok, accuracy=int(ok), tokens=tokens,
               checked_tokens=checked, tpot_ms=ms, p95_ms=tail, timing_scope=scope,
               prefix_hits=[r["hits"] for r in rows],
               prefix_hit_rate=min(r["hits"]/r["length"] for r in rows),
               input_digest=fingerprint([r["input_digest"] for r in rows]), output_digest=output)
    return dict(model="DeepSeek-V4.1-Flash-1017", device="Ascend950DT", topology="TP8",
                dtype="bf16", passed=ok, accuracy=int(ok), results=[row])


def screen(pairs, alternating):
    try:
        result = (evaluate_replays if alternating else evaluate)(pairs, GATES)
        return result["cases"][0]
    except ValueError as error:
        return dict(passed=False, rejections=[str(error)])


def audit(events, previous=None):
    data = summarize(events, baseline="contiguous")
    setups = [e for e in events if e["event"] == "pages_setup"]
    require([e["kind"] for e in setups] == list(KINDS), "layout order changed")
    output_limit, = {e.get("output_limit",64) for e in setups}
    require(output_limit == 64 or output_limit >= 1024, "unsupported output length")
    repeats, steps = setups[0]["repeats"], setups[0]["steps"]
    require(repeats >= 3 and steps >= 2 and all((e["steps"],e["repeats"]) == (steps,repeats)
                                 for e in setups), "inconsistent round counts")
    require(events[-1]["event"] == "pages_complete" and
            events[-1]["measured"] == len(SCENES)*2*repeats, "incomplete run")
    ref, warm, groups = {}, set(), defaultdict(list)
    for t in data["trials"]:
        kind, case, b = t["arm"], t["case"], t["batch"]
        phase = t["phase"]
        require(kind in KINDS and phase in ("reference","warmup","measure"), "unexpected phase")
        if phase == "reference":
            require(b == 1 and t["plan"] == "tp8" and kind == "contiguous", "unexpected reference")
        elif phase == "warmup":
            require(b == 8 and (kind,case) not in warm, "invalid warmup")
            warm.add((kind,case))
        else:
            require((kind,case) in warm and (case,b) in SCENES, "missing warmup or invalid input")
            groups[case,b,kind].append(t)
        require([r["length"] for r in t["rows"]] == SCENES[case,b], "slot order changed")
        for r in t["rows"]:
            key = r["length"],r["sequence"]
            require(r["hits"] == r["length"]-128 and r["hits"]/r["length"] >= .95
                    and len(r["chunks"]) == 1 and r["tokens"] == output_limit, "unexpected token counts")
            if phase == "reference":
                require(key not in ref and r["reference_digest"] == r["output_digest"],
                        "invalid independent reference")
                ref[key] = (r["input_digest"], r["output_digest"])
            else:
                require(r["sequence"] == r["slot"] and
                        ref[key] == (r["input_digest"],r["reference_digest"]),
                        "reference does not match the input")
    require(len(ref)==48 and len(warm)==14 and len(groups)==54, "missing samples")
    historical = None
    if previous:
        sizes = {r["tokens"] for t in previous if t.get("phase")=="reference" for r in t["rows"]}
        require(sizes == {output_limit}, "timeline and page output lengths differ")
        gold = {(r["length"], r["sequence"]): (r["input_digest"], r["output_digest"])
                for t in previous if t.get("phase")=="reference" for r in t["rows"]}
        require(set(gold)==set(ref), "different historical reference matrix")
        historical = sum(gold[k]!=v for k,v in ref.items())
    require(all(t.get("state_fields")==len(t["rows"])*14 for t in events
                if t["event"]=="timeline" and t["phase"]!="measure"), "missing state fields")
    installs = {(e["case"],e["kind"]):e for e in events if e["event"]=="prefix_install"}
    ends = {(e["case"],e["kind"]):e for e in events if e["event"]=="pages_end"}
    require(set(installs)==set(ends)=={(c,k) for k,c in warm}, "missing page telemetry")
    memory = []
    for key,e in installs.items():
        if key[1] != "paged":
            continue
        d = installs[key[0],"contiguous"]
        k, last = e["kv"], ends[key]["kv"]
        require(k["physical_bytes"]==k["physical_pages"]*k["page_bytes"] and
                k["physical_pages"]+k["aliases"]==k["mapped_pages"] and
                k["dense_bytes"]==d["kv"]["physical_bytes"], "broken page accounting")
        memory.append(dict(case=key[0], dense_mib=k["dense_bytes"]/2**20,
                           physical_mib=k["physical_bytes"]/2**20, mapped_pages=k["mapped_pages"],
                           aliases=k["aliases"], physical_pages=k["physical_pages"],
                           saved=1-k["physical_bytes"]/k["dense_bytes"],
                           dense_install_ms=d["end"]-d["begin"], paged_install_ms=e["end"]-e["begin"],
                           extra_maps=last["maps"]-k["maps"],extra_unmaps=last["unmaps"]-k["unmaps"]))
    records = defaultdict(list)
    for e in data["replay"]:
        pk = e["committed"]
        require(e["steps"]==len(pk)==len(e["intervals"])==steps and
                all(len(row)==e["batch"] and all(1<=x<=6 for x in row) for row in pk) and
                sum(map(sum,pk))==e["tokens"] and isclose(sum(e["intervals"]),e["ms"]),
                "invalid decode packet counts or times")
        records[e["case"],e["batch"],e["kind"]].append(e)
    require(set(records)==set(groups), "missing replay groups")
    summary, results = [], []
    for case,b in SCENES:
        row = dict(case=case,batch=b)
        for kind in KINDS:
            prefix = kind,case,b
            trials = groups[case,b,kind]
            rv = records[case,b,kind]
            require([t["rep"] for t in trials]==list(range(1,repeats+1)),
                    f"invalid repetition order {prefix}")
            require(len(rv)==2*repeats, f"missing replay {prefix}")
            pairs = []
            for i,t in enumerate(trials):
                order = rv[i*2:i*2+2]
                require([x["path"] for x in order] == ["base","tuned"][::1 if i%2==0 else -1]
                        and all(x["rep"]==i+1 for x in order) and order[0]["end"]<=order[1]["begin"],
                        f"expected alternating pairs {prefix}")
                pair = []
                for j,x in enumerate(order):
                    if x["path"] == ("base" if kind=="contiguous" else "tuned"):
                        require(x["plan"]==t["plan"], "request plan differs from corresponding replay")
                    pair.append(dict(metrics(t,x), rep=i, order=j))
                pairs.append(pair[::1 if i%2==0 else -1])
            result = screen(pairs, True)
            results.append(dict(scenario=case,batch=b,comparison=kind+"-index",**result))
            for j,path in enumerate(("base","tuned")):
                name = kind+"_"+path
                row[name] = mean(p[j]["results"][0]["tpot_ms"] for p in pairs)
                stream = [r for r in rv if r["path"]==path]
                row[name+"_first_ms"] = mean(r["intervals"][0] for r in stream)
                row[name+"_steady"] = mean(
                    b*sum(r["intervals"][1:])/(r["tokens"]-sum(r["committed"][0]))
                    for r in stream)
            row[kind+"_screen"] = result["passed"]
        row["page_only"] = 1-row["paged_base"]/row["contiguous_base"]
        row["page_only_tuned"] = 1-row["paged_tuned"]/row["contiguous_tuned"]
        row["index_on_pages"] = 1-row["paged_tuned"]/row["paged_base"]
        row["combined"] = 1-row["paged_tuned"]/row["contiguous_base"]
        row["combined_steady"] = 1-row["paged_tuned_steady"]/row["contiguous_base_steady"]
        row["index_steady"] = 1-row["paged_tuned_steady"]/row["paged_base_steady"]
        row["page_steady"] = 1-row["paged_tuned_steady"]/row["contiguous_tuned_steady"]
        first = records[case,b,KINDS[0]]
        second = records[case,b,KINDS[1]]
        require(all((a["path"],a["plan"]) == (b2["path"],b2["plan"])
                    for a,b2 in zip(first,second,strict=True)), "cross-layout replay plan drift")
        row["same_packets"] = len({e["digest"] for e in first+second}) == 1 and not any(
            e["bad_ranks"] for e in first+second)
        reqs = [(metrics(a),metrics(b2)) for a,b2 in zip(groups[case,b,KINDS[0]],
                                                          groups[case,b,KINDS[1]], strict=True)]
        gate = screen(reqs, False)
        row["serving_screen"] = gate["passed"]
        results.append(dict(scenario=case,batch=b,comparison="serving-sequential",**gate))
        summary.append(row)
    return dict(memory=memory, comparison=summary, gates=results, scope="resident", promotion=False,
                historical_reference_differences=historical,
                bad_replays=sum(bool(t["bad_ranks"]) for t in data["replay"]),
                bad_states=sum(bool(t["bad_states"]) for t in data["trials"]),
                bad_outputs=sum(bool(t["bad_ranks"] or t["errors"]) for t in data["trials"]))


def write(events, destination, previous=None):
    result = audit(events, previous)
    destination.mkdir(parents=True, exist_ok=True)
    for key in ("memory","comparison"):
        with (destination/(key+".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result[key][0]), lineterminator="\n")
            w.writeheader()
            w.writerows(result[key])
    (destination/"gates.json").write_text(json.dumps(result,indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    data = write(read_events(args.source), args.destination,
                 read_events(args.previous) if args.previous else None)
    print({k:v for k,v in data.items() if not isinstance(v,list)})
    if (any(data[k] for k in ("bad_replays","bad_states","bad_outputs","historical_reference_differences"))
            or not all(r["same_packets"] for r in data["comparison"])):
        raise SystemExit("quality check failed, inspect the exported results")
