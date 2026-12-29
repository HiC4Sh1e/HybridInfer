"""Audit device timings, ablations and TP8 batch scaling against earlier TP8 outputs."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import isclose

from check_page_replays import LENGTHS, MIXED, SCENES, metrics, require, screen, p95
from hybridrsi.latency import delivery_metrics

ROOT = Path(__file__).resolve().parent / "data"
ARMS = ("stock", "tuned")


def events(name):
    source = ROOT.parent if name == "timeline" else ROOT
    with gzip.open(source / ("ds41-"+name+".jsonl.gz"),"rt",encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write(name, rows):
    with (ROOT / ("ds41-"+name+".csv")).open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def references():
    ref = {r["input_digest"]:r["output_digest"] for x in events("timeline")
           if x.get("phase") == "reference" for r in x["rows"]}
    require(len(ref) == 48, "incomplete independent B1 set")
    previous = {x["batch"]:x["output"] for x in events("pool")
                if x["event"]=="pool_request" and x["tokens"]==32768 and
                x["kind"]=="pool" and x["window"]==0 and x["case"]=="mixed"}
    require(set(previous)=={1,2,4,8}, "incomplete 32K set")
    return ref,previous


def audit_profile(data, ref):
    require(data[-1]["event"]=="clock_complete","incomplete clock")
    ns, = [x["steps"] for x in data if x["event"]=="clock_ready"]
    rows = []
    for x in data:
        if x["event"] == "clock_prompt":
            require(x["outputs"]==[ref[i] for i in x["inputs"]],"clock prompt mismatch")
        if x["event"] != "clock_regions":
            continue
        r = x["rank_metrics"]
        b = x["batch"]
        require(len(r)==8 and not x["bad_ranks"] and 0 < x["tokens"] <= ns*b*6, "clock mismatch")
        m = {k:mean(v[k] for v in r) for k in r[0]}
        require(m["normal_samples"]>.99 and m["moe_samples"]>.99, "missing AIV samples")
        rows.append(dict(case=x["case"],batch=b,unmarked_us=x["ms"]*1000/ns,
                         **m, min_rank_us=min(v["total"] for v in r),max_rank_us=max(v["total"] for v in r)))
    require(len({(x["case"],x["batch"]) for x in rows})==9,"missing clock regions")
    return rows


def audit_screen(data, ref):
    require(data[-1]["event"]=="screen_complete", "incomplete screen")
    setup, = [x for x in data if x["event"]=="screen_ready"]
    variants = ["auto",*setup["variants"]]
    groups = defaultdict(list)
    outputs = {}
    for x in data:
        if x["event"]=="screen_prompt":
            outputs[x["case"]] = [ref[i] for i in x["inputs"]]
            require(x["outputs"]==outputs[x["case"]],"incorrect stock")
        if x["event"]=="screen_output":
            outputs[x["case"],x["kernel"]] = not x["bad_ranks"] and x["outputs"]==outputs[x["case"]]
        if x["event"]=="screen_decode":
            groups[x["case"],x["batch"],x["kernel"]].append(x)
    rows = []
    cases = ("6K","512K","mixed") if "wire" in variants else (*map(str,LENGTHS[2:]),"mixed")
    states = {(x["case"],x["batch"],x["kernel"]):not x["bad_ranks"]
              for x in data if x["event"]=="screen_index"}
    if "v18" in variants:
        cases = ("6K",*cases)
    for case in cases:
        for b in (2,4,8):
            for name in variants:
                g = groups[case,b,name]
                require([x["rep"] for x in g]==list(range(setup["reps"]+1)), "missing repeats")
                valid = all(not x["bad_ranks"] and x["digest"]==groups[case,b,"auto"][0]["digest"] for x in g)
                ms = mean(x["ms"] for x in g[1:])
                rows.append(dict(case=case,batch=b,kernel=name,packets_match=valid,
                                 index_match=states[case,b,name] if states else "",
                                 output_b8=True if name=="auto" else outputs[case,name],
                                 us_per_step=ms*1000/setup["steps"],
                                 throughput=1000*sum(x["tokens"] for x in g[1:])/sum(x["ms"] for x in g[1:])))
    return rows


def audit_single(reference, data, ref):
    from statistics import median
    def take(rows, original):
        require(rows[-1]["event"]=="scale_complete", "single incomplete")
        header, = [x for x in rows if x["event"]=="scale_ready"]
        require(header["reference"]==original and header["steps"]==24 and header["reps"]==7,
                "incompatible B1 control")
        values = defaultdict(list)
        for x in rows:
            if x["event"]=="scale_install":
                key = x["inputs"][0]
            if x.get("batch")!=1 or x.get("case")=="mixed":
                continue
            if x["event"]=="scale_request":
                require(x["output"]==[ref[key]] and x["hits"]==[int(x["case"])-128] and
                        not x["bad_ranks"],"wrong single output")
            if x["event"]=="scale_replay" and x["rep"]:
                require(x["plan"]=="auto" and not x["bad_ranks"],"wrong single plan")
                values[x["case"]].append(x)
        return values
    groups = take(reference,True),take(data,False)
    result = []
    for n in LENGTHS:
        a,b = (m[str(n)] for m in groups)
        require(len(a)==len(b)==14 and len({(x["tokens"],x["digest"]) for x in a+b})==1,
                "B1 packet or count mismatch")
        old,new = ([x["ms"]/x["tokens"] for x in rows] for rows in (a,b))
        result.append(dict(length=n,stock_mean=mean(old),tuned_mean=mean(new),
                           mean_gain=1-mean(new)/mean(old),stock_median=median(old),
                           tuned_median=median(new),median_gain=1-median(new)/median(old),
                           stock_p95=p95(old),tuned_p95=p95(new)))
    return result


def audit_probe(data):
    out = []
    for x in data:
        if x["event"]!="scale_numerics":
            continue
        require(len(x["layers"])==40, "missing numeric probes")
        for i,values in enumerate(x["layers"]):
            row = dict(case=x["case"],layer=i,**dict(zip(x["columns"],values,strict=True)))
            require(not row["wire_route_changed"] and not row["wire_different_fraction"],
                    "paired wire changed the result")
            out.append(row)
    require(len(out)==120 and {x["case"] for x in out}=={"same","overlap","independent"},
            "missing layer probes")
    return out


def check_request(x):
    """Rebuild per-slot quartiles from the accepted count of each host packet."""
    b,limit = x["batch"],x["limit"]
    require(all(len(x[k])==b for k in ("first","kept","quartiles","tpot")),
            "missing slot timing")
    stamps = x["stamps"]
    require(stamps and max(x["first"])<=stamps[0] and stamps[-1]<=x["end"] and
            all(t<=u for t,u in zip(stamps,stamps[1:])), "invalid packet times")
    for j,counts in enumerate(x["kept"]):
        require(len(counts)==len(stamps) and all(1<=c<=6 for c in counts), "invalid accepted counts")
        total, marks = 1, []
        for c,stamp in zip(counts,stamps):
            total += c
            while len(marks)<4 and total>=limit*(len(marks)+1)//4:
                marks.append(stamp)
        require(len(marks)==4 and marks==x["quartiles"][j] and
                isclose((marks[-1]-x["first"][j])/(limit-1),x["tpot"][j]),
                "inconsistent request milestones")


def delivery(x, slot):
    """Ignore rounds after this slot has drained and clip its final packet."""
    remaining = x["limit"]-1
    packets,kept = [],[]
    for ts,count in zip(x["stamps"],x["kept"][slot],strict=True):
        require(1<=count<=6, "invalid packet")
        if remaining:
            kept.append(count)
            packets.append((ts,min(remaining,count)))
            remaining -= packets[-1][1]
    require(remaining==0 and packets[-1][0]==x["quartiles"][slot][-1],"truncated timeline")
    return dict(ttft_ms=x["first"][slot],packets=packets,kept=kept,draft_width=5)


def audit_scale(data, ref, previous, *, check_only=False):
    require(data[-1]["event"]=="scale_complete", "incomplete comparison")
    setup, = [x for x in data if x["event"]=="scale_ready"]
    short = setup.get("output_limit",64)
    require(short in (64,1024), "unsupported short output")
    reps,steps = setup["reps"],setup["steps"]
    installed, packets, outputs = {}, {}, {}
    cases = defaultdict(list)
    real = defaultdict(list)
    timeline = []
    long = {("524288",8)} | {("mixed",b) for b in (1,2,4,8)}
    require(setup.get("check_only",False)==check_only and
            not setup["reference"] and setup["kernel"]=="flow_wire" and
            setup["batch_long_index"]=="v19" and setup["batch_index_min_tokens"]==65536 and
            (reps,steps)==((3 if check_only else 7),24), "unexpected scale configuration")
    if check_only:
        long = set()
    warm = set()
    case = None
    for x in data:
        kind = x["event"]
        if kind=="scale_install":
            case = x["case"]
            is_long = x["long"]
            require(x["lengths"]==SCENES[case,8] and
                    installed.setdefault(case,x["inputs"])==x["inputs"] and len(x["inputs"])==8,
                    "inconsistent installed profiles")
        if kind not in ("scale_request","scale_replay"):
            continue
        c,b,rep,a = x["case"],x["batch"],x["rep"],x["arm"]
        require(c==case and not x["bad_ranks"] and a in ARMS and b in (1,2,4,8),
                "wrong case, arm or failed rank")
        lengths = SCENES[c,8][:b]
        baseline = "both_lanes_" + "_".join("v13" if n<=16384 else "v11" for n in lengths)
        require(x["plan"]==(baseline if a=="stock" and b>1 else "auto"), "wrong replay plan")
        expected = [ref[i] for i in installed[c][:b]]
        if kind=="scale_replay":
            require(not is_long and (c,b) in SCENES and len(x["intervals"])==steps and
                    packets.setdefault((c,b),(x["digest"],x["tokens"]))==(x["digest"],x["tokens"]),
                    "changed speculative packets")
            stage = dict(case=c,rows=[dict(length=n,hits=n-128,input_digest=i)
                         for n,i in zip(lengths,installed[c])],errors=0,bad_states=0,bad_ranks=0)
            report = metrics(stage,dict(x,steps=steps))
            order = len(cases[c,b,rep])
            require(order==x["order"] and a==ARMS[order if rep%2 or not rep else 1-order],
                    "invalid pair order")
            cases[c,b,rep].append(dict(report,rep=rep-1,order=order))
            continue
        limit = x["limit"]
        require(x["phase"]==("measure" if rep else "warmup") and
                (not rep or is_long==(limit==32768)), "wrong request stage")
        check_request(x)
        require(x["hits"]==[n-128 for n in lengths] and min(h/n for n,h in zip(lengths,x["hits"]))>=.95
                and x[f"first{short}"]==expected and x["output"]==outputs.setdefault((c,b,limit),x["output"])
                and len(x["output"])==b, "outputs or hits differ")
        if limit==32768:
            require((c,b) in long and (c!="mixed" or x["output"]==previous[b]), "incorrect long sequence")
        else:
            require(limit==short and x["output"]==expected and (c,b) in SCENES, "incorrect short sequence")
        if rep:
            real[c,b,limit,a].append(x)
        else:
            require(b==8 and (c,a,is_long) not in warm,"duplicate or incomplete warmup")
            warm.add((c,a,is_long))
        require(len(x["stamps"])==x["rounds"] and
                [p[1] for p in x["prefill"] if p[0]=="begin"]==list(reversed(range(b))) and
                [p[2] for p in x["prefill"] if p[0]=="chunk"]==[128]*b, "prefill or packet count")
        for j,n in enumerate(lengths):
            t = {p[0]:p[3] for p in x["prefill"] if p[1]==j}
            require(x["begin"]<=t["begin"]<=t["ready"]<=x["first"][j]<x["quartiles"][j][-1]<=x["end"],
                    "invalid timeline")
            timeline.append(dict(case=c,batch=b,limit=limit,arm=a,rep=rep,phase=x["phase"],slot=j,
                length=n,hits=n-128,begin_ms=x["begin"],prefill_ms=t["begin"],ready_ms=t["ready"],
                first_ms=x["first"][j],**{f"q{k}_ms":v for k,v in enumerate(x["quartiles"][j],1)},
                end_ms=x["end"],ttft_ms=x["first"][j]-x["begin"],tpot_ms=x["tpot"][j],
                **delivery_metrics([delivery(x,j)])))
    expected_warm = {(c,a,False) for c,b in SCENES for a in ARMS} | {
        (c,a,True) for c,b in long for a in ARMS}
    require(warm==expected_warm and len(cases)==len(SCENES)*(reps+1), "incomplete comparison")
    summary = []
    for c,b in SCENES:
        pairs = []
        for i in range(reps+1):
            pair = cases[c,b,i]
            require(len(pair)==2, "missing pair")
            if i:
                pairs.append(pair if i%2 else pair[::-1])
        g = screen(pairs,True)
        require("gain" in g,str(g))
        summary.append(dict(case=c,batch=b,stock_ms=g["baseline_ms"],tuned_ms=g["candidate_ms"],
                            stock_tps=b*1000/g["baseline_ms"],tuned_tps=b*1000/g["candidate_ms"],
                            tps_gain=1/(1-g["gain"])-1, tpot_gain=g["gain"],ci_low=g["paired_ci95"][0],
                            ci_high=g["paired_ci95"][1],p95_growth=g["p95_growth"],
                            screen_passed=g["passed"],rejections=" ".join(g["rejections"])))
    requests = []
    for (c,b,limit,a),g in real.items():
        require([x["rep"] for x in g]==([1] if limit==32768 else [1,2,3]), "missing request")
        rows = [x for x in timeline if (x["case"],x["batch"],x["limit"],x["arm"])==(c,b,limit,a)
                and x["rep"]]
        gaps = [t-s for x in g for s,t in zip([x["first"][0]]+x["stamps"],x["stamps"])]
        requests.append(dict(case=c,batch=b,limit=limit,arm=a,ttft_ms=mean(x["ttft_ms"] for x in rows),
                        tpot_ms=mean(x["tpot_ms"] for x in rows),e2e_tps=b*limit*1000/mean(
                            x["end"]-x["begin"] for x in g), decode_tps=b*(limit-1)*1000/mean(
                            x["stamps"][-1]-x["first"][0] for x in g),
                        rounds=mean(x["rounds"] for x in g),p95_gap_ms=p95(gaps),max_gap_ms=max(gaps),
                        **delivery_metrics(delivery(x,j) for x in g for j in range(b))))
    require(len(real)==2*(len(SCENES)+len(long)),"incomplete service matrix")
    return summary,requests,timeline


def audit_compatibility(data, check, ref, previous):
    """Check the new factory in another process against the archived full run."""
    def fingerprint(records):
        result = {}
        for x in records:
            if x["event"]=="scale_install" and not x["long"]:
                result["install",x["case"]] = x["inputs"]
            if x["event"]=="scale_replay":
                result["replay",x["case"],x["batch"]] = (x["digest"],x["tokens"])
            if x["event"]=="scale_request" and x["limit"] in (64,1024):
                result["output",x["case"],x["batch"]] = x["output"]
        return result

    summary,_,_ = audit_scale(check,ref,previous,check_only=True)
    require(fingerprint(check)==fingerprint(data),"factory changed inputs, packets or outputs")
    audit_probe(check)
    return summary


def audit_candidate_single(data, original, ref):
    """Long B1 opt-in. Check paired packets against the independent stock process."""
    short = data[0].get("output_limit",64)
    require(short in (64,1024), "unsupported B1 output")
    setup = data[0]
    require(data[-1]["event"]=="scale_complete" and setup.get("singles_only") and
            not setup["reference"] and setup["reps"]==7 and setup["steps"]==24,
            "missing single-candidate measurements")
    gold = {}
    packets = {}
    for t in original:
        if t["event"]=="scale_install":
            gold[t["case"]] = t["inputs"]
        if t["event"]=="scale_replay":
            packets[t["case"]] = (t["digest"],t["tokens"])
    trials = defaultdict(list)
    real = defaultdict(list)
    outputs = {}
    warm = set()
    case = None
    for x in data:
        if x["event"]=="scale_install":
            case,is_long = x["case"],x["long"]
            require(gold[case]==x["inputs"] and SCENES[case,8]==x["lengths"],"single inputs")
            continue
        if x["event"] not in ("scale_request","scale_replay"):
            continue
        b,arm,rep = x["batch"],x["arm"],x["rep"]
        plan = ("v14" if int(case)<=16384 else "v11") if arm=="stock" and b==1 else "auto"
        require(arm in ARMS and x["case"]==case and x["plan"]==plan and not x["bad_ranks"],
                "invalid single plan or rank")
        if x["event"]=="scale_replay":
            order = len(trials[case,rep])
            require(b==1 and not is_long and (x["digest"],x["tokens"])==packets[case] and
                    x["order"]==order and arm==ARMS[1-order if rep and rep%2==0 else order] and
                    len(x["intervals"])==24, "single packet or order changed")
            row = dict(length=int(case),hits=int(case)-128,input_digest=gold[case][0])
            m = metrics(dict(case=case,rows=[row],errors=0,bad_states=0,bad_ranks=0),dict(x,steps=24))
            trials[case,rep].append(dict(m,rep=rep-1,order=order))
            continue
        check_request(x)
        require(x["hits"]==[int(case)-128]*b and x[f"first{short}"]==[ref[t] for t in gold[case][:b]]
                and x["output"]==outputs.setdefault((case,b,x["limit"]),x["output"]),
                "single prefix or output differs")
        if not rep:
            require(b==8 and x["limit"]==short and x["output"]==x[f"first{short}"],"bad warmup")
            warm.add((case,is_long,arm))
            continue
        require(b==1 and x["limit"]==(32768 if is_long else short) and
                (is_long or x["output"]==x[f"first{short}"]), "bad single length")
        real[case,x["limit"],arm].append(x)
    require(len(warm)==16 and len(trials)==48 and len(real)==16,"incomplete single sweep")
    summary = []
    for n in LENGTHS:
        c = str(n)
        pairs = []
        for r in range(8):
            pair = trials[c,r]
            require(len(pair)==2,"single missing pair")
            if r:
                pairs.append(pair if r%2 else pair[::-1])
        g = screen(pairs,True)
        require("gain" in g,str(g))
        row = dict(length=n,plan="v14" if n<=16384 else "v19",
                   stock_ms=g["baseline_ms"],candidate_ms=g["candidate_ms"],
                   gain=g["gain"],ci_low=g["paired_ci95"][0],ci_high=g["paired_ci95"][1],
                   p95_growth=g["p95_growth"],passed=g["passed"])
        for limit in (short,32768):
            if limit==32768 and n<262144:
                continue
            for arm in ARMS:
                runs = real[c,limit,arm]
                require([t["rep"] for t in runs]==([1,2,3] if limit==short else [1]), "single missing request")
                row[f"{arm}_{limit}_tpot_ms"] = mean(t["tpot"][0] for t in runs)
                row[f"{arm}_{limit}_ttft_ms"] = mean(t["first"][0]-t["begin"] for t in runs)
                dist = delivery_metrics(delivery(x,0) for x in runs)
                for key in ("itl_ms","decode_rounds","tokens_per_round","itl_p50_ms","itl_p95_ms","itl_p99_ms","amortized_itl_p95_ms",
                            "packet_gap_p95_ms","acceptance","raw_acceptance","emitted_per_packet"):
                    row[f"{arm}_{limit}_{key}"] = dist[key]
        summary.append(row)
    fields = dict.fromkeys(summary[-1])
    return [dict(fields,**row) for row in summary]


def compare_delivery(events, experiment):
    """Decompose measured inter-token delay into packet spacing and effective output."""
    runs = defaultdict(lambda: defaultdict(dict))
    for x in events:
        if x["event"]=="scale_request" and x["phase"]=="measure":
            arms = runs[x["case"],x["batch"],x["limit"]][x["rep"]]
            require(x["arm"] not in arms,"duplicate service run")
            arms[x["arm"]] = x
    rows = []
    for (case,batch,limit),pairs in runs.items():
        require(all(set(p)==set(ARMS) for p in pairs.values()),"unpaired request")
        equal = sum(p["stock"]["kept"]==p["tuned"]["kept"] for p in pairs.values())
        result = dict(experiment=experiment,case=case,batch=batch,limit=limit,
                      pairs=len(pairs),same_schedule=equal)
        counts = {}
        for arm in ARMS:
            obs = [p[arm] for p in pairs.values()]
            trials = [[delivery(x,j) for j in range(batch)] for x in obs]
            metrics = delivery_metrics(slot for trial in trials for slot in trial)
            require(metrics["itl_samples"]==len(pairs)*batch*(limit-1),"missing intervals")
            # Completed slots stay in the fixed graph until the last slot drains.
            # Count wasted slot-rounds separately from the observed wall-clock tail.
            idle = 0
            spread_rounds, spread_ms = [], []
            for x,trial in zip(obs,trials,strict=True):
                rounds = [len(slot["packets"]) for slot in trial]
                require(max(rounds)==x["rounds"]==len(x["stamps"]), "invalid final round")
                last = [slot["packets"][-1][0] for slot in trial]
                idle += sum(max(rounds)-r for r in rounds)
                spread_rounds.append(max(rounds)-min(rounds))
                spread_ms.append(max(last)-min(last))
            metrics.update(drained_slot_rounds=idle,mean_finish_spread_rounds=mean(spread_rounds),
                           mean_finish_spread_ms=mean(spread_ms))
            counts[arm] = metrics
            result.update({arm+"_"+k:v for k,v in metrics.items()})
        old,new = counts["stock"],counts["tuned"]
        gap = new["packet_gap_mean_ms"]/old["packet_gap_mean_ms"]
        itl = new["itl_ms"]/old["itl_ms"]
        output = new["tokens_per_round"]/old["tokens_per_round"]
        tpot = new["itl_mean_ms"]/old["itl_mean_ms"]  # legacy per-token arrival mean
        require(isclose(itl/output,tpot,rel_tol=1e-9),"interval decomposition mismatch")
        result.update(packet_gap_ratio=gap,output_ratio=output,itl_ratio=itl,tpot_ratio=tpot,
                      acceptance_delta=new["acceptance"]-old["acceptance"])
        rows.append(result)
    return rows


if __name__=="__main__":
    ref,previous = references()
    write("scale-profile",audit_profile(events("scale-profile"),ref))
    for name in ("scale-screen","scale-select","scale-rows"):
        write(name,audit_screen(events(name),ref))
    for stage in ("scale-select","scale-rows","scale"):
        write(stage+"-probe",audit_probe(events(stage)))
    write("scale-single",audit_single(events("scale-reference"),events("scale"),ref))
    for name,rows in zip(("scale","scale-requests","scale-timeline"),audit_scale(events("scale"),ref,previous)):
        write(name,rows)
    if (ROOT/"ds41-scale-check.jsonl.gz").exists():
        check = events("scale-check")
        write("scale-check",audit_compatibility(events("scale"),check,ref,previous))
        write("scale-check-requests",audit_scale(check,ref,previous,check_only=True)[1])
    if (ROOT/"ds41-scale-b1.jsonl.gz").exists():
        write("scale-b1",audit_candidate_single(events("scale-b1"),events("scale-reference"),ref))
    write("scale-itl",[r for name in ("scale","scale-check","scale-b1")
                       for r in compare_delivery(events(name),name)])
    print("Verified TP8 prompts, clocks, packets, service outputs and timelines.")
