"""Audit resident DS41 experiments with HybridRSI, including fixed 32K output."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

from check_page_replays import MIXED, metrics, require, screen

HERE = Path(__file__).resolve().parent
CASES = {"short": [6144]*8, "long": [524288]*8, "mixed": MIXED}


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]


def audit(events, reference):
    """Screen only alternating within-layout plans. Layouts are sequential."""
    short = next(r for r in events if r["event"]=="pool_setup").get("output_limit",64)
    require(short in (64,1024), "unsupported pool reference length")
    sizes = {r["tokens"] for x in reference if x.get("phase")=="reference" for r in x["rows"]}
    require(sizes == {short}, "timeline and pool output lengths differ")
    known = {r["input_digest"]:r["output_digest"] for e in reference
             if e.get("phase")=="reference" and e["plan"]=="tp8" for r in e["rows"]}
    require(len(known)==48, "incomplete independent TP8 reference")
    require(events[-1]["event"]=="pool_complete", "incomplete job")
    setup, = [e for e in events if e["event"]=="pool_setup"]
    require(setup["reps"]>=3 and setup["mixed"]==MIXED, "unexpected experiment")
    n = setup["reps"]
    kinds = ("pool","demand","keys") if setup["option"]!="repeat" else ("demand","pool")
    require([r["kind"] for r in events if r["event"]=="pool_alloc"]==list(kinds),
            "unexpected layout sequence")
    require(any(e["event"]=="pool_boundary" and e["kv"]["physical_pages"]==200
                and e["bad_ranks"]==0 for e in events), "1M boundary not verified")
    installs, runs, targets, packets, ready = {}, defaultdict(list), {}, {}, set()
    long = []
    for e in events:
        tag = e["event"]
        require(not e.get("bad_ranks"),"rank mismatch")
        if tag not in ("pool_ready","pool_install","pool_replay","pool_request"):
            continue
        k = e["kind"]
        reserved = {"demand":None,"pool":298,"keys":550}[k]
        for stat in ("kv","before","after"):
            if stat in e:
                kv = e[stat]
                require(kv["pool_pages"]==reserved and kv["virtual_bytes"]==25*(1<<30)
                        and kv["physical_pages"]+kv["aliases"]==kv["mapped_pages"]
                        and kv["reserved_bytes"]==kv["page_bytes"]*(kv["physical_pages"]+kv["free_pages"]),
                        "KV accounting error")
                if reserved:
                    require(kv["alloc_calls"]==reserved and not kv["free_calls"]
                            and kv["reserved_bytes"]==reserved*(16<<20), "post-start allocation")
        if tag=="pool_ready":
            continue
        key = k,e["case"]
        if tag=="pool_install":
            require(key not in installs and e["lengths"]==CASES[key[1]],"invalid workload")
            installs[key] = e
            continue
        b = e["batch"]
        ns = CASES[key[1]][:b]
        hashes = installs[key]["inputs"][:b]
        if tag=="pool_replay":
            require(key in ready and len(e["intervals"])==setup["steps"] and
                    isclose(e["ms"],sum(e["intervals"]),abs_tol=1e-4), "unaccounted packet time")
            value = e["digest"], e["tokens"]
            require(packets.setdefault((key[1],b),value)==value, "changed packet stream")
            runs[key+(b,)].append(e)
            continue
        require(e[f"first{short}"]==[known[h] for h in hashes] and
                e["hits"]==[x-128 for x in ns] and min((x-128)/x for x in ns)>=.95,
                "independent fixed-length or prefix mismatch")
        if e["phase"]=="warmup":
            require(e["tokens"]==short and e["output"]==e[f"first{short}"],"warmup length")
            if b==8:
                ready.add(key)
            continue
        require(key in ready and key[1]=="mixed" and e["tokens"]==32768 and
                len(e["output"])==len(e["quartiles"])==b and
                e["output"]==targets.setdefault(b,e["output"]), "changed 32K output")
        times = [(q[-1]-t)/32767 for q,t in zip(e["quartiles"],e["first"])]
        tps = b*32768*1000/(e["end"]-e["begin"])
        require(times==e["tpot"] and isclose(tps,e["throughput"]) and
                all(t<=e["end"] for t in e["first"]) and
                all(pos>=1024+length+32767 for pos,length in zip(e["last_pos"],ns)),
                "invalid output timing or advancement")
        before, after = e["before"],e["after"]
        changes = e["changes"]
        hot = [t for t in changes if t[0]]
        maps = sum(t[2] for t in changes)
        require(maps==after["maps"]-before["maps"], "unreported page mapping")
        long.append(dict(kind=k,batch=b,window=e["window"],plan=e["plan"],tpot=mean(times),
                         slowest=max(times),ttft_ms=mean(e["first"])-e["begin"],tps=tps,
                         decode_tps=b*32767*1000/(max(q[-1] for q in e["quartiles"])-min(e["first"])),
                         packet_p95=e["packet_ms"][1],packet_max=e["packet_ms"][-1],
                         rounds=e["n_packets"],eos=sum(e["eos"]),
                         mapped_mib=after["physical_bytes"]//(1<<20),maps=maps,
                         maps_in_decode=sum(t[2] for t in hot),map_batches_in_decode=len(hot),
                         allocations=after["alloc_calls"]-before["alloc_calls"],
                         alloc_ms=after["alloc_ms"]-before["alloc_ms"],
                         map_ms=after["map_ms"]-before["map_ms"]))
    if setup["option"]!="short":
        require([(x["kind"],x["batch"],x["window"]) for x in long]==[
            (k,b,w) for k in kinds for b in setup["batches"] if k!="keys" or b==8
            for w in ([0,2048] if b==8 and k!="keys" else [0])], "missing long experiment")
    comparisons = []
    for k in kinds:
        for case, lengths in CASES.items():
            installed = installs[k,case]
            for b in (1,2,4,8):
                seq = runs[k,case,b]
                require(len(seq)==(n+1)*2 and [s["phase"] for s in seq[:2]]==["warmup"]*2,
                        "missing paired measurements")
                trial = dict(case=case,errors=0,bad_ranks=0,bad_states=0,
                             rows=[dict(length=x,hits=x-128,input_digest=h)
                                   for x,h in zip(lengths[:b],installed["inputs"])])
                pairs = []
                for i in range(n):
                    a,c = seq[2+2*i:4+2*i]
                    require([a["path"],c["path"]]==["base","tuned"][::1 if i%2==0 else -1]
                            and a["rep"]==c["rep"]==i+1 and a["end"]<=c["begin"]
                            and a["phase"]==c["phase"]=="measure", "not alternating")
                    pair = [dict(metrics(trial,dict(t,steps=setup["steps"])),rep=i,order=j)
                            for j,t in enumerate((a,c))]
                    pairs.append(pair[::1 if i%2==0 else -1])
                gate = screen(pairs,True)
                values = [[p[j]["results"][0]["tpot_ms"] for p in pairs] for j in range(2)]
                a,c = map(mean,values)
                comparisons.append(dict(kind=k,case=case,batch=b,base=a,tuned=c,
                                        base_median=median(values[0]),tuned_median=median(values[1]),
                                        gain=1-c/a,screen=gate["passed"],
                                        mapped_mib=installed["kv"]["physical_bytes"]//(1<<20),
                                        install_ms=installed["end"]-installed["begin"]))
    return comparisons,long


def service_audit(service, first, reference):
    require(service[-1]["event"]=="service_closed", "service did not close")
    by_tag = defaultdict(list)
    for e in service:
        require(not e.get("bad_ranks"),"service packet mismatch")
        by_tag[e["event"]].append(e)
    ready, = by_tag["service_ready"]
    require(ready["capacity"]==1<<20 and ready["mixed"]==MIXED and
            ready["kv"]["physical_pages"]==8 and ready["kv"]["free_pages"]==290,
            "different service budget")
    rejected, = by_tag["service_rejected"]
    require(rejected["requested"]>rejected["available"] and not rejected["mapped"]
            and not rejected["held"],"low-memory guard failed")
    boundary, = by_tag["service_boundary"]
    require(boundary["synthetic"] and boundary["position"]+6*boundary["packets"]==(1<<20)-8,
            "wrong address boundary")
    final = service[-1]["kv"]
    require(final["alloc_calls"]==final["free_calls"]==298 and
            final["virtual_bytes"]==final["reserved_bytes"]==0,"reservation leaked")
    ref = {r["input_digest"]:r["output_digest"] for e in reference
           if e.get("phase")=="reference" for r in e["rows"]}
    pin, = by_tag["service_pin"]
    require(pin["outputs"]==[ref[h] for h in pin["inputs"]]
            and pin["hits"]==[524288-128]*8 and pin["kv"]["aliases"]==700,
            "replication mismatch")
    mixed, = by_tag["service_mixed"]
    control, = by_tag["service_long"]
    results = []
    for b in (2,4,8):
        dispatch, = [x for x in by_tag["service_dispatch"] if x["batch"]==b]
        hashes = mixed["inputs"][:b]
        require(dispatch["outputs"]==[ref[h] for h in hashes] and
                dispatch["hits"]==[n-128 for n in MIXED[:b]] and
                dispatch["graph"]=="lanes_"+"_".join("v13" if n<=16384 else "v11"
                                                     for n in MIXED[:b]),"dispatch mismatch")
        previous = next(x for x in first if x["event"]=="pool_replay" and
                        x["case"]=="mixed" and x["batch"]==b)
        trial = dict(case="mixed",errors=0,bad_ranks=0,bad_states=0,
                     rows=[dict(length=x,hits=x-128,input_digest=h) for x,h in zip(MIXED,hashes)])
        for other in ("both","both_v11"):
            seq = [x for x in by_tag["service_replay"] if x["batch"]==b and x["baseline"]==other]
            require(len(seq)==2*(1+ready["repeats"]) and
                    all(x["tokens"]==previous["tokens"] and x["digest"]==previous["digest"]
                        and len(x["intervals"])==ready["steps"] for x in seq), "packet drift")
            pairs = []
            for i in range(ready["repeats"]):
                a,c = seq[2+2*i:4+2*i]
                require(a["end"]<=c["begin"] and a["rep"]==c["rep"]==i+1 and
                        [a["plan"],c["plan"]]==[other,"auto"][::1 if not i%2 else -1],
                        "service order drift")
                pair = [dict(metrics(trial,dict(t,steps=ready["steps"])),rep=i,order=j)
                        for j,t in enumerate((a,c))]
                pairs.append(pair[::1 if i%2==0 else -1])
            gate = screen(pairs,True)
            a,c = [mean(p[j]["results"][0]["tpot_ms"] for p in pairs) for j in range(2)]
            results.append(dict(batch=b,baseline=other,ms=a,automatic=c,gain=1-c/a,
                                screen=gate["passed"]))
    tuned = next(x for x in first if x["event"]=="pool_request" and x["kind"]=="pool"
                 and x["batch"]==8 and x["tokens"]==32768 and not x["window"])
    require(tuned["output"]==control["outputs"] and tuned["hits"]==control["hits"]
            and tuned["n_packets"]==control["rounds"], "32K control mismatch")
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--service",type=Path)
    args = parser.parse_args()
    events, reference = read(args.trace),read(HERE/"ds41-timeline.jsonl.gz")
    data = list(audit(events,reference))
    if args.service:
        data.append(service_audit(read(args.service),events,reference))
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix,rows in zip(("replays","long","service"),data):
        if rows:
            with (args.output/f"ds41-pool-{suffix}.csv").open("w",newline="",encoding="utf8") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(suffix,len(rows))
