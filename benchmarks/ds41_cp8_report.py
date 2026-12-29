"""Recompute CP8 admission, trajectory, timing and device evidence offline."""
import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path

import numpy as np
from hybridinfer.experiments.benchmark_lengths import repeat_reference
from hybridinfer.models.ds41 import digest

if __package__:
    from .ds41_cold_report import (BASE, LENGTHS, GOLD, check_kernel, require,
                                   delivery, stats, screen)
else:
    from ds41_cold_report import (BASE, LENGTHS, GOLD, check_kernel, require,
                                  delivery, stats, screen)

LAYERS=(2,8,14,20,24,28,32,36)
PRODUCERS={"shared":(), "l2":(2,), "l8":(8,), "l14":(14,), "l20":(20,), "all":LAYERS[:4]}


def stage(root, row):
    n,arm,tag=row["length"],row["mode"],row["tag"]
    paths=row["paths"]
    times=[]
    for rank in range(8):
        with np.load(root/f"cp-{n}-{arm}-{tag}-{rank}.npz",allow_pickle=False) as d:
            a,b,x=d["baseline"],d["candidate"],d["exchange"]
        require(a.shape==b.shape==(16,8,64,4) and x.shape==(16,8,64),"incomplete clocks")
        y=np.concatenate([b[:,:,:,:3],x[:,:,:,None],b[:,:,:,3:]],axis=3)
        require((np.diff(a,axis=-1)>=0).all() and (np.diff(y,axis=-1)>=0).all(),
                "non-monotonic producer clocks")
        # Rank-local AIV finish times only. The AIC projections run in parallel.
        t0=np.diff(a.max(axis=2),axis=-1)/1000
        t1=np.diff(y.max(axis=2),axis=-1)/1000
        times.append(np.concatenate([t0,t1],axis=-1))
    values=np.stack(times)
    out=[]
    for i,layer in enumerate(LAYERS):
        x=values[:,:,i]
        a=x[:,:,:3].sum(axis=2)
        b=x[:,:,3:].sum(axis=2)
        out.append(dict(length=n,arm=arm,tag=tag,layer=layer,path=paths[i],
                        **dict(zip(("base_prepare","base_score","base_select","prepare","score",
                                    "exchange","select"),x.mean(axis=(0,1)).tolist())),
                        baseline_us=float(a.mean()),candidate_us=float(b.mean()),
                        slowest_baseline_us=float(a.max(axis=0).mean()),
                        slowest_candidate_us=float(b.max(axis=0).mean())))
    return out


def check_shadow(r):
    n=r["length"]
    pos=BASE+n-128+(93 if r["tag"]=="zh" else 128)
    path=[2 if l in PRODUCERS[r["mode"]] and pos>=132096 else
          1 if l>=24 and pos>=65536 else 0 for l in LAYERS]
    counts=[sum((pos+i+1)//ratio for i in range(6)) for ratio in (2,2,2,1)]
    require(r["ok"] and r["position"]==pos and r["paths"]==path and not r["path_error"],
            "wrong trigger, graph or position")
    require(r.get("tail_differences",0)==0 and r["different"]==[0]*12 and r["source_errors"]==[0]*4 and r["rank_consensus"]
            and r["source_counts"]==counts and r["consumer_codes"]>0 and not r["clock_error"],
            "bad shadow coverage or disagreement")


def paired(rows,n,tag):
    other="all" if tag=="matrix" else tag
    names=("shared",other)
    controls=[x for x in rows if x["event"]=="prefix" and x["length"]==n]
    require(controls and all(x["reference"]==GOLD and x["prompt"]==controls[0]["prompt"]
                             and x["prefix_pos"]==BASE+n-128 for x in controls),"prefix identity")
    trials=[x for x in rows if x["event"]=="trial" and x["length"]==n
            and x["mode"]=="shared" and x["suffix"]==128]
    require(trials and all(x["output_digest"]==GOLD for x in trials),"missing reference")
    original=trials[0]["speculative_decoding"]["rounds"]
    samples=defaultdict(list)
    arms=defaultdict(list)
    for r in rows:
        if r["event"]!="request" or r["length"]!=n or r["group"]!=tag:
            continue
        delivery(r,n)
        require(r["mode"] in names and r["output_digest"]==GOLD,"bad arm or output")
        require(r["phase"]==("measure" if r["rep"] else "warmup"),"warmup included")
        require(isclose(r["hit_rate"],(n-128)/n) and r["hit_rate"]>=.95,"wrong prefix hit")
        require(r["trajectory"] and r["speculative_decoding"]["rounds"]==original,
                "acceptance or cursor changed")
        arms[r["rep"]].append(r["mode"])
        samples[r["mode"]].append(r)
    for mode in names:
        require([r["rep"] for r in samples[mode]]==list(range(9)),"incomplete pair series")
    for rep in range(9):
        require(tuple(arms[rep])==(names[::-1] if rep in (2,3,6,7) else names),"bad AB/BA order")
    gate=screen(samples,arms,n,controls[0],*names)
    metrics=[stats(samples[k][1:],n) for k in names]
    return dict(length=n,group=tag,metrics=metrics,decision=gate)


def audit(root):
    rows=[json.loads(s) for s in (root/"results.jsonl").read_text("utf8").splitlines()]
    h=rows[0]
    require(h["event"]=="loaded" and h["ranks"]==8 and h["graphs"]==2 and h["capacity"]==526848
            and h["tokens"]==1024 and h["history_gate"]==132096 and h["gather_gate"]==65536,
            "invalid header")
    check_kernel(dict(h["audit"],verified_ranks=h["ranks"]))
    require(rows[-1]["event"]=="finished" and rows[-1]["ok"] and
            all(x.get("ok",True) for x in rows),"failed/partial run")
    shadows=[r for r in rows if r["event"]=="shadow"]
    expected={(524288,"l2","pilot"),(524288,"l20","pilot"),(524288,"shared","aa"),
              (524288,"all","zh")}|{(n,"all","matrix") for n in LENGTHS}
    require(len(shadows)==len(expected) and
            {(r["length"],r["mode"],r["tag"]) for r in shadows}==expected,"missing shadow")
    for r in shadows:
        check_shadow(r)
    pairs=[paired(rows,524288,t) for t in ("l2","l20")]+[paired(rows,n,"matrix") for n in LENGTHS]
    require(sum(r["event"]=="request" for r in rows)==144,"request count")
    require(sum(r["event"]=="group_done" for r in rows)==len(pairs),"missing group gate")
    for n in LENGTHS:
        found=defaultdict(dict)
        for x in rows:
            if x["event"]!="trial" or x["length"]!=n:
                continue
            delivery(x,n)
            key=(x["suffix"],x["prompt"])
            stamp=(x["output_digest"],x["speculative_decoding"]["rounds"])
            require(all(v==stamp for v in found[key].values()),"probe or predecessor mismatch")
            found[key][(x["mode"],x["tag"])]=stamp
        require(len(found)==3 and {k[0] for k in found}=={128,119,93},"probe coverage")
        for (size,_),items in found.items():
            tags={128:["control","aa"],119:["en"],93:["zh_after_en","zh_after_zh"]}[size]
            require(all(("shared",t) in items for t in tags),"missing shared trial")
            require(all(("all",t) in items for t in (["candidate"] if size==128 else tags)),
                    "missing CP8 trial")
    return dict(header=h,pairs=pairs,shadows=shadows,
                clocks=[x for s in shadows for x in stage(root,s)])


def long_delivery(x):
    """Independent cursor and denominator audit of the optional 32K pair."""
    spec=x["speculative_decoding"]
    trace=spec["rounds"]
    packets=x["packets"]
    n=x["length"]
    count=x["tokens"]
    require(n==262144 and count==32768 and x["hits"]==n-128,"wrong long request")
    require(x["ok"] and x["match"]["ok"] and x["first_difference"] is None and
            x["output_digest"]==digest(repeat_reference(count)),"wrong long output")
    require(len(packets)==len(trace)+1 and packets[0][1]==1,"missing deliveries")
    pos=n+BASE
    left=count-1
    accepted=0
    for j,(cursor,a,k) in enumerate(trace,1):
        require(cursor==pos and 0<=a<=5 and 0<k==min(left,a+1),"long trace mismatch")
        require(packets[j][1]==k and packets[j][0]>=packets[j-1][0],"bad delivery timestamp")
        pos+=a+1
        accepted+=a
        left-=k
    span=packets[-1][0]-packets[0][0]
    nrounds=len(trace)
    require(not left and nrounds==x["decode_rounds"] and not x["itl_estimated"] and
            spec["accepted_tokens"]==accepted and spec["draft_tokens"]==5*nrounds,
            "incorrect long yield")
    require(span>0 and isclose(span/(count-1),x["tpot_ms"]) and
            isclose(span/nrounds,x["itl_ms"]) and
            isclose(accepted/(5*nrounds),spec["draft_acceptance_rate"]),"long metrics")
    return dict(mode=x["mode"],tokens=count,length=n,rounds=nrounds,span_ms=span,
                tpot_ms=x["tpot_ms"],itl_ms=x["itl_ms"],acceptance=accepted/(5*nrounds),
                ttft_ms=x["ttft_ms"],output_digest=x["output_digest"])


def confirmation(root,phase,reference):
    rows=[json.loads(s) for s in (root/"results.jsonl").read_text("utf8").splitlines()]
    h=rows[0]
    require(phase in ("layers","repeat") and h["event"]=="loaded" and h["confirm"]==phase
            and h["startup_history"]==([] if phase=="layers" else list(LAYERS[:4])),
            "incorrect confirmation mode")
    require(h["tokens"]==1024 and h["history_gate"]==132096 and h["gather_gate"]==65536
            and h["graphs"]==2 and h["ranks"]==8 and h["capacity"]==526848,
            "unexpected configuration")
    check_kernel(dict(h["audit"],verified_ranks=h["ranks"]))
    require(reference[0]["audit"]["lib"]==h["audit"]["lib"],"different JE library")
    require(rows[-1]["event"]=="finished" and rows[-1]["ok"] and
            all(r.get("ok",True) for r in rows),"failed confirmation")
    trials=defaultdict(set)
    for r in rows:
        if r["event"]=="trial":
            delivery(r,r["length"])
            prev=[x for x in reference if x["event"]=="trial" and x["prompt"]==r["prompt"]]
            require(prev and all((x["output_digest"],x["speculative_decoding"]["rounds"])==
                    (r["output_digest"],r["speculative_decoding"]["rounds"]) for x in prev),
                    "cold output or round mismatch")
            trials[r["length"],r["mode"]].add(r["tag"])
    expected=[(524288,"matrix"),(262144,"matrix")]
    result=dict(header=h)
    if phase=="layers":
        expected.extend([(524288,"l8"),(524288,"l14")])
        crosses=[x for x in rows if x["event"]=="cross"]
        require(len(crosses)==1 and "cross" in trials[524288,"cross"],"missing cross")
        x=crosses[0]
        pos=x["positions"]
        base=next(r for r in rows if r["event"]=="trial" and r["length"]==524288)
        require(pos==[v[0] for v in base["speculative_decoding"]["rounds"][:16]]
                and pos[0]<525343<=pos[-1] and x["threshold"]==525343 and
                x["different"]==[0]*12,"bad crossing cursor")
        require(x["paths"]==[([2]*4 if p>=525343 else [0]*4)+[1]*4 for p in pos],
                "incorrect threshold activation")
        result["cross"]=x
        long=[r for r in rows if r["event"]=="long"]
        require([r["mode"] for r in long]==["shared","all"] and
                long[0]["speculative_decoding"]["rounds"]==long[1]["speculative_decoding"]["rounds"],
                "incomplete or non-equivalent 32K run")
        result["long"]=[long_delivery(r) for r in long]
    else:
        for n in (524288,262144):
            for arm in ("shared","all"):
                require({"en","zh_after_zh","zh_after_en"}<=trials[n,arm],"missing language probes")
    seen=[]
    clocks=[]
    for r in rows:
        if r["event"]=="shadow":
            check_shadow(r)
            require(r["tail_differences"]==0,"C2 tail mismatch")
            seen.append((r["length"],"matrix" if r["mode"]=="all" else r["mode"]))
            clocks.extend(stage(root,r))
    require(sorted(seen)==sorted(expected) and sum(r["event"]=="request" for r in rows)==18*len(expected)
            and sum(r["event"]=="group_done" for r in rows)==len(expected),"pilot coverage")
    result.update(pairs=[paired(rows,n,g) for n,g in expected],clocks=clocks)
    return result


def stratified(runs,n):
    """Resample launches, then resample whole pairs within each launch."""
    pairs=[]
    for rows in runs:
        sub=[r for r in rows if r["event"]=="request" and r["length"]==n
             and r["group"]=="matrix" and r["phase"]=="measure"]
        pairs.append([[r["tpot_ms"] for r in sub if r["mode"]==mode] for mode in ("shared","all")])
    a=np.asarray(pairs)
    require(a.shape==(3,2,8),"three starts with eight paired trials required")
    rng=np.random.default_rng(41)
    launch=rng.integers(3,size=(10000,3,1))
    rep=rng.integers(8,size=(10000,3,8))
    sums=a[launch,:,rep].sum(axis=(1,2))
    ci=np.quantile(1-sums[:,1]/sums[:,0],[.025,.975])
    return dict(length=n,gain=1-a[:,1,:].sum()/a[:,0,:].sum(),paired_ci95=ci.tolist(),
                baseline_ms=float(a[:,0,:].mean()),candidate_ms=float(a[:,1,:].mean()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--extra",type=Path,help="root containing layers and repeat confirmation directories")
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    data=audit(a.root)
    if a.extra:
        runs=[[json.loads(s) for s in (p/"results.jsonl").read_text("utf8").splitlines()]
              for p in (a.root,a.extra/"layers",a.extra/"repeat")]
        for phase in ("layers","repeat"):
            data[phase]=confirmation(a.extra/phase,phase,runs[0])
        data["pooled"]=[stratified(runs,n) for n in (262144,524288)]
    a.output.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
