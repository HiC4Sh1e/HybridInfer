"""Offline checks for ds41_cold_replay. Never promote partial or cold-mismatched groups."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil,isclose
from pathlib import Path
from statistics import mean

from hybridinfer.models.ds41 import digest,BASE
from hybridinfer.experiments.benchmark_lengths import repeat_reference
if __package__:
    from .ds41_four_keys_report import screen
else:
    from ds41_four_keys_report import screen

GOLD=digest(repeat_reference(1024))
LENGTHS=(6144,16384,65536,131072,262144,524288)

def require(val, reason):
    if not val:
        raise ValueError(reason)

def delivery(r,n):
    spec=r["speculative_decoding"]
    rounds=spec["rounds"]
    packets=r["packets"]
    require(r["ok"] and r["hits"]==n-128 and r["tokens"]==1024,"bad input size")
    require(len(rounds)==len(packets)-1 and packets[0][1]==1,"rounds and packets differ")
    p=BASE+r["hits"]+r.get("suffix",128)
    left=1023
    accepted=credited=0
    for j,(pos,a,k) in enumerate(rounds,1):
        require(pos==p and 0<=a<=5 and 0<k==min(a+1,left),"cursor/generation mismatch")
        require(packets[j][1]==k and packets[j][0]>=packets[j-1][0],"delivery stamps")
        p+=1+a
        left-=k
        accepted+=a
        credited+=min(a,k)
    require(not left and accepted==spec["accepted_tokens"] and spec["draft_tokens"]==5*len(rounds),"incorrect yield")
    span=packets[-1][0]-packets[0][0]
    require(span>0 and r["decode_rounds"]==len(rounds) and not r["itl_estimated"],"estimated ITL")
    intervals=sorted([0.]*(1023-len(rounds))+[b[0]-a[0] for a,b in zip(packets,packets[1:])])
    require(isclose(intervals[ceil(.95*1023)-1],r["itl_p95_ms"],abs_tol=1e-8),"bad token P95")
    for a,b in ((r["tpot_ms"],span/1023),(r["itl_ms"],span/len(rounds)),
                (spec["draft_acceptance_rate"],accepted/(len(rounds)*5))):
        require(a>0 and isclose(a,b,rel_tol=1e-7,abs_tol=1e-8) or a==b==0,"metric mismatch")
    return span,accepted,credited,len(rounds)

def stats(rows,n):
    require(len(rows)==8,"need 8 formal requests per arm")
    spans,a,b,rounds=map(sum,zip(*(delivery(r,n) for r in rows)))
    def q(field,p):
        return sorted(x[field] for x in rows)[ceil(p*len(rows))-1]
    return dict(length=n,mode=rows[0]["mode"],count=len(rows),hit=(n-128)/n,
                tpot_ms=spans/(1023*len(rows)),itl_ms=spans/rounds,rounds=rounds/len(rows),
                tokens_per_round=1023*len(rows)/rounds,accepted=a,drafts=rounds*5,
                acceptance=a/(5*rounds),effective_acceptance=b/(5*rounds),
                ttft_ms=mean(x["ttft_ms"] for x in rows),
                **{k+"_p"+str(p):q(k,p/100) for k in ("tpot_ms","itl_ms") for p in (50,90,99)})

def paired(rows,n):
    s=defaultdict(list)
    order=defaultdict(list)
    reference=None
    prefix=next(r for r in rows if r["event"]=="prefix" and r["length"]==n)
    require(prefix["reference"]==GOLD,"reference mismatch")
    for r in rows:
        if r["event"]!="request" or r.get("length")!=n or r["group"]!="matrix":
            continue
        require(r["mode"] in ("local","shared") and r["output_digest"]==GOLD,"wrong output")
        require(r["phase"]==("measure" if r["rep"] else "warmup"),"mixed warm-up")
        delivery(r,n)
        if reference is None:
            reference=r["speculative_decoding"]["rounds"]
        require(reference==r["speculative_decoding"]["rounds"],"different acceptance or position")
        require(isclose(r["hit_rate"],(n-128)/n),"prefix rate")
        s[r["mode"]].append(r)
        order[r["rep"]].append(r["mode"])
    for k in ("local","shared"):
        require([r["rep"] for r in s[k]]==list(range(9)),"incomplete or reordered request")
    decision=screen(s,order,n,prefix,"local","shared")
    return [stats(s[k][1:],n) for k in ("local","shared")],decision

def check_kernel(x):
    # The library reset policy (auto/0) is distinct from the test intervention
    # policy (none). Both are recorded in their original event namespaces.
    require(x["verified_ranks"]==8 and (x["policy"]=="0" or
            (x["policy"]=="auto" and x["version"]==1)),"unverified kernel policy")
    require(x["tensors"]==x["bytes"]==0 and x["fused"] is True and
            all(len(x[k])==64 and not set(x[k])-set("0123456789abcdef")
                for k in ("lib","backbone")),"unexpected restore or kernel identity")


def report(rows):
    require(rows[0]["event"]=="loaded" and rows[0]["task"]=="matrix" and rows[0]["graphs"]==2 and
            rows[0]["ranks"]==8 and rows[0]["tokens"]==1024 and rows[0]["gate"]==65536,"unknown configuration")
    require(rows[-1]["event"]=="finished" and rows[-1]["ok"],"failed or partial run")
    verdict=[]
    for r in rows:
        if r["event"]=="kernel_audit":
            check_kernel(r)
            require(rows[0]["policy"]=="none","unexpected test intervention")
        else:
            require(r.get("policy",rows[0]["policy"])==rows[0]["policy"],"mixed policies")
        if r["event"] in ("trial","request"):
            delivery(r,r["length"])
        if "ok" in r:
            require(r["ok"],"failed "+r["event"])
    order=[r.get("length") for r in rows if r["event"]=="local_gate"]
    require(order==[524288,*LENGTHS[:-1]],"missing or reordered self checks")
    require(next(r for r in rows if r["event"]=="trial")["tag"]=="first","first use was skipped")
    require(max(i for i,r in enumerate(rows) if r["event"]=="local_gate") <
            min(i for i,r in enumerate(rows) if r["event"]=="request"),"premature measurement")
    for n in LENGTHS:
        bucket=[r for r in rows if r.get("length")==n]
        for event in ("local_gate","candidate_gate","measurement_gate"):
            require(sum(r["event"]==event and r["ok"] for r in bucket)==1,"missing "+event)
        prefixes=[r for r in bucket if r["event"]=="prefix"]
        require(len(prefixes)==2 and prefixes[0]["prompt"]==prefixes[1]["prompt"] and
                all(r["reference"]==GOLD and r["prefix_pos"]==BASE+n-128 for r in prefixes),"wrong reload")
        probes=[r for r in bucket if r["event"]=="trial"]
        trio=["en","zh_after_en","zh_after_zh"]
        local=["first","second",*trio,"before_zh","zh_after_repeat"]
        expected=[("local",t) for t in local]+[("shared","shared_first"),("local","local_control")]
        expected.extend((mode,t) for mode in ("local","shared") for t in trio)
        require([(r["mode"],r["tag"]) for r in probes]==expected,"missing or reordered probe")
        repeat=[r for r in probes if r["suffix"]==128]
        require(len(repeat)==5 and all(r["output_digest"]==GOLD and r["prompt"]==prefixes[0]["prompt"]
                                      for r in repeat),"repeat probe changed")
        repeat.extend(r for r in bucket if r["event"]=="request")
        require(all(r["speculative_decoding"]["rounds"]==repeat[0]["speculative_decoding"]["rounds"]
                    for r in repeat),"first, predecessor or measured repeat changed")
        for tags in (("zh_after_en","zh_after_zh","zh_after_repeat"),("en",)):
            ids=[(r["prompt"],r["output_digest"],r["speculative_decoding"]["rounds"]) for r in probes if r["tag"] in tags]
            require(all(x==ids[0] for x in ids),"same prompt changed")
        seen=[r for r in bucket if r["event"]=="clock"]
        require(len(seen)==int(n+BASE>=65536),"gather activity")
        if seen:
            require(all(v["active"]==[24,28,32,36] and not any(v["different"]) for v in seen),"incorrect gather")
            pair,=[r for r in bucket if r["event"]=="shadow_pair"]
            require(not any(pair["aa"]+pair["bb"]+sum(pair["ab"],[])),"self or candidate difference")
        if n==524288:
            first,=[r for r in bucket if r["event"]=="local_first_shadow"]
            require(not any(first["different"]),"cold shadow failed")
        stats_,v=paired(bucket,n)
        verdict.append(dict(length=n,active=bool(seen),metrics=stats_,gate=v))
    return verdict

def compare_starts(confirm,matrix):
    """Strict separate-process check, including the original, uninstrumented admissions."""
    require(confirm[0]["event"]=="loaded" and confirm[0]["task"]=="confirm" and
            matrix[0]["event"]=="loaded" and matrix[0]["task"]=="matrix","wrong sessions")
    for name in ("policy","source","capacity","gate","graphs","tokens","ranks"):
        require(confirm[0][name]==matrix[0][name],"different settings")
    for events in (confirm,matrix):
        require(events[-1]["event"]=="finished" and events[-1].get("ok") is True and
                all(e.get("ok",True) for e in events),"incomplete session")
        require([r["length"] for r in events if r["event"]=="local_gate"]==[524288,*LENGTHS[:-1]],
                "not all lengths confirmed")
    images=[]
    kernel_mode=any(x["event"]=="kernel_audit" for s in (confirm,matrix) for x in s)
    for events in (confirm,matrix):
        stamps=[e for e in events if e["event"]=="seed_audit"]
        if kernel_mode:
            audit=[e for e in events if e["event"]=="kernel_audit"]
            require(not stamps and len(audit)==1,"expected just one kernel audit")
            x=audit[0]
            check_kernel(x)
            images.append({k:x[k] for k in ("lib","backbone","policy","version","verified_ranks")})
        else:
            require(len(stamps)==1 and stamps[0]["bytes_per_rank"]==7321632
                    and len(stamps[0]["fields"])==63,"missing seed images")
            images.append(stamps[0]["fields"])
    if kernel_mode:
        require(images[0]==images[1] and matrix[0]["policy"]=="none","different kernel or nonempty policy")
    require([e["length"] for e in confirm if e["event"]=="detail" and e["tag"]=="order"]
            ==[524288,*LENGTHS[:-1]],"missing order trace")
    require([e["length"] for e in confirm if e["event"]=="detail" and e["tag"]=="long_to_short"]
            ==[524288],"missing first replay trace")
    checks=[]
    for n in LENGTHS:
        for suffix in (128,119,93):
            def trials(events):
                return [r for r in events if r.get("length")==n and r["event"]=="trial" and r["suffix"]==suffix]
            left,right=trials(confirm),trials(matrix)
            require(bool(left and right),"missing trial")
            ref=left[0]
            for r in left+right:
                delivery(r,n)
                require(ref["prompt"]==r["prompt"],"different prompt")
                require(ref["output_digest"]==r["output_digest"],f"output mismatch at {n}/{suffix}")
                require(ref["speculative_decoding"]["rounds"]==r["speculative_decoding"]["rounds"],
                        f"round mismatch at {n}/{suffix}")
            checks.append(dict(length=n,suffix=suffix,confirm=len(left),matrix=len(right)))
    if kernel_mode:
        return dict(trials=checks,restore_bytes=0,**images[0])
    return dict(trials=checks,seed_changes=sorted(k for k in set(images[0])|set(images[1])
                                                 if images[0].get(k)!=images[1].get(k)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--confirmation",type=Path,help="fresh process, all lengths, --verify-state and --audit-seed or --kernel-audit")
    args=parser.parse_args()
    def read(p):
        return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]
    rows=read(args.input)
    items=report(rows)
    starts=compare_starts(read(args.confirmation),rows) if args.confirmation else None
    args.out.mkdir(exist_ok=True,parents=True)
    if starts:
        (args.out/"starts.json").write_text(json.dumps(starts,indent=2)+"\n",encoding="utf8")
    (args.out/"paired.json").write_text(json.dumps(items,indent=2,allow_nan=False)+"\n",encoding="utf8")
    metrics=[r for item in items for r in item["metrics"]]
    with (args.out/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)

if __name__=="__main__":
    main()
