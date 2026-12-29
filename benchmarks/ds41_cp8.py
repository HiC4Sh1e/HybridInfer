"""One resident B1/T6 comparison of P1 against exact CP8 producer sharding."""
import argparse
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds41_cold_replay import Run, compare_runs
from ds41_draft_probe import audit_reset
from ds41_four_keys import (Session, CAPACITY, LENGTHS, LAYERS, reduce_max,
                             one_probe, compare_shadow, group)
from ds41_stock_1k import baseline_env
from ds41_stock_1k import check_graph, sync, request, repeat_reference, validate as validate_ids

GATE = 132096
SOURCES = {"l2": (2,), "l8": (8,), "l14": (14,), "l20": (20,), "all": (2,8,14,20), "c2": (2,8,14)}


def consensus(blob):
    value = torch.tensor(list(sha256(blob).digest()), dtype=torch.int32, device="npu")
    peers = [torch.empty_like(value) for _ in range(8)]
    dist.all_gather(peers, value)
    copies = [p.cpu().tolist() for p in peers]
    return len({tuple(x) for x in copies}) == 1


def source_diff(lhs, rhs):
    delta, counts, first = [], [], []
    if len(lhs) != 4 or len(rhs) != 4:
        raise ValueError("need four source score planes")
    for a,b in zip(lhs,rhs):
        counts.append(int(a.size))
        if a.shape != b.shape:
            delta.append(-1)
            first.append(-1)
            continue
        idx = np.flatnonzero(a != b)
        delta.append(int(idx.size))
        first.append([int(idx[0]),int(a[idx[0]]),int(b[idx[0]])] if idx.size else None)
    return delta, counts, first


def observe(r, mode, suffix):
    w=r.w
    w.use("local")
    w.prepare(suffix)
    return one_probe(w,"p_"+mode,0,sources=True)


def shadow(r, ref, mode, suffix, tag):
    data,ticks=observe(r,mode,suffix)
    base,t0=ref
    differences,checked=compare_shadow(base,data)
    raw,counts,first=source_diff(base["source"],data["source"])
    # Record exact counts and a cross-rank agreement test on the same visible
    # snapshot. No re-scoring against the bank after speculative rollback.
    expected=[2 if li in SOURCES.get(mode,()) and data["pos"]>=GATE else
              1 if li>=24 and data["pos"]>=65536 else 0 for li in LAYERS]
    ex=data["exchanges"]
    clock_ok=np.all((ticks[:,:,:,2]<=ex)&(ex<=ticks[:,:,:,3]))
    extra=reduce_max([int(x!=0) for x in raw]+
                     [int(data["paths"]!=[expected]*16),int(not clock_ok)])
    rank_ok=consensus(b"".join(sha256(x.tobytes()).digest() for x in data["source"]))
    tails=reduce_max([sum(not np.array_equal(a,b) for a,b in
                          zip(base["tails"],data["tails"],strict=True))])[0]
    ok=not any(differences+extra) and rank_ok and not tails
    np.savez_compressed(r.args.output.parent/f"cp-{r.n}-{mode}-{tag}-{dist.get_rank()}.npz",
                        baseline=t0,candidate=ticks,exchange=ex)
    r.emit("shadow",length=r.n,mode=mode,tag=tag,position=data["pos"],ok=ok,
           different=differences,source_counts=counts,source_errors=extra[:4],
           first_rank0=first,paths=data["paths"][0],path_error=extra[4],clock_error=extra[5],
           consumer_codes=checked,rank_consensus=rank_ok,tail_differences=tails)
    return ok


def measure(r,modes,reps,tag,oracle):
    failures=[]
    def record(event,**kw):
        same=kw["speculative_decoding"]["rounds"]==oracle[1]
        r.emit(event,trajectory=same,**kw)
        if not same:
            failures.append(kw["mode"])
    group(r.w,modes,r.rep,r.n,r.gold,reps,tag,record)
    r.e.reducer.check()
    r.emit("group_done",length=r.n,modes=modes,tag=tag,ok=not failures,failures=failures)
    return not failures


def validate(r):
    w=r.w
    for mode in ("shared","p_shared"):
        w.install(mode,65536)
    # One job per process. Always pass L2 alone and L20 alone before
    # extending the graph to other C2 producers.
    for mode in ("l2","l20"):
        for prefix in ("p_",""):
            w.install(prefix+mode,65536,history=mode,history_threshold=GATE)
    r.load(524288)
    first=r.query("cold",r.rep,"shared")
    if not r.pair("aa",first,r.query("repeat",r.rep,"shared"),mode="shared"):
        return False
    ref=observe(r,"shared",r.rep)
    if not shadow(r,ref,"shared",r.rep,"aa"):
        return False
    passed=True
    for mode in ("l2","l20"):
        if not shadow(r,ref,mode,r.rep,"pilot"):
            passed=False
            continue
        if not r.pair("pilot",first,r.query("pilot",r.rep,mode),mode=mode):
            passed=False
            continue
        passed &= measure(r,["shared",mode],8,mode,first)
    if not passed:
        return False
    for prefix in ("p_",""):
        w.install(prefix+"all",65536,history="all",history_threshold=GATE)
    for n in r.args.lengths:
        r.load(n)
        oracle=r.query("control",r.rep,"shared")
        if not r.pair("control_aa",oracle,r.query("aa",r.rep,"shared"),mode="shared"):
            return False
        ref=observe(r,"shared",r.rep)
        if not shadow(r,ref,"all",r.rep,"matrix"):
            return False
        if not r.pair("shared_all",oracle,r.query("candidate",r.rep,"all"),mode="all"):
            return False
        ok,language=r.predecessor(mode="shared")
        if not ok or not r.predecessor(mode="all",anchor=language)[0]:
            return False
        if not measure(r,["shared","all"],8,"matrix",oracle):
            return False
        if n==524288:
            # Chinese suffix ends on an odd cursor. A real early rejection
            # exercises the tail lost by post-commit re-scoring.
            zh=observe(r,"shared",r.zh)
            if not shadow(r,zh,"all",r.zh,"zh"):
                return False
    return True


def confirm(r):
    w=r.w
    extra=r.args.confirm=="layers"
    modes=("shared","all","l8","l14") if extra else ("shared","all")
    for mode in modes:
        for prefix in ("","p_"):
            if not extra and prefix+mode=="all":
                if w.key_targets["local"].history!=(2,8,14,20):
                    raise RuntimeError("engine did not select CP8")
                w.graphs["all"]=w.graphs["local"]
                w.key_targets["all"]=w.key_targets["local"]
                continue
            w.install(prefix+mode,65536,history="off" if mode=="shared" else mode,
                      history_threshold=GATE)
    if extra:
        w.install("cross",65536,history="all",history_threshold=525343)
        w.install("p_cross",65536,history="all",history_threshold=525343)
    for n in (524288,262144):
        r.load(n)
        oracle=r.query("control",r.rep,"shared")
        if not r.pair("control_aa",oracle,r.query("aa",r.rep,"shared"),mode="shared"):
            return False
        ref=observe(r,"shared",r.rep)
        for mode in (modes[1:] if n==524288 else ("all",)):
            if not shadow(r,ref,mode,r.rep,"matrix" if mode=="all" else "pilot"):
                return False
            if not r.pair("candidate",oracle,r.query("candidate",r.rep,mode),mode=mode):
                return False
            if not measure(r,["shared",mode],8,"matrix" if mode=="all" else mode,oracle):
                return False
        if extra and n==524288:
            item,_=observe(r,"cross",r.rep)
            diff,_=compare_shadow(ref[0],item)
            paths=item["paths"]
            want=[([2]*4 if step[0]>=525343 else [0]*4)+[1]*4 for step in oracle[1][:16]]
            ok=not any(diff) and not any(reduce_max([int(want!=paths or want[0]==want[-1])]))
            r.emit("cross",length=n,threshold=525343,positions=[s[0] for s in oracle[1][:16]],
                   paths=paths,ok=ok,different=diff)
            if not ok or not r.pair("cross",oracle,r.query("cross",r.rep,"cross"),mode="cross"):
                return False
        if not extra:
            ok,language=r.predecessor(mode="shared")
            if not ok or not r.predecessor(mode="all",anchor=language)[0]:
                return False
    if extra:
        expected=repeat_reference(32768)
        validate_ids((r.base+r.rep)[1024:],r.e.cfg.vocab_size,r.e.journal.cap,extra=32784)
        first=None
        complete=True
        for mode in ("shared","all"):
            w.use(mode)
            sync()
            ids,data=request(r.e,w.cache,r.rep,len(expected))
            values=(ids,data["speculative_decoding"]["rounds"])
            ok=ids==expected and data["hits"]==262144-128
            if first is None:
                first=values
            diff=compare_runs(first,values)
            r.emit("long",length=262144,mode=mode,ok=ok and diff["ok"],match=diff,
                   first_difference=next((i for i,(x,y) in enumerate(zip(ids,expected),1) if x!=y),None),
                   **data)
            complete &= ok and diff["ok"]
        return complete
    return True


@torch.inference_mode()
def run(args):
    from engine import TPOTEngine
    t=time.monotonic()
    def emit(event,**kw):
        if dist.get_rank()==0:
            with args.output.open("a",encoding="utf8") as f:
                print(json.dumps(dict(event=event,wall_s=time.monotonic()-t,**kw),
                                 separators=(",",":"),allow_nan=False),file=f)
            print(event,{k:v for k,v in kw.items() if k in
                         ("length","mode","ok","tag","different","source_errors","rep","paths")},flush=True)
    e=TPOTEngine(str(args.model_dir),max_seq_len=CAPACITY)
    try:
        sync()
        audit=audit_reset(e)
        if (not consensus(json.dumps(audit,sort_keys=True).encode()) or
                audit["tensors"] or not audit["fused"] or audit["version"]!=1):
            raise RuntimeError("inconsistent JE library or FFN restore")
        emit("loaded",graphs=check_graph(e,"four"),ranks=8,capacity=CAPACITY,history_gate=GATE,
             gather_gate=65536,audit=audit,tokens=1024,confirm=args.confirm,
             startup_history=e.fused_target_40l.history)
        runner=Run(Session(e,args.model_dir),args,emit)
        passed=confirm(runner) if args.confirm else validate(runner)
        e.reducer.check()
        emit("finished",ok=passed)
        if not passed:
            raise RuntimeError("CP8 gate rejected")
    finally:
        e.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir",type=Path)
    for field in ("tpot41","cache","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--lengths",type=int,nargs="+",choices=LENGTHS,default=[524288,*LENGTHS[:-1]])
    p.add_argument("--confirm",choices=("layers","repeat"),help="independent 512/256K checks")
    args=p.parse_args()
    if args.output.exists() or len(set(args.lengths))!=len(args.lengths):
        p.error("need fresh output and distinct lengths")
    sys.path.insert(0,str(args.tpot41))
    os.environ.update(baseline_env("four"))
    os.environ.update(TPOT41_INDEX_HISTORY="off",TPOT41_INDEX_KEYS="off",TPOT41_INDEX_PREFILL="0",
                      TPOT41_FUSE_TARGET_ROWS="0",TPOT41_DRAFT_REQUEST_RESET="auto")
    os.environ.update(TPOT41_HISTORY_MIN_POS=str(GATE),TPOT41_INDEX_MIN_POS="65536")
    if args.confirm=="repeat":
        os.environ.update(TPOT41_INDEX_HISTORY="all",TPOT41_INDEX_KEYS="shared")
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env
        os.execve(sys.executable,[sys.executable,"-m","torch.distributed.run","--standalone",
                                  "--nproc-per-node=8",*sys.argv],_discover_runtime_env())
    import torch_npu
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
