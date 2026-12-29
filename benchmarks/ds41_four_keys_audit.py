"""Independent fixed-predecessor probes, or the expanded five-kernel local control."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

from ds41_four_keys import (Session, LENGTHS, CAPACITY, probe, one_probe, compare_shadow,
                             replay, group, profile)
from ds41_stock_1k import baseline_env
from ds41_stock_1k import (BASE, VERSIONS, PrefixKV, alternate_suffixes, check_graph,
                           comparison_input, digest, flags, model_identity, repeat_reference,
                           request, sync, validate)


def compare(runs, tag, ids, rounds):
    ref, r0 = runs.setdefault(tag, (ids, rounds))
    return dict(first_difference=next((i for i,(a,b) in enumerate(zip(ref,ids),1) if a!=b),None),
                same_rounds=rounds==r0)


@torch.inference_mode()
def run(args):
    from engine import TPOTEngine
    t = time.monotonic()
    def emit(event, **kw):
        if dist.get_rank()==0:
            with args.output.open("a",encoding="utf8") as f:
                print(json.dumps(dict(event=event,wall_s=time.monotonic()-t,**kw)),file=f)
            print(event,{k:kw[k] for k in ("length","mode","rep","tag","first_difference","same_rounds","ok") if k in kw},flush=True)
    e=TPOTEngine(str(args.model_dir),max_seq_len=CAPACITY)
    try:
        sync()
        graphs=check_graph(e,args.profile)
        emit("loaded",base=VERSIONS[args.profile],profile=args.profile,graphs=graphs,gate=65536,repeats=8,revision=VERSIONS[args.profile],
             capacity=CAPACITY,ranks=8,tokens=1024,flags=flags(args.profile))
        if args.profile=="four":
            w=Session(e,args.model_dir)
            for mode in ("p_local","l24","shared","p_shared","rows"):
                w.install(mode,65536)
            cache=w.cache
        else:
            cache=PrefixKV(e,model_identity(args.model_dir),prefill_chunk=128)
        gold=repeat_reference(1024)
        for n in args.lengths:
            full,archived=comparison_input(args.model_dir,args.tpot41,n)
            if digest(gold[:64])!=archived:
                raise ValueError("unknown reference")
            validate(full[BASE:],e.cfg.vocab_size,e.journal.cap,extra=1040)
            cache.invalidate()
            cache.load(args.cache/str(n-128),full[BASE:-128])
            suffix=full[-128:]
            emit("prefix",length=n,prompt=digest(full),reference=digest(gold))
            def repeat(rep):
                sync()
                ids,r=request(e,cache,suffix,1024)
                ok=ids==gold and r["hits"]==n-128
                emit("request",mode=args.profile,length=n,group="audit",rep=rep,phase="measure" if rep else "warmup",
                     hit_rate=r["hits"]/n,ok=ok,**r)
                if not ok:
                    raise RuntimeError("repeat or prefix mismatch")
            repeat(0)
            if args.profile=="five":
                for i in range(1,9):
                    repeat(i)
                continue
            if n==524288:
                w.suffix=suffix
                same=replay(w,"shared",n,suffix,gold,emit)
                # Store the first diagnostic replay separately. A real local/local
                # divergence must remain visible even if later pairs stabilize.
                images=[]
                for version in ("p_local","p_local"):
                    w.use("local")
                    w.prepare(suffix)
                    images.append(one_probe(w,version,0)[0])
                diff,_=compare_shadow(*images)
                emit("diagnostic_warmup",length=n,different=diff,ok=not any(diff))
                valid=probe(w,"shared",n,0,emit,args.output.parent)
                emit("audit_gate",length=n,aligned=same,images=valid,ok=same and valid)
                modes=["local","rows","l24","shared"]
                # Record measurements even for a failed diagnostic gate. Such
                # measurements cannot qualify a candidate for deployment.
                group(w,modes,suffix,n,gold,8,"matrix",emit)
                for arm in modes:
                    profile(w,arm,suffix,n,gold,args.output.parent,emit)
                emit("decode_done")
            en,zh=alternate_suffixes(args.model_dir,suffix)
            runs={}
            # Reproduce the English to Chinese transition on every graph. For each
            # arm test the same Chinese request directly after itself as well.
            for rep,mode in enumerate(("local","rows","l24","shared","local"),1):
                w.use("local")
                repeat(0)
                w.use(mode)
                for tag,tail in (("en",en),("zh_after_en",zh),("zh_after_zh",zh)):
                    sync()
                    ids,r=request(e,cache,tail,1024)
                    if r["hits"]!=n-128 or len(ids)!=1024:
                        raise RuntimeError("incomplete probe")
                    rounds=r["speculative_decoding"]["rounds"]
                    baseline=compare(runs,tag,ids,rounds)
                    cross=compare(runs,"first_"+str(len(tail)),ids,rounds)
                    emit("probe_order",length=n,rep=rep,mode=mode,tag=tag,suffix=len(tail),
                         prompt=digest(full[:-128]+tail),ids=digest(ids),hits=r["hits"],
                         rounds=rounds,vs_first=cross,**baseline)
            w.use("local")
        emit("completed")
    finally:
        e.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir",type=Path)
    for arg in ("tpot41","cache","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--profile",choices=("four","five"),required=True)
    p.add_argument("--lengths",type=int,nargs="+",choices=LENGTHS,default=LENGTHS)
    args=p.parse_args()
    if args.output.exists():
        p.error("new log required")
    sys.path.insert(0,str(args.tpot41))
    os.environ.update(baseline_env(args.profile))
    os.environ.update(TPOT41_INDEX_KEYS="off",TPOT41_FUSE_TARGET_ROWS="0",TPOT41_INDEX_PREFILL="0")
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
