"""TP41 241bc55 dual graph replay. All timed requests produce at least 1024 tokens."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

if __package__:
    from .ds41_key_layout import check_gather, owned_rows
    from .ds41_stock_1k import baseline_env
    from .ds41_stock_1k import (BASE, MIN_OUTPUT, VERSIONS, PrefixKV, capture, check_graph, comparison_input,
                               digest, flags, model_identity, repeat_reference, request, sync, validate,
                               alternate_suffixes, packet_cursor)
else:
    from ds41_key_layout import check_gather, owned_rows
    from ds41_stock_1k import baseline_env
    from ds41_stock_1k import (BASE, MIN_OUTPUT, VERSIONS, PrefixKV, capture, check_graph, comparison_input,
                               digest, flags, model_identity, repeat_reference, request, sync, validate,
                               alternate_suffixes, packet_cursor)
from hybridinfer.backends.tpot41.ascend950.ds41 import _restore_rings, _ring_state

LAYERS=(2,8,14,20,24,28,32,36)
LENGTHS=(6144,16384,65536,131072,262144,524288)
MIB=1<<20
CAPACITY=526848


def all_ok(value):
    return not reduce_max([int(not value)])[0]


class Replay:
    """Synchronous diagnostics only. Timings use stock 2-slot asynchronous delivery."""
    def __init__(self,e):
        self.e=e

    def enqueue(self,index):
        slot=index&1
        with torch.npu.stream(self.e.stream):
            self.e.npu_graphs[slot].replay()

    def read(self,index):
        self.e.stream.synchronize()
        return self.e.g_out_pkt_ring[index&1].cpu().numpy().reshape(1,10).copy()


class Session:
    def __init__(self,e,model):
        self.engine=e
        self.cache=PrefixKV(e,model_identity(model),prefill_chunk=128)
        self.graphs={"local":e.npu_graphs}
        self.key_targets={"local":e.fused_target_40l}

    def install(self,name,threshold,*,history="off",history_threshold=132096):
        from engine.ops_fused import FusedTarget40L
        e=self.engine
        base=self.key_targets["local"]
        tag=name.removeprefix("p_")
        prev=os.environ.get("TPOT41_FUSE_TARGET_ROWS","0")
        os.environ["TPOT41_FUSE_TARGET_ROWS"]=str(int(tag=="rows"))
        try:
            target=FusedTarget40L(e.model.layers,e.normal_attn,e.indexed_attn,e.target_moe,e.reducer,
                    fused_normal_moe=base._normal,fused_indexed_moe=base._indexed,
                    candidate="shared" if history!="off" else tag if tag in ("l24","shared") else "off",
                    **(dict(history=history,history_threshold=history_threshold) if history!="off" else {}),
                    **({"target_l0_lut": e._target_l0_lut} if hasattr(e, "_target_l0_lut") else {}),
                    candidate_threshold=threshold,candidate_clock=name.startswith("p_"))
        finally:
            os.environ["TPOT41_FUSE_TARGET_ROWS"]=prev
        self.key_targets[name]=target
        e.fused_target_40l=target
        # All admissions reinstall the prefix after any captures.
        saved=[]
        for l in LAYERS[:4]:
            attn=e.model.layers[l].attn
            lo,hi=BASE//attn.r,(BASE+8)//attn.r
            saved.append((attn,lo,hi,attn.kv[:,lo:hi].clone(),attn.keys[:,lo:hi].clone()))
        def reset():
            e._restore_base_1024()
            for a,lo,hi,kv,key in saved:
                a.kv[:,lo:hi].copy_(kv)
                a.keys[:,lo:hi].copy_(key)
        graphs=[]
        for slot in (-1,0,1):
            reset()
            e._seed_graph_state(BASE,e.base_anchor)
            sync()
            if slot==-1:
                with torch.npu.stream(e.stream):
                    e._graph_step_body(pkt_slot=0)
            else:
                g=torch.npu.NPUGraph()
                with torch.npu.graph(g,stream=e.stream):
                    e._graph_step_body(pkt_slot=slot)
                graphs.append(g)
            e.stream.synchronize()
        reset()
        sync()
        e.reducer.check()
        self.graphs[name]=graphs
        self.use("local")

    def use(self,name):
        self.engine.npu_graphs=self.graphs[name]
        self.engine.npu_graph=self.graphs[name][0]
        self.engine.fused_target_40l=self.key_targets[name]

    def prepare(self,suffix):
        for _,hits,anchor in self.cache.admit_chunks(suffix,suffix_only=True):
            pass
        if hits!=len(self.cache.tokens):
            raise ValueError("wrong prefix")
        self.start=(BASE+hits+len(suffix),anchor.clone(),_ring_state(self.engine),
                    [(a,a.tail.clone()) for a in (self.engine.model.layers[i].attn for i in LAYERS[:3])
                     if a.tail is not None])
        sync()

    def reset(self,b,mode):
        if b!=1: raise ValueError("only B1")
        self.use(mode)
        e=self.engine
        pos,anchor,state,tails=self.start
        _restore_rings(e,state,pos)
        for a,x in tails:
            a.tail=x.clone()
        e._seed_graph_state(pos,anchor)
        torch.npu.synchronize()
        return Replay(e)


def reduce_max(values):
    counts = torch.tensor(values, device="npu", dtype=torch.int64)
    dist.all_reduce(counts, op=dist.ReduceOp.MAX)
    return counts.cpu().tolist()


def _snapshot(target, img, step, saved, sources):
    pos = int(img[4,0,4])
    rows = saved["rows"]
    native = len(rows) == 2
    ws = target.key_ws
    saved.update(pos=pos, target=step[0], draft=step[1], picks=step[2])
    state = target._indexed.layer_states[20]
    mask = state.allowed[rows.start:rows.stop, :(pos+rows.stop+7)//8]
    saved["blocks"] = mask.contiguous().cpu().numpy().copy()
    if not np.all(img[:, :, 4:6] == img[:, :1, 4:6]) or not np.all(img[:, 0, 4] == pos):
        raise ValueError("probe cursor mismatch")
    packed = (img[:,0,7]==1).tolist()
    saved["active"] = [l for l,x in zip(LAYERS,packed) if x]
    if any(packed):
        p = ws[:4096].view(torch.int32).cpu().numpy()
        if int(p[514]) != pos or not 0 < p[513] <= (4608 if native else 12800):
            raise ValueError("invalid packed header")
        saved["padded"] = int(p[513])
        saved["union"] = int(p[1:512:8].sum())
        ids = ws[4096:4096+4*int(p[513])].view(torch.int32).cpu().numpy()
        if native:
            keep = int(step[0][:2].view(np.int32)[1])
            saved["gathered"], saved["rolled"], saved["restored"] = check_gather(
                ws, state, pos, rows, saved["blocks"], p, ids, keep)
        offsets=(ids[:,None]*8+np.arange(8)).reshape(-1)
    else:
        saved["padded"] = saved["union"] = 0
    # Keep only valid score codes and original IDs. Padding holes are -1.
    scores=[]
    for i,l in enumerate(LAYERS):
        pad = target._indexed.layer_states[l].pad
        score_pos = int(img[i,0,5])
        if score_pos != (int(p[512]) if packed[i] else pos):
            raise ValueError("invalid score cursor")
        ratio=2 if l<20 else 1
        off=29*MIB+i*6*527360*4
        plane = ws[off:off+6*pad*4].view(torch.int32).reshape(6, pad)
        x = plane[rows.start:rows.stop, :(score_pos+rows.stop)//ratio].contiguous().cpu().numpy()
        if l<24:
            if sources:
                saved.setdefault("source",[]).append(
                    np.concatenate([x[k, :(pos+r+1)//ratio] for k, r in enumerate(rows)]))
            continue
        for k, row in enumerate(rows):
            v = x[k, :score_pos+row+1]
            keep = np.flatnonzero(v >= 0)
            logical = offsets[keep] if packed[i] else keep
            if native:
                visible = np.repeat(saved["blocks"][k] > 0, 8)[:pos+row+1]
                if not np.array_equal(logical, np.flatnonzero(visible)):
                    raise ValueError("score validity disagrees with L20")
            scores.append((logical, v[keep]))
    saved["scores"]=scores


def one_probe(w, mode, sample, *, sources=False):
    target = w.key_targets[mode]
    ws = target.key_ws
    rows = owned_rows(target.lib.tp41_candidate_abi(), dist.get_rank())
    native = len(rows) == 2
    graph = w.reset(1, mode)
    e = w.engine
    pics = [e.model.layers[i].attn._state["picks"] for i in LAYERS]
    ticks = []
    track=[]
    saved = {"rows": rows, "gathered": 0, "rolled": 0, "restored": 0}
    exchanges = []
    active = []
    tails = []
    cursor = w.start[0]
    for j in range(16):
        graph.enqueue(j)
        packet = graph.read(j)
        img = ws[28*MIB:28*MIB+32768].view(torch.int64).cpu().numpy().reshape(8,64,8).copy()
        if (img[:,:,6] != np.array(LAYERS)[:,None]).any() or (np.diff(img[:,:,:4],axis=2)<0).any():
            raise RuntimeError("invalid stage clocks")
        if native:
            field, keep, accepted = packet[0, :2].view(np.int32)[:3].tolist()
            if not np.all(img[:, :, 4] == cursor):
                raise ValueError("T6 cursor does not match the replay")
            cursor = packet_cursor(cursor, field, keep, accepted, True)
        ticks.append(img[:,:,:4])
        if sources:
            tails.append(e.g_tails.contiguous().view(torch.uint8).cpu().numpy().copy())
            active.append(img[:,0,7].tolist())
            if not np.all(img[:,:,7]==img[:,0:1,7]):
                raise RuntimeError("different history modes on AIVs")
            if not native and getattr(target,"history",()):
                split = ws[28*MIB+32768:28*MIB+49152].view(torch.int64).cpu().numpy().reshape(8,64,4)
                exchanges.append(split[:,:,0].copy())
        track.append((packet[0,[0,1,4,5,6,7,8,9]].copy(),e.g_block.cpu().numpy().copy(),
                      torch.stack(pics).cpu().numpy().copy()))
        if j != sample:
            continue
        failure = None
        try:
            _snapshot(target, img, track[-1], saved, sources)
        except (ValueError, IndexError) as exc:
            failure = exc
        if not all_ok(failure is None):
            raise ValueError("inconsistent TP8 score snapshot") from failure
    e.reducer.check()
    saved["track"]=track
    if sources:
        saved["paths"]=active
        saved["tails"]=tails
        saved["exchanges"]=np.stack(exchanges) if exchanges else np.stack(ticks)[:,:,:,2].copy()
    return saved,np.stack(ticks)


def compare_shadow(ref,b):
    diff = [int(ref["pos"]!=b["pos"]),int(not np.array_equal(ref["draft"],b["draft"])),
            int(not np.array_equal(ref["target"],b["target"])),
            int(not np.array_equal(ref["blocks"],b["blocks"])),
            int(np.count_nonzero(ref["picks"] != b["picks"]))]
    checked = 0
    width = len(ref["rows"])
    if ref["rows"] != b["rows"] or len(ref["scores"]) != 4*width or len(b["scores"]) != 4*width:
        raise ValueError("incompatible probe images")
    for i in range(4):
        invalid = 0
        for r in range(width):
            x,y=ref["scores"][width*i+r],b["scores"][width*i+r]
            checked+=len(x[0])
            invalid+=int(not np.array_equal(x[0],y[0]) or not np.array_equal(x[1],y[1]))
        diff.append(invalid)
    for t in (0,1,2):
        diff.append(sum(int(np.count_nonzero(a[t]!=b[t])) for a,b in zip(ref["track"],b["track"],strict=True)))
    diff=reduce_max(diff)
    return diff,checked


def probe(w, mode, n, sample, emit, folder):
    # Complete a fresh admission on every arm. Include two identical baselines
    # and two candidate trials. Compare like positions across full T6 epochs.
    baseline, candidate = "p_local", "p_"+mode
    images=[]
    for graph in (baseline,baseline,candidate,candidate):
        w.use("local")
        w.prepare(w.suffix)
        images.append(one_probe(w,graph,sample))
    aa,_=compare_shadow(images[0][0],images[1][0])
    bb,_=compare_shadow(images[2][0],images[3][0])
    x,checked=compare_shadow(images[0][0],images[2][0])
    y,_=compare_shadow(images[1][0],images[3][0])
    emit("shadow_pair",length=n,mode=mode,aa=aa,bb=bb,ab=[x,y],
         draft_digests=[digest(m[0]["draft"].reshape(-1).tolist()) for m in images],
         ok=not any(aa+bb+x+y))
    diff=[max(p,q) for p,q in zip(x,y)]
    b=images[2][0]
    t0=np.concatenate([m[1] for m in images[:2]])
    t1=np.concatenate([m[1] for m in images[2:]])
    np.savez_compressed(folder/f"ticks-{n}-{mode}-{dist.get_rank()}.npz",local=t0,test=t1)
    ok=not any(aa+bb+diff) and all_ok(b["active"]==([24] if mode=="l24" else [24,28,32,36]))
    stat=[]
    for ticks in (t0,t1):
        dt=np.diff(ticks.max(axis=2),axis=-1)
        stat.append((dt.mean(axis=0)/1000).round(3).tolist())
    emit("clock",length=n,mode=mode,ok=ok,rank0_pos=b["pos"],step=sample,
         different=diff,images_per_rank=checked,union_blocks=b["union"],padded=b["padded"],
         active=b["active"],rank0_stages_us=stat)
    return ok


def order(modes, rep):
    # Alternate direction and rotate pairs to balance start positions.
    if rep==0:
        return modes
    i=((rep-1)//2)%len(modes)
    row=modes[i:]+modes[:i]
    return row if rep%2 else row[::-1]



def group(w, modes, suffix, n, expected, reps, tag, emit):
    for rep in range(reps+1):
        for mode in order(modes,rep):
            w.use(mode)
            sync()
            words,data=request(w.engine,w.cache,suffix,len(expected))
            ok=words==expected and data["hits"]==n-128
            emit("request",mode=mode,group=tag,length=n,phase="measure" if rep else "warmup",
                 rep=rep,hit_rate=data["hits"]/n,ok=ok,
                 first_difference=next((i for i,(a,b) in enumerate(zip(words,expected),1) if a!=b),None),**data)
            if not ok:
                raise ValueError("output or prefix mismatch")


def profile(w,mode,suffix,n,expected,folder,emit):
    w.use(mode)
    sync()
    words,data=request(w.engine,w.cache,suffix,len(expected),capture(folder/mode/f"device-{n}"))
    ok=words==expected and data["hits"]==n-128
    emit("device_trace",mode=mode,length=n,ranks=8,ok=ok,**data)
    if not ok:
        raise ValueError("profile output mismatch")


def prime(w,args,n,expected,tag,emit):
    full,archived=comparison_input(args.model_dir,args.tpot41,n)
    if digest(expected[:64])!=archived:
        raise ValueError("wrong stored 64-token reference")
    validate(full[BASE:],w.engine.cfg.vocab_size,w.engine.journal.cap,extra=args.tokens+16)
    w.cache.invalidate()
    w.use("local")
    w.cache.load(args.cache/str(n-128),full[BASE:-128])
    suffix=full[-128:]
    w.suffix=suffix
    w.prepare(suffix)
    emit("prefix",length=n,group=tag,reference=digest(expected),prompt=digest(full))
    return suffix


def replay(w,mode,n,suffix,gold,emit):
    # Pair requests with matching graph-slot parity. Preserve self differences.
    # First decode after capturing an additional pair differs even for
    # local vs local. Log the settling run explicitly, outside the gate.
    w.use("local")
    sync()
    ids,data=request(w.engine,w.cache,suffix,len(gold))
    ok=ids==gold and data["hits"]==n-128
    emit("settling",mode="local",length=n,checked_mode=mode,ok=ok,**data)
    if not ok:
        raise RuntimeError("invalid post-capture warmup")
    runs=[]
    for k in ("local","local",mode,mode):
        w.use(k)
        sync()
        ids,s=request(w.engine,w.cache,suffix,len(gold))
        runs.append((ids==gold and s["hits"]==n-128,s["speculative_decoding"]["rounds"]))
    ok=all(x[0] for x in runs)
    aa=runs[0][1]==runs[1][1]
    match=[runs[i][1]==runs[2+i][1] for i in (0,1)]
    emit("replay",length=n,mode=mode,ok=ok and all(match),aa=aa,
         same_order=match,output_ok=ok,rounds=[x[1] for x in runs])
    return ok and all(match)


def compare_probes(w,args,n,suffix,modes,emit):
    for tail in alternate_suffixes(args.model_dir,suffix):
        rec={}
        for mode in modes:
            w.use(mode)
            sync()
            ids,data=request(w.engine,w.cache,tail,args.tokens)
            if data["hits"]!=n-128 or len(ids)!=args.tokens:
                raise ValueError("invalid probe length or prefix")
            rec[mode]=(ids,data["speculative_decoding"]["rounds"])
        first={mode:next((j for j,(x,y) in enumerate(zip(rec["local"][0],v[0]),1) if x!=y),None)
               for mode,v in rec.items()}
        same={m:v[1]==rec["local"][1] for m,v in rec.items()}
        emit("probe",length=n,suffix=len(tail),ok=not any(first.values()),first_difference=first,
             outputs={m:digest(v[0]) for m,v in rec.items()},same_rounds=same,
             rounds={m:v[1] for m,v in rec.items()})


def prefill(w,n,suffix,gold,emit):
    consumers=[w.engine.model.layers[i].attn for i in LAYERS[4:]]
    snaps=[]
    def observed(fn):
        def wrap(*args,**kwargs):
            value=fn(*args,**kwargs)
            snaps.append(value.cpu().numpy().copy())
            return value
        return wrap
    w.use("local")
    try:
        for a in consumers:
            a._select=observed(a._select)
        for flag in (False,True):
            for a in consumers:
                a.candidate_prefill=flag
            w.prepare(suffix)
        if len(snaps)!=8:
            raise ValueError("missing prefill selections")
        diffs=reduce_max([int(np.count_nonzero(x!=y)) for x,y in zip(snaps[:4],snaps[4:])])
        emit("prefill_indices",length=n,ok=not any(diffs),diff=diffs,ids_per_rank=sum(x.size for x in snaps[:4]))
    finally:
        for a in consumers:
            a.candidate_prefill=False
            if "_select" in vars(a):
                del a._select
    if any(diffs):return
    try:
        for rep in range(5):
            for mode in order(["original","restore"],rep):
                for a in consumers:
                    a.candidate_prefill=(mode=="restore")
                sync()
                words,data=request(w.engine,w.cache,suffix,len(gold))
                ok=words==gold and data["hits"]==n-128
                emit("request",length=n,mode=mode,group="prefill",rep=rep,phase="measure" if rep else "warmup",
                     ok=ok,hit_rate=data["hits"]/n,**data)
                if not ok:return
    finally:
        for a in consumers:
            a.candidate_prefill=False


@torch.inference_mode()
def run(args):
    from engine import TPOTEngine
    t=time.monotonic()
    def emit(event,**kw):
        if dist.get_rank()==0:
            row=dict(event=event,wall_s=time.monotonic()-t,**kw)
            with args.output.open("a",encoding="utf8") as f:
                print(json.dumps(row),file=f)
            print(event,{k:kw[k] for k in ("length","mode","group","layer","rep","ok","different","tpot_ms") if k in kw},flush=True)
    e=TPOTEngine(str(args.model_dir),max_seq_len=CAPACITY)
    try:
        sync()
        graphs=check_graph(e,"four")
        w=Session(e,args.model_dir)
        expected=repeat_reference(args.tokens)
        out=args.output.parent
        emit("loaded",revision=VERSIONS["four"],ranks=8,capacity=CAPACITY,
             graphs=graphs,gate=args.gate,flags=flags("four"),repeats=args.repeats,tokens=args.tokens)
        w.install("p_local",args.gate)
        if args.history:
            from ds41_history_audit import audit
            passed=True
            if args.check_cold:
                raw=args.lengths[0]
                prime(w,args,raw,expected,"cold",emit)
                cold=audit(w,raw,emit,native=True)
                emit("cold_done",ok=cold)
            for n in args.lengths:
                suffix=prime(w,args,n,expected,"history",emit)
                w.use("local")
                words,data=request(e,w.cache,suffix,args.tokens)
                if words!=expected:
                    raise ValueError("history warmup differs from reference")
                emit("history_warm",length=n,mode="local",**data)
                w.prepare(suffix)
                passed &= audit(w,n,emit,native=True)
            emit("history_done",history_ok=passed)
            if not args.history_pilot:
                emit("completed",history_ok=passed)
                return
            w.cache.invalidate()
        w.install("l24",args.gate)
        w.install("p_l24",args.gate)
        n=262144
        suffix=prime(w,args,n,expected,"pilot",emit)
        exact=replay(w,"l24",n,suffix,expected,emit)
        diag=probe(w,"l24",n,0,emit,out)
        if not (diag and exact):
            emit("rejected",length=n,mode="l24")
            raise RuntimeError("L24 rejected")
        group(w,["local","l24"],suffix,n,expected,args.repeats,"pilot",emit)
        for m in ("local","l24"):
            profile(w,m,suffix,n,expected,out,emit)
        emit("pilot_passed",length=n)
        w.cache.invalidate()
        w.install("shared",args.gate)
        w.install("p_shared",args.gate)
        modes=["local","shared","l24"]
        if not args.no_rows:
            w.install("rows",args.gate)
            modes=["local","rows","l24","shared"]
        for n in ([262144,524288] if args.history_pilot else args.lengths):
            suffix=prime(w,args,n,expected,"matrix",emit)
            if n+BASE>=args.gate:
                aligned=replay(w,"shared",n,suffix,expected,emit)
                valid=probe(w,"shared",n,0,emit,out)
                if not valid or not aligned:
                    emit("uncertain",length=n,mode="shared",scores=valid,aligned=aligned)
                    if not valid:continue
            group(w,modes,suffix,n,expected,args.repeats,"matrix",emit)
            if n in args.profile_lengths:
                for m in modes:
                    if n==262144 and m in ("local","l24"):continue
                    profile(w,m,suffix,n,expected,out,emit)
            if n in args.probes:
                compare_probes(w,args,n,suffix,modes,emit)
        emit("decode_done")
        if args.prefill:
            for n in args.lengths:
                if n>=65536:
                    suffix=prime(w,args,n,expected,"prefill",emit)
                    prefill(w,n,suffix,expected,emit)
        emit("completed")
    finally:
        e.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model_dir",type=Path)
    for field in ("tpot41","cache","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--tokens",type=int,default=MIN_OUTPUT)
    p.add_argument("--lengths",type=int,nargs="+",choices=LENGTHS,default=LENGTHS)
    p.add_argument("--profile-lengths",type=int,nargs="*",choices=LENGTHS,default=[262144,524288])
    p.add_argument("--probes",type=int,nargs="*",choices=LENGTHS,default=[6144,65536,131072])
    p.add_argument("--gate",type=int,default=65536)
    p.add_argument("--no-rows",action="store_true")
    p.add_argument("--history",action="store_true")
    p.add_argument("--history-pilot",action="store_true")
    p.add_argument("--check-cold",action="store_true")
    p.add_argument("--prefill",action="store_true")
    args=p.parse_args()
    if (args.output.exists() or args.tokens<MIN_OUTPUT or max(args.lengths)+BASE+args.tokens+16>CAPACITY
        or args.gate<65536 or args.gate>262144+BASE or args.repeats<4):
        p.error("use a new log, a valid pilot gate, capacity and >=4 pairs")
    sys.path.insert(0,str(args.tpot41))
    os.environ.update(baseline_env("four"))
    os.environ["TPOT41_FUSE_TARGET_ROWS"]="0"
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
