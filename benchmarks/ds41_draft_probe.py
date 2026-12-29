"""Isolate JE/DSpark draft scratch dependencies, TP8 private audit only.

The entrypoint is ds41_cold_replay. Interventions run outside timed samples.
No weights, user text or hidden vectors are saved. Additional DSOs, if used,
must be deliberately built and supplied by the operator.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

FIELDS = ("x", "xq", "a", "sa", "logits", "ids", "coeff", "shared_up", "mid",
          "shared", "up", "da", "dsa", "down", "out", "res", "raw", "tmp",
          "next_pre", "next_post", "next_comb")
OUTPUTS = ("out", "res", "next_pre", "next_post", "next_comb")
D = 5120


def raw(t):
    return t.detach().contiguous().cpu().view({1:torch.uint8, 2:torch.int16,
                                                4:torch.int32, 8:torch.int64}[t.element_size()]).numpy()


def changes(a, b):
    """Compare bit patterns, including NaN payloads and signed zeros."""
    mask = a != b
    count = int(mask.sum())
    if not count:
        return None
    flat = mask.ravel()
    delta = dict(n=count, first=int(flat.argmax()), last=len(flat)-1-int(flat[::-1].argmax()))
    if a.shape[-1] == D:
        m = mask.reshape(-1, D)
        delta.update(rows=m.sum(1).tolist(), lanes=np.flatnonzero(m.reshape(-1, 64, 80).any((0, 2))).tolist())
    return delta


def compare(lhs, rhs):
    return {k:d for k, x in lhs.items() if (d := changes(x, rhs[k]))}


def snapshots(e):
    return {(i,k):v[k] for i,(v,_,_) in enumerate(e.draft_moe.stages) for k in FIELDS}


def clone(items):
    return {k:t.clone() for k,t in items.items()}


def cpu(items):
    return {f"{i}.{k}":raw(t) for (i,k),t in items.items()}


def restore(items, src, donor=None, keys=()):
    for k,t in items.items():
        t.copy_(donor[k] if k in keys else src[k])


def check_reduce(v, state, i):
    # Reproduce sum5 -> BF16 wire -> rank order sum8 from the *final* GM.
    # Evaluate both branches from this invocation and the incoming images.
    def get(t):
        return t.detach().cpu().float()
    cases=[]
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        s = get(state[i,"shared"] if a else v["shared"])
        d = get(state[i,"down"] if b else v["down"]).reshape(5,5,D)
        for k in range(5):
            s = s + d[k]
        cases.append(s.bfloat16().float())
    inp = torch.stack(cases).to(v["out"].device)
    buf = [torch.empty_like(inp) for _ in range(8)]
    dist.all_gather(buf,inp)
    results = buf[0].cpu()
    for peer in buf[1:]:
        results += peer.cpu()
    out = get(v["out"])
    return [int((x!=out).sum()) for x in results]


def je(e,layer,*,synchronize=True):
    layer.run_je_chain(e.g_draft_ids, e.model.embed, e.journal, e.model.hash.history,
                       e.g_cursor, e.draft.table, e.g_window, e.g_draft_h, e.g_draft_pre,
                       T=int(e.g_dummy.size(1)), start_pos=e.start_pos, stop=e.stop_pos, repeat=4)
    if synchronize:
        torch.npu.synchronize()


def microbench(e,layer):
    """One JE chain per replay. Average over a train, no target step or host sampling."""
    torch.npu.synchronize()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g,stream=e.stream):
        je(e,layer,synchronize=False)
    e.stream.synchronize()
    times=[]
    for sample in range(8):
        dist.barrier()
        torch.npu.synchronize()
        with torch.npu.stream(e.stream):
            start=time.perf_counter_ns()
            for _ in range(200):
                g.replay()
            e.stream.synchronize()
            times.append((time.perf_counter_ns()-start)/200000)
    e.reducer.check()
    return times[1:]


def alternate(e,path):
    from engine.ops_fused import FusedDraftLayer
    layer = FusedDraftLayer(e.draft.stages,e.draft_attn,e.draft_moe,e.reducer,so_path=path)
    if Path(path).stem.startswith("obs"):
        layer.trace=[]
        for stage in layer.stage_states:
            t=torch.full((2048+30*D,),-2222,dtype=torch.int32,device="npu")
            assert t.data_ptr()%64==0 and len(stage.entries)==80
            stage.entries[69]=t.data_ptr()
            layer.trace.append(t)
    layer.build_chain()
    return layer


def isolate(runner):
    from ds41_four_keys import reduce_max
    from ds41_stock_1k import sync
    from hashlib import sha256
    a=runner.args
    rank=dist.get_rank()
    file=a.output.with_name(f"probe-{rank}.jsonl")
    def log(event, **kw):
        with file.open("a",encoding="utf8") as f:
            print(json.dumps(dict(event=event,**kw),separators=(",",":"),allow_nan=False),file=f)
    e=runner.e
    w=runner.w
    assert not e._draft_request_seed and e._fuse_je_draft_chain
    items=snapshots(e)
    graph=e.fused_draft_layer
    init=clone(items)
    log("buffers",fields={f"{i}.{k}":[str(t.dtype),list(t.shape),t.data_ptr()%512]
                          for (i,k),t in items.items()})
    for n in a.lengths:
        runner.load(n)
        runner.query("en",runner.en)
        en=clone(items)
        aa=runner.query("zh_after_en",runner.zh)
        zh=clone(items)
        bb=runner.query("zh_after_zh",runner.zh)
        runner.pair("predecessor",aa,bb)
        w.prepare(runner.zh)
        w.reset(1,"local")
        inp=(e.g_draft_ids,e.g_draft_pre,e.g_cursor,e.model.hash.history,*[s.ring for s in e.draft.stages])
        guard=[raw(t) for t in inp]
        log("origins",length=n,delta=compare(cpu(en),cpu(zh)))
        first_mode=None
        for name in a.candidates or ["self"]:
            assert re.fullmatch("[a-z0-9]+",name)
            path=Path(a.lib_dir)/(name+".so")
            layer=graph if name=="self" else alternate(e,path)
            signature=sha256(Path(layer.lib._name).read_bytes()).hexdigest()
            runner.emit("layer",mode=name,length=n,sha256=signature)
            sync()

            def test(tag, src, reference=None, other=None, keys=(), marked=False, calc=False):
                restore(items,src,other,keys)
                if marked:
                    for i,k in keys:
                        # In range, finite, legal id set. Never poison FP4 scales with NaN.
                        val={"ids":7,"a":17,"da":17,"dsa":126,"sa":126}.get(k,0.125)
                        items[i,k].fill_(val)
                before=cpu(items) if marked else None
                je(e,layer)
                out=cpu(items)
                diff=compare(reference,out) if reference is not None else {}
                keep={}
                if marked:
                    for i,k in keys:
                        label=f"{i}.{k}"
                        same=before[label]==out[label]
                        if same.any():
                            keep[label]=[int(same.sum()),int(same.argmax())]
                counts=[check_reduce(v,src,i) for i,(v,_,_) in enumerate(e.draft_moe.stages)] if calc else None
                evidence=None
                if hasattr(layer,"trace") and calc:
                    evidence=[witness(layer,i,v,src) for i,(v,_,_) in enumerate(e.draft_moe.stages)]
                log("probe",mode=name,length=n,tag=tag,delta=diff,unchanged=keep,reduce=counts,witness=evidence)
                return out,[int(f"{i}.{k}" in diff) for i in range(3) for k in OUTPUTS]

            first,_=test("en",en,calc=True)
            if first_mode is None:
                first_mode=first
            second,base=test("zh",zh,first,calc=True)
            _,repeat=test("en_repeat",en,first)
            _,warm=test("postcapture",init,first)
            cases={"zh":base,"en_repeat":repeat,"postcapture":warm}
            against={k:v["n"] for k,v in compare(first_mode,first).items()
                     if k.split(".")[1] in OUTPUTS}
            log("reference",mode=name,length=n,changed=against)
            cases["vs_first_library"]=[int(f"{i}.{k}" in against) for i in range(3) for k in OUTPUTS]
            for k in FIELDS:
                keys={(i,k) for i in range(3)}
                for direction,src,ref,donor in (("e2z",zh,second,en),("z2e",en,first,zh)):
                    tag=direction+"-"+k
                    _,cases[tag]=test(tag,src,ref,donor,keys)
                tag="fill-"+k
                _,cases[tag]=test(tag,en,first,en,keys,True)
            for i in range(3):
                for k in ("ids","down","shared","up","da","dsa","a","sa","coeff","mid","xq"):
                    tag=f"s{i}-{k}"
                    _,cases[tag]=test(tag,en,first,zh,{(i,k)})
            if any(not np.array_equal(raw(t),g) for t,g in zip(inp,guard,strict=True)):
                raise ValueError("JE inputs mutated")
            vector=reduce_max([v for values in cases.values() for v in values])
            width=3*len(OUTPUTS)
            changed={k:[j for j,b in enumerate(vector[i*width:(i+1)*width]) if b]
                     for i,k in enumerate(cases) if any(vector[i*width:(i+1)*width])}
            runner.emit("sensitivity",mode=name,length=n,ok=not changed,changed=changed,
                        comparisons=len(cases),fields=list(OUTPUTS))
            if getattr(a,"microbench",False) and not name.startswith("obs") and n==6144:
                timing=microbench(e,layer)
                log("micro",mode=name,length=n,mean_us=timing)
                runner.emit("micro",mode=name,length=n,mean_us=timing,warmup=200,replays=200)
            e.reducer.check()
            restore(items,en)
    return True

def witness(layer, i, v, state):
    buf=layer.trace[i].cpu().numpy()
    ids=raw(v["ids"])[:,:3].ravel()
    prev=raw(state[i,"ids"])[:,:3].ravel()
    frame=buf[:96*16].reshape(96,16)
    plans=frame[:,1:]
    mismatch=np.nonzero((plans!=ids).any(axis=1))[0].tolist()
    stale=np.nonzero(((plans!=ids)&(plans==prev)).any(axis=1))[0].tolist()
    def read(k, off, rows):
        z=buf[off:off+rows*D].reshape(rows,D)
        now=raw(v[k])
        past=raw(state[i,k])
        return dict(delta=changes(z,now),old=int(((z!=now)&(z==past)).sum()),
                    vs_previous=int((z!=past).sum()))
    up_read=[]
    if Path(getattr(getattr(layer,"lib",None),"_name","")).stem.startswith("obsup"):
        seen=buf[1536:2048].reshape(4,128)
        for row in range(4):
            pid=24+row*2
            plan=plans[32+pid].tolist()
            slot=pid//4
            token=slot//3
            u=list(dict.fromkeys(plan)).index(plan[slot])
            col=(pid%4)*64
            def take(t):
                x=raw(t)[u,token]
                return np.concatenate((x[col:col+64],x[256+col:256+col+64]))
            new=take(v["up"])
            before=take(state[i,"up"])
            diff=seen[row]!=new
            up_read.append(dict(pid=pid,slot=slot,token=token,panel=u,col=col,
                                diff=int(diff.sum()),prior=int((diff & (seen[row]==before)).sum()),
                                old_diff=int((new!=before).sum())))
    return dict(plan_error=mismatch,old_plans=stale,unique=int(len(set(ids.tolist()))),up=up_read,
                plan_counts=np.unique(frame[:,0]).tolist(),
                wrong_ids=int((plans!=ids).sum()),old_ids=int(((plans!=ids)&(plans==prev)).sum()),
                shared=read("shared",2048,5),down=read("down",2048+5*D,25))


def audit_reset(e):
    from hashlib import sha256
    seed=getattr(e,"_draft_request_seed",())
    f=Path(e.fused_draft_layer.lib._name)
    import os
    capability=getattr(e.fused_draft_layer.lib,"ag_je_draft_scratch_version",None)
    return dict(version=capability() if capability else 0,
                policy=os.environ.get("TPOT41_DRAFT_REQUEST_RESET","auto"),tensors=sum(map(len,seed)), bytes=sum(t.numel()*t.element_size() for stage in seed for t in stage),
                lib=sha256(f.read_bytes()).hexdigest(),
                backbone=sha256(Path(__import__("engine.backbone",fromlist=[""]).__file__).read_bytes()).hexdigest(),
                fused=bool(e._fuse_je_draft_chain))

def boundary(runner, modes, repeats=64):
    """Elapsed completion cost on the request thread, separate from the live timings."""
    from ds41_stock_1k import sync
    e=runner.e
    w=runner.w
    w.prepare(runner.rep)
    pos,anchor=w.start[:2]
    out={k:[] for k in modes}
    for i in range(repeats+4):
        for mode in (modes if i%2==0 else modes[::-1]):
            w.use(mode)
            torch.npu.synchronize()
            start=time.perf_counter_ns()
            e._seed_graph_state(pos,anchor)
            posted=time.perf_counter_ns()
            torch.npu.synchronize()
            stop=time.perf_counter_ns()
            if i>=4:
                out[mode].append([(posted-start)/1000,(stop-start)/1000])
    timing=torch.tensor([out[k] for k in modes],device="npu",dtype=torch.float32)
    each=[torch.empty_like(timing) for _ in range(8)]
    dist.all_gather(each,timing)
    runner.emit("seed_timing",length=runner.n,modes=modes,warmup=4,iterations=repeats,
                microseconds=[t.cpu().tolist() for t in each])
    sync()


def pair_kernels(runner,compare_runs):
    """Interleave two graph pairs differing only in library and admission policy."""
    from ds41_four_keys import group
    from ds41_stock_1k import sync, digest
    w=runner.w
    e=runner.e
    a=runner.args
    assert len(a.candidates)==1 and re.fullmatch("[a-z0-9]+",a.candidates[0])
    old=e.fused_draft_layer
    old_reset=e._draft_request_seed
    assert audit_reset(e)["tensors"]==63
    w.install("shared",65536)
    w.graphs["restore"]=w.graphs["shared"]
    w.key_targets["restore"]=w.key_targets["shared"]
    candidate=alternate(e,Path(a.lib_dir)/(a.candidates[0]+".so"))
    assert not hasattr(candidate,"trace")
    e._draft_request_seed=()
    e.fused_draft_layer=candidate
    w.install("shared",65536)
    w.graphs["kernel"]=w.graphs["shared"]
    w.key_targets["kernel"]=w.key_targets["shared"]
    orig_use=w.use
    def use(mode):
        orig_use(mode)
        e._draft_request_seed=old_reset if mode in ("local","restore") else ()
        e.fused_draft_layer=ref if mode=="reference" else (old if mode in ("local","restore") else candidate)
    w.use=use
    modes=["restore","kernel"]
    histories=[]
    for mode in modes:
        w.use(mode)
        histories.append(audit_reset(e))
    assert histories[0]["bytes"]==7321632 and histories[1]["bytes"]==0
    assert histories[0]["lib"]!=histories[1]["lib"]
    runner.emit("pair_configuration",modes=modes,audits=histories,threshold=65536)
    sync()
    extra=getattr(a,"reference_kernel",None)
    if extra:
        from hashlib import sha256
        assert re.fullmatch("[a-z0-9]+",extra) and not extra.startswith("obs")
        ref=alternate(e,Path(a.lib_dir)/(extra+".so"))
        orig_use("local")
        e.fused_draft_layer=ref
        e._draft_request_seed=()
        w.install("shared",65536)
        w.graphs["reference"]=w.graphs["shared"]
        w.key_targets["reference"]=w.key_targets["shared"]
        runner.emit("conservative",lib=extra,sha256=sha256(Path(ref.lib._name).read_bytes()).hexdigest())
        sync()
    passed=True
    for n in a.lengths:
        runner.load(n)
        boundary(runner,modes)
        by_mode={}
        valid=True
        for mode in modes:
            rep=runner.query("repeat",runner.rep,mode)
            ok,alt=runner.predecessor(mode=mode)
            by_mode[mode]=(rep,)+alt
            valid &= ok
        if extra:
            rep=runner.query("repeat",runner.rep,"reference")
            ok,alt=runner.predecessor(mode="reference")
            valid &= ok
            for k,x,y in zip(("repeat","en","zh"),by_mode["kernel"],(rep,)+alt,strict=True):
                valid &= runner.pair("conservative_"+k,x,y,mode="kernel")
        for tag,x,y in zip(("repeat","en","zh"),*by_mode.values(),strict=True):
            runner.emit("comparison",length=n,tag=tag,**compare_runs(x,y),
                        equal_tokens=sum(p==q for p,q in zip(x[0],y[0],strict=True)),
                        eos=[d[0].index(e.eos_id)+1 if e.eos_id in d[0] else None for d in (x,y)])
        samples=[]
        def collect(event,**kw):
            samples.append(kw)
            runner.emit(event,**kw)
        if valid:
            group(w,modes,runner.rep,n,runner.gold,8,"draft_ab",collect)
        valid &= len(samples)==18 and all(s["ok"] and s["hits"]==n-128 and s["tokens"]==1024 and
                          s["output_digest"]==digest(runner.gold) and
                          s["speculative_decoding"]["rounds"]==by_mode[s["mode"]][0][1] for s in samples)
        runner.emit("ab_gate",length=n,ok=valid)
        passed &= valid
    return passed
