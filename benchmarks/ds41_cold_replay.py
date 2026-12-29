"""TPOT41 first-use and predecessor audit. B1/T6 only, private TP8 test instance.

No snapshots are serialized. Digest the visible state and compare within rank
before reducing differences. Timed requests always use the normal dual graph.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds41_four_keys import (Session, LAYERS, LENGTHS, CAPACITY, probe, one_probe,
                            compare_shadow, reduce_max, group)
from ds41_stock_1k import baseline_env
from ds41_stock_1k import (BASE, VERSIONS, digest, alternate_suffixes, check_graph, comparison_input,
                           repeat_reference, request, sync, validate)


def first_diff(x, y):
    for i, (a, b) in enumerate(zip(x, y), 1):
        if a != b:
            return i
    return min(len(x),len(y))+1 if len(x)!=len(y) else None


def compare_runs(lhs, rhs):
    a, ar = lhs
    b, br = rhs
    word, step = first_diff(a,b), first_diff(ar,br)
    return dict(ok=word is None and step is None, first_token=word, first_round=step)


def producer_tensors(e):
    for lid in LAYERS[:4]:
        a=e.model.layers[lid].attn
        if not a.produce or a.r!=(1 if lid==20 else 2):
            raise ValueError("wrong bank layout")
        for key in ("keys","kv"):
            yield lid,a.r,key,getattr(a,key)


def empty_future(e,pos,policy):
    """Diagnostic only. Never touch an already computed complete record."""
    if not (BASE <= pos < e.stop_pos):
        raise ValueError("invalid cache frontier")
    for lid,ratio,key,buf in producer_tensors(e):
        if policy not in ("future","ahead",key,"c1" if ratio==1 else "c2",f"L{lid}",f"L{lid}-{key}"):
            continue
        lo=pos//ratio
        hi=min(buf.shape[1],(pos+(128 if policy=="ahead" else 1280)+ratio-1)//ratio)
        buf[:,lo:hi].zero_()


# Explicit allowlists. Do not overwrite weights, persistent rings, communication
# descriptors, graph objects, or the pinned prefix when testing a reset hypothesis.
FFN={"x","a","sa","da","dsa","ids","coeff","up","down","logits","xq","shared_up","mid",
     "shared","out","res","raw","tmp","next_pre","next_post","next_comb"}
D_ATTN={"a_x","sa_x","a_qr","sa_qr","both_f32","q_f32","new_kv","tmp_attn","a_mix","sa_mix",
        "down_f32","a_down","sa_down","res_out","out_f32","next_pre","next_post","next_comb","tmp_hc"}


def scratch(e):
    seen=set()
    def add(group,name,t):
        if isinstance(t, (list,tuple)):
            for i,u in enumerate(t):
                yield from add(group,f"{name}.{i}",u)
        elif isinstance(t,torch.Tensor) and t.numel() and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            yield group,name,t
    for obj,fields,group in [
        (e,("g_draft_ids","g_draft_pre","g_draft_h","g_out_pkt_ring","g_tails","g_window",
            "g_proposed","g_block","g_tap","g_words","g_cursor"),"graph"),
        (e.journal,("log","history"),"journal"),
        (e.spec_ops,("top1_ws","epi_ws","prev_cursor"),"verifier"),
        (e.input_engram,("ws","hist_scratch","out_assembled","h_out","pre_out"),"input"),
        (e.normal_attn,("ws",),"normal")]:
        for f in fields:
            yield from add(group,f,getattr(obj,f,None))
    for key,t in e.spec_ops.seed_scratch.items():
        yield from add("seed",key,t)
    for i,l in enumerate(e.model.layers):
        for field,kind in (("_hc_state","normal"),("_state","indexed")):
            for k,t in getattr(l.attn,field,{}).items():
                yield from add(kind,f"{i}.{k}",t)
    for i,d in enumerate(e.draft_attn.stage_states):
        for k in sorted(D_ATTN):
            yield from add("draft_attn",f"{i}.{k}",getattr(d,k,None))
    for kind,states in (("target_ffn",e.target_moe.layers),("draft_ffn",e.draft_moe.stages)):
        for i,(vs,_,_) in enumerate(states):
            for k in sorted(FFN):
                yield from add(kind,f"{i}.{k}",vs.get(k))


class Isolation:
    """Apply only in a private harness. No actions inside recorded graphs."""
    def __init__(self,e):
        self.e=e
        self.copies=defaultdict(list)
        self.gathered=False

    def freeze(self):
        if self.gathered:
            return
        # Capture pre-admission contents including scale padding, never memset
        # binary kernel workspaces with guessed values.
        ts=list(scratch(self.e))
        if sum(t.numel()*t.element_size() for _,_,t in ts)>1<<30:
            raise RuntimeError("unexpected scratch footprint")
        for group,name,t in ts:
            self.copies[group].append((name,t,t.clone()))
        self.gathered=True
        sync()

    def apply(self,policy,pos):
        if policy=="none":
            return
        for part in policy.split("+"):
            if part in ("keys","kv","future","ahead","c1","c2") or part.startswith("L"):
                empty_future(self.e,pos,part)
            elif part=="scratch" or part.partition(":")[0] in self.copies:
                kind,_,field=part.partition(":")
                matched=False
                for k in (self.copies if kind=="scratch" else [kind]):
                    for label,t,old in self.copies[k]:
                        if not field or field in (label,label.split(".")[-1]):
                            t.copy_(old)
                            matched=True
                if not matched:
                    raise ValueError("no matching volatile field")
            else:
                raise ValueError("unknown reset "+part)

    @contextmanager
    def active(self,w,policy):
        if policy=="none":
            yield
            return
        original=w.cache.restore
        def wrapped():
            original()
            self.apply(policy,w.cache.pos)
        w.cache.restore=wrapped
        try:
            yield
        finally:
            w.cache.restore=original


def fingerprint(t):
    u=t.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(memoryview(u).cast("B")).digest()


def bank_snapshot(e,pos):
    """Opt-in full prefix check for a separate process, outside timed replay."""
    out={}
    for lid,ratio,key,bank in producer_tensors(e):
        h=sha256()
        for i in range(0,pos//ratio,16384):
            part=bank[:,i:min(i+16384,pos//ratio)].detach().cpu().contiguous().view(torch.uint8)
            h.update(memoryview(part.numpy()).cast("B"))
        out[f"{lid}.{key}"]=h.digest()
    return out


def seed_audit(e):
    """One aggregate digest per field for two independent starts on the same TP ranks."""
    from engine.backbone import _DRAFT_REQUEST_FIELDS
    images=e._draft_request_seed
    if not images:
        raise ValueError("missing draft request state")
    labels=[f"{i}.{name}" for i in range(len(images)) for name in _DRAFT_REQUEST_FIELDS]
    tensors=[t for stage in images for t in stage]
    if len(tensors)!=len(labels):
        raise ValueError("wrong snapshot shape")
    src=torch.tensor([list(fingerprint(t)) for t in tensors],device="npu",dtype=torch.int32)
    dst=torch.empty((8*len(labels),32),device="npu",dtype=torch.int32)
    dist.all_gather_into_tensor(dst,src)
    m=dst.cpu().numpy().astype(np.uint8).reshape(8,len(labels),32)
    return dict(bytes_per_rank=sum(x.nbytes for x in tensors),
                fields={name:sha256(m[:,i].tobytes()).hexdigest() for i,name in enumerate(labels)})


def observation(e,pos,begin,initial=False):
    # One digest per semantically live field. The not-yet-written bank is
    # reported separately, since it can differ without a correctness error.
    result={}
    def save(k,t):
        result[k]=fingerprint(t)
    save("token",e.g_token)
    save("draft_seeds",e.g_draft_ids)
    save("draft_pre",e.g_draft_pre)
    save("hash",e.model.hash.history)
    if pos&1:
        save("tails",e.g_tails)
    for i,s in enumerate(e.draft.stages):
        save(f"draft_ring.{i}",s.ring)
    for i in range(40):
        save(f"ring.{i}",e.journal.rings[i])
    for lid,ratio,key,bank in producer_tensors(e):
        end=pos//ratio
        save(f"written.{lid}.{key}",bank[:,begin//ratio:end])
        if initial:
            save(f"future.{lid}.{key}",bank[:,end:end+128])
    if not initial:
        for key,t in (("block",e.g_block),("tap",e.g_tap),("input",e.input_engram.h_out),
                      ("saved_history",e.journal.history)):
            save(key,t)
        for i,(v,_,_) in enumerate(e.draft_moe.stages):
            save(f"draft_out.{i}",v["out"])
        for i,(v,_,_) in enumerate(e.target_moe.layers):
            save(f"target_out.{i}",v["out"])
        for i in LAYERS:
            save(f"picks.{i}",e.model.layers[i].attn._state["picks"])
    return result


def compare_state(lhs,rhs):
    """Compare CPU digests locally, then report which ranks differ."""
    names=sorted(set(lhs)|set(rhs))
    delta=[int(lhs.get(k)!=rhs.get(k)) for k in names]
    # Position parity can differ between trials but not across TP ranks.
    flags=torch.tensor(delta,device="npu",dtype=torch.int32)
    out=torch.empty(len(names)*8,device="npu",dtype=torch.int32)
    dist.all_gather_into_tensor(out,flags)
    mat=out.cpu().numpy().reshape(8,-1)
    return {k:np.flatnonzero(mat[:,i]).tolist() for i,k in enumerate(names) if mat[:,i].any()}


def trace(w,mode,suffix,depth=16):
    w.use("local")
    w.prepare(suffix)
    g=w.reset(1,mode)
    e=w.engine
    pos=w.start[0]
    base=w.cache.pos
    frames=[observation(e,pos,base,True)]
    for i in range(depth):
        g.enqueue(i)
        pkt=g.read(i)
        prev,keep,_=pkt[0,:2].view(np.int32)[:3].tolist()
        if prev!=pos or not 1<=keep<=6:
            raise RuntimeError("bad diagnostic cursor")
        pos+=keep
        state=observation(e,pos,base)
        state["packet"]=sha256(pkt[0,[0,1,4,5,6,7,8,9]].tobytes()).digest()
        frames.append(state)
    e.reducer.check()
    return frames


def compare_trace(a,b):
    if len(a)!=len(b):
        raise ValueError("wrong trace count")
    lhs={f"{i:02d}/{k}":v for i,fs in enumerate(a) for k,v in fs.items()}
    rhs={f"{i:02d}/{k}":v for i,fs in enumerate(b) for k,v in fs.items()}
    diff=compare_state(lhs,rhs)
    first={}
    for key,ranks in diff.items():
        step,name=key.split("/")
        first.setdefault(name,dict(step=int(step),ranks=ranks))
    return first


class Run:
    def __init__(self,w,args,emit):
        self.w=w
        self.e=w.engine
        self.emit=emit
        self.args=args
        self.gold=repeat_reference(1024)
        self.scope=Isolation(self.e)
        self.trials=0

    def load(self,n):
        a=self.args
        self.n=n
        full,known=comparison_input(a.model_dir,a.tpot41,n)
        if digest(self.gold[:64])!=known:
            raise ValueError("invalid reference")
        validate(full[BASE:],self.e.cfg.vocab_size,self.e.journal.cap,extra=1040)
        self.w.use("local")
        self.w.cache.invalidate()
        self.w.cache.load(a.cache/str(n-128),full[BASE:-128])
        self.base=full[:-128]
        self.rep=self.w.suffix=full[-128:]
        self.en,self.zh=alternate_suffixes(a.model_dir,self.rep)
        self.emit("prefix",length=n,prompt=digest(full),reference=digest(self.gold),
                  prefix_pos=self.w.cache.pos,suffix=[len(x) for x in (self.rep,self.en,self.zh)])
        if self.trials==0:
            # Rejection before any write or graph replay.
            gen=self.w.cache.generation
            try:
                next(self.w.cache.admit_chunks([self.e.cfg.vocab_size],suffix_only=True))
            except ValueError:
                if self.w.cache.generation!=gen:
                    raise RuntimeError("rejection mutated cache")
            else:
                raise RuntimeError("invalid token accepted")
            self.emit("invalid_id",ok=True)

    def query(self,tag,suffix,mode="local",policy="none"):
        w=self.w
        w.use(mode)
        sync()
        with self.scope.active(w,policy):
            ids,data=request(self.e,w.cache,suffix,len(self.gold))
        self.trials+=1
        rr=data["speculative_decoding"]["rounds"]
        ok=(len(ids)==1024 and data["hits"]==self.n-128 and
            (suffix!=self.rep or ids==self.gold) and rr[0][0]==w.cache.pos+len(suffix))
        self.emit("trial",tag=tag,mode=mode,length=self.n,policy=policy,trial=self.trials,
                  ok=ok,prompt=digest(self.base+list(suffix)),suffix=len(suffix),
                  first_eos=ids.index(self.e.eos_id)+1 if self.e.eos_id in ids else None,**data)
        if not ok:
            raise RuntimeError("reference, cursor or prefix mismatch")
        return ids,rr

    def pair(self,tag,a,b,policy="none",mode="local"):
        result=compare_runs(a,b)
        self.emit("pair",length=self.n,mode=mode,tag=tag,policy=policy,**result)
        return result["ok"]

    def predecessor(self,policy="none",mode="local",anchor=None):
        """Each trial generates all 1024 tokens. Compare the same Chinese prompt."""
        en=self.query("en",self.en,mode,policy)
        zh1=self.query("zh_after_en",self.zh,mode,policy)
        zh2=self.query("zh_after_zh",self.zh,mode,policy)
        ok=self.pair("predecessor",zh1,zh2,policy,mode)
        if anchor is not None:
            ok &= self.pair("same_en",anchor[0],en,policy,mode)
            ok &= self.pair("same_zh",anchor[1],zh1,policy,mode)
        return ok,(en,zh1)

    def detail(self,tag,mode,prev1,prev2,suffix,policy):
        # Control the direct predecessor, including full versus 16-step writes.
        self.query(tag+"_preceding",prev1,"local",policy)
        with self.scope.active(self.w,policy):
            x=trace(self.w,mode,suffix)
        if prev2 is not None:
            self.query(tag+"_preceding2",prev2,"local",policy)
        with self.scope.active(self.w,policy):
            y=trace(self.w,mode,suffix)
        fields=compare_trace(x,y)
        visible={k:v for k,v in fields.items() if not k.startswith("future.")}
        self.emit("detail",tag=tag,length=self.n,policy=policy,mode=mode,ok=not visible,fields=fields)
        return not visible

    def probe_aa(self,policy="none"):
        images=[]
        with self.scope.active(self.w,policy):
            for _ in range(2):
                self.w.use("local")
                self.w.prepare(self.rep)
                images.append(one_probe(self.w,"p_local",0)[0])
        delta,checked=compare_shadow(*images)
        self.emit("local_first_shadow",length=self.n,policy=policy,different=delta,ok=not any(delta),
                  checked=checked,steps=16)
        return not any(delta)

    def baseline(self,n):
        self.load(n)
        if self.args.task=="stock":
            # The first pair uses the unmodified 241bc55 binary and original capacity.
            a=self.query("first",self.rep)
            b=self.query("second",self.rep)
            self.pair("first_request",a,b)
            self.predecessor()
            self.detail("order","local",self.en,self.zh,self.zh,"none")
            return
        a=self.query("first",self.rep)
        b=self.query("second",self.rep)
        self.pair("first_request",a,b)
        if n==524288:
            # Reproduce the k6 order with the original number of complete
            # admissions. Never rely on prev-run stock outputs in this test.
            for tag in ("A1","A2","B1","B2"):
                self.query(tag,self.rep,"shared" if tag.startswith("B") else "local")
            self.probe_aa()
            self.detail("long_to_short","p_local",self.rep,None,self.rep,"none")
        self.query("settled",self.rep)
        self.predecessor()
        self.detail("order","local",self.en,self.zh,self.zh,"none")

    def oracle(self,n,first,policy):
        """Run once, before installing any extra graphs, from a clean model."""
        if self.trials:
            raise ValueError("a fresh process is required")
        if policy!="none":
            self.scope.freeze()
        self.load(n)
        prefix=bank_snapshot(self.e,self.w.cache.pos)
        suffixes={"zh":self.zh,"en":self.en,"repeat":self.rep}
        results={}
        ok=True
        for tag in (first,first,"en","zh","zh","repeat","zh","en","repeat"):
            r=self.query(tag,suffixes[tag],"local",policy)
            if tag in results:
                ok &= self.pair("oracle_"+tag,results[tag],r,policy)
            else:
                results[tag]=r
        delta=compare_state(prefix,bank_snapshot(self.e,self.w.cache.pos))
        self.emit("prefix_unchanged",length=n,fields=delta,ok=not delta)
        return ok and not delta

    def isolate(self):
        # Use slices of the same instance, carrying no non-prefix state by design.
        self.scope.freeze()
        self.emit("workspace",sizes={k:sum(t.numel()*t.element_size() for _,t,_ in fs)
                                      for k,fs in self.scope.copies.items()})
        self.load(6144)
        self.query("first",self.rep)
        before,_=self.predecessor()
        self.emit("reproduced",length=6144,ok=not before)
        policies=self.args.candidates or [
             "future","graph","input","journal","verifier","seed","draft_attn","draft_ffn",
             "indexed","normal","target_ffn","scratch","future+scratch"]
        good=[]
        for p in policies:
            ok,ref=self.predecessor(p)
            if not ok:
                continue
            # Replay in both directions, including a full repeat before Chinese.
            self.query("before_confirm",self.rep,"local",p)
            zh=self.query("zh_after_repeat",self.zh,"local",p)
            if self.pair("confirm",ref[1],zh,p):
                good.append(p)
                if not self.args.candidates:
                    break
        self.emit("screen",length=6144,passing=good)
        if good:
            leader=good[0]
            if not self.args.candidates:
                sub={"future":["ahead","c1","c2","keys","kv"],
                     "indexed":["indexed:mx_ws","indexed:picked","indexed:meta_gm","indexed:x_raw_16"],
                     "graph":["graph:g_draft_pre","graph:g_draft_ids","graph:g_tails"],
                     "verifier":["verifier:epi_ws","verifier:top1_ws"],
                     "seed":["seed:a_main","seed:a_x","seed:sa_main"]}.get(leader,[])
                for p in sub:
                    if self.predecessor(p)[0]:
                        good.insert(0,p)
                        break
        else:
            self.detail("order","local",self.en,self.zh,self.zh,"future+scratch")
        for p in good:
            self.load(131072)
            self.query("before_128",self.rep,"local",p)
            mid=self.predecessor(p)[0]
            self.load(524288)
            self.query("before_512",self.rep,"local",p)
            aa=self.probe_aa(p)
            long_ok=self.predecessor(p)[0]
            self.emit("isolation",policy=p,mid=mid,long=long_ok,first_shadow=aa,ok=mid and long_ok and aa)
            if mid and long_ok and aa:
                return p
        return None

    def qualify(self,policy):
        if policy!="none":
            self.scope.freeze()
        all_good=True
        for n in self.args.lengths:
            self.load(n)
            left=self.query("first",self.rep,"local",policy)
            right=self.query("second",self.rep,"local",policy)
            aa=self.pair("first_request",left,right,policy)
            if n==524288:
                aa &= self.probe_aa(policy)
            match,oracle=self.predecessor(policy)
            self.query("before_zh",self.rep,"local",policy)
            z=self.query("zh_after_repeat",self.zh,"local",policy)
            aa &= self.pair("third_predecessor",oracle[1],z,policy)
            if getattr(self.args,"verify_state",False):
                # Check the exact two predecessor orders that exposed stale state.
                aa &= self.detail("order","local",self.en,self.zh,self.zh,policy)
                if n==524288:
                    aa &= self.detail("long_to_short","p_local",self.rep,None,self.rep,policy)
            self.emit("local_gate",length=n,ok=aa and match,policy=policy)
            all_good &= aa and match
            if not aa or not match:
                self.detail("remaining","local",self.en,self.zh,self.zh,policy)
        if self.args.task=="confirm" or not all_good:
            return all_good
        # All original-path cases must pass before performance qualification.
        for n in self.args.lengths:
            self.load(n)
            valid=True
            if n+BASE>=65536:
                checks=[]
                def record(event,**kw):
                    if event=="shadow_pair":
                        checks.append(not any(kw["aa"]+kw["bb"]+sum(kw["ab"],[])))
                    self.emit(event,policy=policy,**kw)
                with self.scope.active(self.w,policy):
                    valid=probe(self.w,"shared",n,0,record,self.args.output.parent)
                valid &= checks==[True]
            first=self.query("shared_first",self.rep,"shared",policy)
            second=self.query("local_control",self.rep,"local",policy)
            valid &= self.pair("shared_first",first,second,policy,"shared")
            pre,oracle=self.predecessor(policy,"local")
            valid &= pre
            valid &= self.predecessor(policy,"shared",oracle)[0]
            self.emit("candidate_gate",length=n,policy=policy,ok=valid)
            all_good &= valid
            if not valid:
                continue
            samples=[]
            def collect(event,**kw):
                if event=="request":
                    samples.append(kw)
                self.emit(event,policy=policy,**kw)
            with self.scope.active(self.w,policy):
                group(self.w,["local","shared"],self.rep,n,self.gold,8,"matrix",collect)
            delivery=[v["speculative_decoding"]["rounds"] for v in samples]
            ok=(len(samples)==18 and all(v["output_digest"]==digest(self.gold) and
                v["hits"]==n-128 and v["tokens"]==1024 for v in samples)
                and all(x==delivery[0] for x in delivery))
            self.emit("measurement_gate",length=n,policy=policy,ok=ok)
            all_good &= ok
        return all_good


@torch.inference_mode()
def run(args):
    from engine import TPOTEngine
    start=time.monotonic()
    stock=args.task=="stock"
    def emit(event,**kw):
        if dist.get_rank()==0:
            with args.output.open("a",encoding="utf8") as f:
                print(json.dumps(dict(event=event,wall_s=time.monotonic()-start,**kw),
                                 separators=(",",":"),allow_nan=False),file=f)
            print(event,{k:v for k,v in kw.items() if k in
                         ("length","policy","ok","mode","tag","first_token","first_round","different","passing","rep")},flush=True)
    cap=524288 if stock else CAPACITY
    e=TPOTEngine(str(args.model_dir),max_seq_len=cap)
    try:
        sync()
        graphs=check_graph(e,"four")
        emit("loaded",task=args.task,source=VERSIONS["four"] if stock else "cfdb647",
             capacity=cap,graphs=graphs,ranks=8,policy=args.policy,gate=65536,tokens=1024)
        if args.audit_seed:
            emit("seed_audit",**seed_audit(e))
        if args.kernel_probe or args.kernel_audit:
            from ds41_draft_probe import audit_reset
            measured=audit_reset(e)
            # Fail the whole arm if a single worker uses a different DSO or policy.
            stamp=sha256(json.dumps(measured,sort_keys=True).encode()).digest()
            signature=torch.tensor(list(stamp),dtype=torch.int32,device="npu")
            peers=[torch.empty_like(signature) for _ in range(8)]
            dist.all_gather(peers,signature)
            if any(not torch.equal(signature.cpu(),x.cpu()) for x in peers):
                raise ValueError("kernel or admission policy differs between ranks")
            emit("kernel_audit",verified_ranks=len(peers),**measured)
            if measured["tensors"] or not measured["fused"]:
                raise ValueError("JE fusion and no FFN restore required")
        w=Session(e,args.model_dir)
        if not stock and not args.oracle and not (args.kernel_probe or args.kernel_pair):
            for mode in ("p_local","l24","shared","p_shared","rows"):
                w.install(mode,65536)
        runner=Run(w,args,emit)
        if args.kernel_pair:
            from ds41_draft_probe import pair_kernels
            ok=pair_kernels(runner,compare_runs)
            emit("finished",task=args.task,comparison=True,ok=ok,trials=runner.trials)
        elif args.kernel_probe:
            from ds41_draft_probe import isolate
            ok=isolate(runner)
            emit("finished",task=args.task,diagnostic=True,completed=ok,trials=runner.trials)
        elif args.oracle:
            ok=runner.oracle(args.lengths[0],args.oracle,args.policy)
            emit("finished",task=args.task,oracle=args.oracle,policy=args.policy,ok=ok,trials=runner.trials)
        elif args.task in ("stock","baseline"):
            for n in args.lengths:
                runner.baseline(n)
            emit("finished",task=args.task,trials=runner.trials)
        elif args.task=="isolate":
            policy=runner.isolate()
            emit("finished",task=args.task,selected=policy,trials=runner.trials)
        else:
            ok=runner.qualify(args.policy)
            emit("finished",task=args.task,policy=args.policy,ok=ok,trials=runner.trials)
            if ok and args.post_probe:
                # Never warm the production path with an intervention. Put the
                # optional diagnosis after ALL measurements in a separate log.
                from copy import copy
                from ds41_draft_probe import isolate
                post=copy(args)
                post.lengths=[6144,131072,524288]
                post.output=args.output.with_name("witness.jsonl")
                def audit(event,**kw):
                    if dist.get_rank()==0:
                        with post.output.open("a",encoding="utf8") as f:
                            print(json.dumps(dict(event=event,wall_s=time.monotonic()-start,**kw),
                                             separators=(",",":"),allow_nan=False),file=f)
                audit("post_start",task="isolate",candidates=post.candidates)
                complete=isolate(Run(w,post,audit))
                audit("finished",task="isolate",completed=complete)
    finally:
        e.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir",type=Path)
    for field in ("tpot41","cache","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--task",choices=("stock","baseline","isolate","confirm","matrix"),required=True)
    p.add_argument("--policy",default="none")
    p.add_argument("--oracle",choices=("zh","en","repeat"),help="single length, original graph pair only")
    p.add_argument("--candidates",nargs="*")
    p.add_argument("--microbench",action="store_true",help="time isolated JE replay on the 6K probe only")
    p.add_argument("--reference-kernel",help="trusted conservative comparison library for the paired test")
    p.add_argument("--post-probe",action="store_true",help="after a complete no-reset matrix, log isolated JE probes separately")
    p.add_argument("--kernel-pair",action="store_true",help="interleave a legacy snapshot control with one trusted new library")
    p.add_argument("--kernel-probe",action="store_true",help="expert mode, scratch interventions in an isolated process")
    p.add_argument("--disable-reset",action="store_true",help="force the explicit no-restore option during a kernel audit")
    p.add_argument("--kernel-audit",action="store_true",help="assert no workspace restore in the production path")
    p.add_argument("--lib-dir",type=Path,default=Path("/work/libs"),help="directory of trusted locally built draft probe libraries")
    p.add_argument("--audit-seed",action="store_true",help="record field hashes across ranks before additional captures")
    p.add_argument("--verify-state",action="store_true",help="also compare live fields for the first 16 steps")
    p.add_argument("--lengths",type=int,nargs="+",choices=LENGTHS)
    a=p.parse_args()
    if a.post_probe and (a.task!="matrix" or not a.kernel_audit or a.policy!="none" or
                         a.output.with_name("witness.jsonl").exists()):
        p.error("post-probe requires a fresh no-reset matrix")
    if a.reference_kernel and not a.kernel_pair or a.microbench and not a.kernel_probe:
        p.error("reference requires kernel pair, microbench requires kernel probe")
    if a.disable_reset:
        if not a.kernel_audit or a.audit_seed or a.policy!="none":
            p.error("explicit reset override requires kernel audit with no other resets")
        os.environ["TPOT41_DRAFT_REQUEST_RESET"]="0"
    if a.kernel_pair:
        if (a.task!="isolate" or a.oracle or a.kernel_probe or a.kernel_audit or
            len(a.candidates or [])!=1 or a.policy!="none"):
            p.error("kernel pair needs isolate and one candidate, with a legacy snapshot control")
        os.environ["TPOT41_DRAFT_REQUEST_RESET"]="1"
    if a.kernel_probe:
        if a.task!="isolate" or a.oracle or a.audit_seed or a.policy!="none":
            p.error("kernel probe needs isolate without a reset policy")
        os.environ["TPOT41_DRAFT_REQUEST_RESET"]="0"
        if not a.lengths:
            a.lengths=[6144]
    if not a.lengths:
        a.lengths=([6144,131072] if a.task=="stock" else [524288,6144,131072]
                   if a.task in ("baseline","confirm") else [524288,*LENGTHS[:-1]])
    if a.oracle and (len(a.lengths)!=1 or a.task not in ("stock","baseline")):
        p.error("oracle requires stock or baseline and exactly one length")
    if a.output.exists() or (a.task=="stock" and max(a.lengths)>262144):
        p.error("a new log is required and 241bc55 stock is capped at 256K user inputs")
    sys.path.insert(0,str(a.tpot41))
    os.environ.update(baseline_env("four"))
    os.environ.update(TPOT41_INDEX_KEYS="off",TPOT41_FUSE_TARGET_ROWS="0",TPOT41_INDEX_PREFILL="0")
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env
        os.execve(sys.executable,[sys.executable,"-m","torch.distributed.run","--standalone",
                                  "--nproc-per-node=8",*sys.argv],_discover_runtime_env())
    import torch_npu
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        run(a)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
