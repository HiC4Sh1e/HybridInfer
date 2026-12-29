"""Device timing for the fused TP8 graph. Requires the separate trace build."""
from .benchmark_lengths import MIN_OUTPUT, checked_batch
import ctypes
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import SIZES, set_plan, sync, digest
from hybridinfer.backends.tpot41.ascend950.ds41_batch import batch_step
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import packet_identity
from .ds41_profile import _Regions
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create, _Graph, index_modes
from .ds41_timeline import workloads

INDEX = (2,8,14,20,24,28,32,36)
NORMAL = tuple(i for i in range(40) if i not in INDEX and i != 1)


class _FusionClock(_Regions):
    def __init__(self, lanes):
        super().__init__(lanes)
        e = lanes[0]
        self.dest = torch.zeros((2,40,len(lanes),8),dtype=torch.int64,device=e.device)
        self.setters = [e.normal_attn.lib.ds41_set_attn_trace, e.target_moe.lib.ds41_set_moe_trace]
        for f in self.setters:
            f.argtypes, f.restype = [ctypes.c_void_p], None

    def layer(self, i):
        for j, f in enumerate(self.setters):
            f(self.dest[j,i].data_ptr())

    def step(self):
        self.at = 0
        for _ in range(3):
            self.mark()
        try:
            batch_step(self.lanes,shared_embed=len(self.lanes)>=4,fusion="both",trace=self)
            self.mark()
            torch.cat([e.g_out_pkt for e in self.lanes],out=self.packet.view(-1))
            if self.at!=85:
                raise RuntimeError("missing graph region")
        finally:
            for f in self.setters:
                f(None)


def capture(w, modes):
    b = len(modes)
    e = w.engine
    trace = _FusionClock(w.lanes[:b])
    try:
        for lane,m in zip(w.lanes,modes):
            set_plan(lane,m)
        w.reset(b)
        trace.step()
        sync()
        w.reset(b)
        sync()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=e.stream):
            trace.step()
        sync()
        w.graphs[b,"trace"] = _Graph(e,graph,trace.packet)
    finally:
        for lane in w.lanes:
            set_plan(lane,"tp8")
    return trace


def summarize(stamps, inner, us):
    t = stamps[:,:,0]
    if not (np.diff(t,axis=1)>0).all() or not (stamps==t[:,:,None]).all():
        raise RuntimeError("non-monotonic device stamps")
    freq = (t[-1,-1]-t[0,0])/us
    overhead = float(np.median(np.diff(t[:,:3],axis=1)))
    delta = np.maximum(np.diff(t[:,2:],axis=1)-overhead,0)/freq
    attn = delta[:,1:-1:2]
    d = dict(clock_mhz=freq,marker_us=overhead/freq,draft=delta[:,0].mean(),
             normal=attn[:,NORMAL].sum(1).mean(),engram=attn[:,1].mean(),
             indexed=attn[:,INDEX].sum(1).mean(),moe=delta[:,2:-1:2].sum(1).mean(),
             verify=delta[:,-1].mean(),total=delta.sum(1).mean())
    for j,(name,idx) in enumerate((("normal",NORMAL),("moe",tuple(range(40))))):
        raw = inner[:,j][:,idx]
        valid = (raw[...,:7]>0).all(-1) & (np.diff(raw[...,:7],axis=-1)>=0).all(-1)
        d[name+"_samples"] = float(valid.mean())
        if not valid.any():
            for part in ("front","compute","wait_local","publish","poll","finish"):
                d[name+"_"+part] = 0.
        else:
            parts = np.diff(raw[...,:7],axis=-1)[valid].mean(0)/freq*raw.shape[1]*raw.shape[2]
            for part,x in zip(("front","compute","wait_local","publish","poll","finish"),parts):
                d[name+"_"+part] = x
        if j:
            d["experts"] = raw[...,7].mean()
    return {k:round(float(v),5) for k,v in d.items()}


@torch.inference_mode()
def run(model_dir, bench):
    _,mixed,_ = list(workloads(bench.LENGTHS))[-1]
    ns = bench.STEPS
    if not 16<=ns<=64 or len(set(mixed))!=6:
        raise ValueError("expected 16..64 samples and the six-length suite")
    w = create(dict(model_dir=model_dir,prefill_graph=True,
                    batch_kernel="stock", batch_long_index="v11", variants=("v11", "v14"),
                    mixed_profiles=[mixed[:b] for b in (2,4,8)]))
    e = w.engine
    root = Path(os.environ["DS41_CACHE"])
    try:
        ids = {n:prompts_for(e,bench.make_pattern(e,n),8) for n in set(mixed)}
        bench.record("clock_ready", kv=w.kv_stats(),steps=ns)
        for case,sizes in (("6K",[6144]*8),("512K",[524288]*8),("mixed",mixed)):
            prompts = [ids[n][i] for i,n in enumerate(sizes)]
            handles = w.load_prefixes([(root/str(n-128),p[:-128]) for n,p in zip(sizes,prompts)])
            req = dict(prefix_ids=handles,suffix_ids=[p[-128:] for p in prompts],max_new_tokens=MIN_OUTPUT)
            result = w.infer(req,ignore_eos=True)
            bench.record("clock_prompt", output_tokens=MIN_OUTPUT,case=case,inputs=list(map(digest,prompts)),
                         outputs=list(map(digest,checked_batch(result, len(prompts)))),hits=result["cache_hits"])
            for b in SIZES:
                w.replay(b,4)
                ref,ms,_ = w.replay(b,ns)
                h,tokens = packet_identity(ref)
                if b==1:
                    bench.record("clock_one",case=case,ms=ms,digest=h,tokens=tokens)
                    continue
                tr = capture(w,index_modes(sizes[:b]))
                w.replay(b,4,"trace")
                g = w.reset(b,"trace")
                clocks = tr.data.new_empty((ns,*tr.data.shape))
                inner = tr.dest.new_empty((ns,*tr.dest.shape))
                pk = tr.packet.new_empty((ns,*tr.packet.shape))
                sync()
                start = perf_counter()
                for j in range(ns):
                    g.graph.replay()
                    clocks[j].copy_(tr.data)
                    inner[j].copy_(tr.dest)
                    pk[j].copy_(tr.packet)
                torch.npu.synchronize()
                us = (perf_counter()-start)*1e6
                bench.healthy(e)
                bad = _agree(e,h!=packet_identity(pk.cpu().numpy())[0])
                stamps,values = clocks.cpu().numpy(),inner.cpu().numpy()
                row = summarize(stamps,values,us)
                np.savez_compressed(bench.OUT/f"fused-{case}-{b}-{e.rank}.npz",
                                    ticks=stamps[:,:,0],inner=values,us=us)
                keys = sorted(row)
                summary = torch.tensor([row[k] for k in keys],device=e.device,dtype=torch.float32)
                ranks = summary.new_zeros((8,len(keys)))
                ranks[e.rank].copy_(summary)
                dist.all_reduce(ranks)
                bench.record("clock_regions",case=case,batch=b,tokens=tokens,ms=ms,
                             bad_ranks=bad,digest=h,rank_metrics=[
                                 dict(zip(keys,r.cpu().tolist())) for r in ranks])
                if bad:
                    raise RuntimeError("profiling changed outputs")
        bench.record("clock_complete")
    finally:
        w.close()
