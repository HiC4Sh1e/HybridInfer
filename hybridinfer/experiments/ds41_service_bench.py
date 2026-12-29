"""Factory-level second run. Hold the allocator fixed while varying mixed decode graphs."""
from .benchmark_lengths import MIN_OUTPUT, checked_batch
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest, sync
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import packet_identity
from hybridinfer.backends.tpot41.ascend950.ds41_pages import PagePool, reserve_collective
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create, controls
from .ds41_timeline import workloads


@torch.inference_mode()
def run(model_dir, bench):
    root = Path(os.environ["DS41_CACHE"])
    sizes = (2,4,8)
    _, mixed, _ = list(workloads(bench.LENGTHS))[-1]
    if len(set(mixed)) != 6 or bench.REPS < 3 or not 1 <= bench.STEPS <= 32:
        raise ValueError("need six lengths, 3+ repetitions and 1-32 rounds")
    begin = perf_counter()
    w = create(dict(model_dir=model_dir, prefill_graph=True, prefill_chunk=128,
                    batch_kernel="stock", batch_long_index="v11", variants=("v11", "v14"),
                    mixed_profiles=[mixed[:b] for b in sizes]))
    e = w.engine
    pool = e.journal.paged.pool
    def now():
        return round((perf_counter()-begin)*1000,4)
    try:
        sync()
        initial = w.kv_stats()
        free = torch.npu.mem_get_info()[0]
        bench.record("service_ready", ms=now(), kv=initial, free_bytes=free, mixed=mixed,
                     steps=bench.STEPS, repeats=bench.REPS, capacity=e.journal.cap)
        if (initial["pool_pages"], initial["physical_pages"], e.journal.cap) != (298,8,1<<20):
            raise RuntimeError("invalid startup budget")
        # Exercise the same fail-fast initializer against actual remaining HBM.
        # No stress allocation if even one rank has space for the second pool.
        needed = pool.layout.budget(8,0)*pool.layout.page
        if not _agree(e,free >= needed):
            trial = PagePool(pool.layout,pool.vm)
            try:
                reserve_collective(trial,e.device,8,0)
            except MemoryError:
                bench.record("service_rejected", requested=needed, available=free,
                             mapped=len(trial.refs), held=len(trial.free))
            else:
                trial.close()
                raise RuntimeError("unexpected successful reservation")
        ids = {n: prompts_for(e,bench.make_pattern(e,n),8) for n in set(mixed)}
        # Load one persistent prefix directly. Full token_ids must take the
        # replication path, even when the snapshot API has not populated siblings.
        length = max(mixed)
        w.cache.load(root/str(length-128), ids[length][0][:-128])
        result = w.infer(dict(token_ids=ids[length],max_new_tokens=MIN_OUTPUT),ignore_eos=True)
        stat = w.kv_stats()
        bench.record("service_pin", ms=now(), kv=stat, hits=result["cache_hits"],
                     inputs=[digest(p) for p in ids[length]], output_tokens=MIN_OUTPUT, outputs=[digest(p) for p in checked_batch(result, 8)])
        if stat["aliases"] != 700 or result["cache_hits"] != [length-128]*8:
            raise RuntimeError("shared prefix not replicated")
        w.unpin()
        if w.kv_stats()["physical_pages"] != 8:
            raise RuntimeError("unpin left stale pages")

        paths = [ids[n][i] for i,n in enumerate(mixed)]
        handles = w.load_prefixes([(root/str(n-128),p[:-128]) for n,p in zip(mixed,paths)])
        sync()
        bench.record("service_mixed", ms=now(), kv=w.kv_stats(), inputs=[digest(p) for p in paths])
        for b in sizes:
            gold = None
            req = dict(prefix_ids=handles[:b], suffix_ids=[p[-128:] for p in paths[:b]])
            short = w.infer(dict(req,max_new_tokens=MIN_OUTPUT),ignore_eos=True)
            outputs = [digest(row) for row in checked_batch(short, b)]
            automatic = w.reset(b)
            graph = next(name for (size,name),item in w.graphs.items() if size==b and item is automatic)
            bench.record("service_dispatch", batch=b, output_tokens=MIN_OUTPUT, ms=now(), graph=graph, outputs=outputs,
                         hits=short["cache_hits"], kv=w.kv_stats())
            for other in ("both","both_v11"):
                for rep in range(bench.REPS+1):
                    for plan in [other,"auto"][::1 if rep%2 or not rep else -1]:
                        t0 = now()
                        pk,ms,lat = w.replay(b,bench.STEPS,plan)
                        h,count = packet_identity(pk)
                        if gold is None:
                            gold = h
                        bad = _agree(e,h!=gold)
                        bench.record("service_replay", batch=b, baseline=other, plan=plan,
                                     rep=rep, phase="measure" if rep else "warmup", tokens=count,
                                     digest=h, ms=ms, intervals=lat, bad_ranks=bad, begin=t0, end=now())
                        if bad:
                            raise RuntimeError("mixed graph mismatch")
        # Long control run keeps allocation mode fixed and disables per-lane tuning.
        times,pk = [],[]
        def observe(event,index,value):
            if event == "first" and index==0:
                times.append(now())
            elif event == "packet":
                times.append(now())
                pk.append(value)
        sync()
        start = now()
        result = w.infer(dict(req,plan="both",max_new_tokens=32768),observer=observe,ignore_eos=True)
        end = now()
        counts = np.cumsum(controls(np.stack(pk))[...,1],axis=0)+1
        last = [times[np.searchsorted(col,32768)+1] for col in counts.T]
        rows = result["token_ids"]
        if not all(len(row)==32768 for row in rows):
            raise RuntimeError("truncated control")
        bench.record("service_long", batch=8, plan="both", begin=start, first=times[0], end=end,
                     last=last, tpot=[(t-times[0])/32767 for t in last], rounds=len(pk),
                     hits=result["cache_hits"], outputs=[digest(row) for row in rows],
                     kv=w.kv_stats(), throughput=8*32768*1000/(end-start))

        # Artificial long position for operational range testing only. Duplicate
        # populated rows without treating this bank as a numerical reference.
        w.unpin()
        w.load_prefixes([(root/str(length-128),ids[length][0][:-128])])
        w.prepare([ids[length][0]])
        pos,anchor,state,tails = w.starts[0]
        last_pos = e.stop_pos-6*4
        e.journal.paged.ensure(e.journal.cap)
        for layer in e.model.layers:
            a = layer.attn
            if a.produce:
                for field in (a.keys,a.kv):
                    lo,hi = pos//a.r,last_pos//a.r
                    field[:,lo:hi].copy_(field[:,:hi-lo])
        w.starts[0] = last_pos,anchor,state,tails
        sync()
        digests = [packet_identity(w.replay(1,4,mode)[0])[0] for mode in ("tp8","v11")]
        bench.record("service_boundary", synthetic=True, position=last_pos, packets=4,
                     bad_ranks=_agree(e,digests[0]!=digests[1]), kv=w.kv_stats())
    finally:
        w.close()
    bench.record("service_closed", end=now(), kv=pool.stats())
