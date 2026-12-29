"""Resident page-size and alias control. Warm every measured plan separately."""
from .benchmark_lengths import MIN_OUTPUT
import gc
from time import perf_counter

import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import PrefixKV, SIZES, _capture, capture_variants, digest, set_plan, sync
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import capture, packet_identity
from hybridinfer.backends.tpot41.ascend950.ds41_pages import attach
from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, controls


def run(e, bench, cache, graphs, root, lengths):
    if lengths != [6144, 65536, 524288] or bench.REPS < 3:
        raise ValueError("expected 6K, 64K, 512K and at least three repeats")
    start = perf_counter()
    def now():
        return round((perf_counter()-start)*1000,4)
    prefill = PrefillGraphs(e)
    prompts = {n: prompts_for(e,bench.make_pattern(e,n),8) for n in lengths}
    targets, gold = {}, {}
    pool = None
    capability = e._vmm_capability
    configs = (("dense",0,False), ("p2",2,True), ("p16",16,True),
               ("private2",2,False), ("p2repeat",2,True))
    bench.record("sweep_setup", repeats=bench.REPS, steps=bench.STEPS, configs=configs, end=now())

    def phase(kind, singles):
        bank = PrefixKV(e, cache.identity, prefill_chunk=128, graphs=prefill)
        worker = DeepSeekBatch(e, bank, singles, SIZES, fusion="both")
        plans = capture(worker, lengths)
        for n in lengths:
            ids = prompts[n]
            start_install = now()
            handles = worker.load_prefixes([(root/str(n-128), p[:-128]) for p in ids])
            sync()
            bench.record("sweep_install", kind=kind, length=n, begin=start_install,
                         end=now(), kv=worker.kv_stats(), free_gib=torch.npu.mem_get_info()[0]/2**30)
            def request(label,b,rep):
                request = dict(prefix_ids=handles[:b], suffix_ids=[p[-128:] for p in ids[:b]],
                               max_new_tokens=MIN_OUTPUT, plan=plans[str(n),b])
                events = []
                def observe(tag,j,data):
                    if tag in ("first","packet"):
                        events.append((tag,j,now()))
                sync()
                begin = now()
                result = worker.infer(request, observer=observe, ignore_eos=True)
                end = now()
                out = result["token_ids"]
                if any(len(v)!=MIN_OUTPUT for v in out) or result["cache_hits"]!=[n-128]*b:
                    raise RuntimeError("unexpected sweep length or prefix")
                hashes = [digest(v) for v in out]
                baseline = targets.setdefault(n,hashes)
                bad = _agree(e, hashes!=baseline[:b])
                first = events[0][2]
                bench.record("sweep_request", tokens=MIN_OUTPUT, kind=kind, length=n, batch=b, rep=rep, phase=label,
                             plan=request["plan"], begin=begin, end=end, bad_ranks=bad,
                             first=first, last=events[-1][2], packets=[v for k,j,v in events if k=="packet"],
                             input_digest=[digest(p) for p in ids[:b]], output_digest=hashes)
            request("warmup",8,0)
            for b in SIZES:
                cases = [("base","tp8" if b==1 else "both"),("tuned",plans[str(n),b])]
                for rep in range(bench.REPS+1):
                    for path,plan in cases[::1 if rep%2 or not rep else -1]:
                        begin = now()
                        pk,ms,lat = worker.replay(b, bench.STEPS, plan)
                        end = now()
                        h,count = packet_identity(pk)
                        bad = _agree(e, h!=gold.setdefault((n,b),h))
                        bench.record("sweep_replay", kind=kind, length=n, batch=b, path=path,
                                     plan=plan, rep=rep, phase="measure" if rep else "warmup",
                                     steps=bench.STEPS, tokens=count, committed=controls(pk)[...,1].tolist(),
                                     begin=begin, end=end, ms=ms, digest=h, bad_ranks=bad, intervals=lat)
            # The B1 request runs last because it replaces the eight prepared states.
            for rep in range(1,bench.REPS+1):
                request("measure",1,rep)
            sync()
            bench.record("sweep_end", kind=kind, length=n, end=now(), kv=worker.kv_stats())
        worker.graphs.clear()
        worker.lanes.clear()
        worker.starts.clear()
        worker.resident = ()
        e._ds41_workspace.clear()
        sync()

    try:
        for label,mib,share in configs:
            if mib:
                old = pool
                pool = attach(e, page_mib=mib, capability=capability, share=share)
                if old is not None:
                    old.close()
                set_plan(e,"tp8")
                e.npu_graph = _capture(e)
                graphs["tp8"] = e.npu_graph
            graphs.update(capture_variants(e, ("v11","v14")))
            phase(label,graphs)
            graphs.clear()
            e.npu_graph = None
            gc.collect()
            torch.npu.empty_cache()
        bench.record("sweep_complete",end=now())
    finally:
        if pool is not None:
            pool.close()
