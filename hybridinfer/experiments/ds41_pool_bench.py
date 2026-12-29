"""TP8 KV pool, identical graph controls, and real fixed-output decode."""
from .benchmark_lengths import MIN_OUTPUT
import gc
import os
from time import perf_counter

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, SIZES, PrefixKV, _capture, capture_variants, digest, set_plan, sync
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import packet_identity, plans
from hybridinfer.backends.tpot41.ascend950.ds41_pages import attach
from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, controls
from .ds41_timeline import workloads


def run(e, bench, cache, graphs, root, lengths):
    if lengths != [6144, 16384, 65536, 131072, 262144, 524288]:
        raise ValueError("expected all six DS41 lengths")
    batches = [int(b) for b in os.getenv("DS41_BATCHES", "1,2,4,8").split(",")]
    option = os.getenv("DS41_OPTIONS", "full")
    if option not in ("full", "short", "repeat") or any(b not in SIZES for b in batches):
        raise ValueError("invalid pool experiment")
    clock = perf_counter()
    def now():
        return round((perf_counter()-clock)*1000, 4)
    prefill = PrefillGraphs(e)
    prompts = {n: prompts_for(e, bench.make_pattern(e,n), 8) for n in lengths}
    mixed = list(workloads(lengths))[-1][1]
    cases = [("short", [6144]*8), ("long", [524288]*8), ("mixed", mixed)]
    gold, outputs = {}, {}
    pool = None
    graphs.clear()
    e.npu_graph = None
    gc.collect()
    torch.npu.empty_cache()
    bench.record("pool_setup", output_limit=MIN_OUTPUT, batches=batches, option=option, reps=bench.REPS,
                 steps=bench.STEPS, lengths=lengths, mixed=mixed, end=now())

    def phase(kind):
        singles = {"tp8": e.npu_graph}
        singles.update(capture_variants(e, ("v11","v14")))
        bank = PrefixKV(e, cache.identity, prefill_chunk=128, graphs=prefill)
        w = DeepSeekBatch(e, bank, singles, SIZES, fusion="both")
        chosen = {}
        for name, ns in cases:
            for b in SIZES:
                plan = plans(ns[:b])
                chosen[name,b] = plan if b == 1 else w.capture_index_plan(plan)
        sync()
        bench.record("pool_ready", kind=kind, kv=w.kv_stats(), end=now(),
                     free_gib=torch.npu.mem_get_info()[0]/2**30)

        for name, ns in cases:
            ids = [prompts[n][j] for j,n in enumerate(ns)]
            inp = [digest(p) for p in ids]
            begin = now()
            handles = w.load_prefixes([(root/str(n-128), p[:-128]) for n,p in zip(ns,ids)])
            sync()
            bench.record("pool_install", kind=kind, case=name, begin=begin, end=now(),
                         lengths=ns, inputs=inp, kv=w.kv_stats())

            def request(b, limit, window, plan, rep):
                # Restore the same page coverage before comparing mapping policies.
                sync()
                for s,n in zip(pool.slots,ns):
                    s.trim(BASE+n)
                before = w.kv_stats()
                req = dict(prefix_ids=handles[:b], suffix_ids=[p[-128:] for p in ids[:b]],
                           max_new_tokens=limit, plan=plan)
                first, stamps, packets, changes = [], [], [], []
                last_maps = pool.maps
                def observe(tag,j,data):
                    nonlocal last_maps
                    if tag == "first":
                        first.append(now())
                    elif tag == "packet":
                        stamps.append(now())
                        packets.append(data)
                    if pool.maps != last_maps:
                        changes.append((len(packets), now(), pool.maps-last_maps, pool.alloc_calls,
                                        round(pool.map_ms,4), round(pool.alloc_ms,4)))
                        last_maps = pool.maps
                sync()
                t0 = now()
                res = w.infer(req, observer=observe, ignore_eos=True, decode_window=window)
                end = now()
                out = res["token_ids"]
                if (res["cache_hits"] != [n-128 for n in ns[:b]]
                        or any(len(row)!=limit for row in out)):
                    raise RuntimeError("length or hit mismatch")
                hashes = [digest(row) for row in out]
                prefix = [digest(row[:64]) for row in out]
                bad = _agree(e, hashes != outputs.setdefault((name,b,limit), hashes)
                             or [digest(row[:MIN_OUTPUT]) for row in out] != outputs[name,8,MIN_OUTPUT][:b])
                ctr = controls(np.stack(packets))
                counts = np.cumsum(ctr[...,1], axis=0)+1
                intervals = np.diff([first[0]]+stamps)
                marks = [[stamps[int(np.searchsorted(counts[:,j], limit*k//4))]
                          for k in range(1,5)] for j in range(b)]
                tpot = [(q[-1]-f)/(limit-1) for q,f in zip(marks,first)]
                bench.record("pool_request", case=name, kind=kind, plan=plan, batch=b, tokens=limit,
                             rep=rep, window=window, phase="measure" if rep else "warmup",
                             begin=t0, first=first, quartiles=marks, end=end,
                             packet_ms=np.percentile(intervals,[50,95,99,100]).tolist(),
                             n_packets=len(stamps), last_pos=ctr[-1,:,0].tolist(), changes=changes,
                             hits=res["cache_hits"], before=before, after=w.kv_stats(), tpot=tpot,
                             throughput=b*limit*1000/(end-t0), output=hashes, first64=prefix, first1024=[digest(row[:MIN_OUTPUT]) for row in out],
                             eos=[row.count(e.eos_id) for row in out], bad_ranks=bad)
                if bad:
                    raise RuntimeError("fixed-output mismatch")

            request(8,MIN_OUTPUT,0,chosen[name,8],0)
            for b in SIZES:
                paths = [("base","tp8" if b == 1 else "both"), ("tuned",chosen[name,b])]
                for rep in range(bench.REPS+1):
                    for label, plan in paths[::1 if rep%2 or not rep else -1]:
                        start = now()
                        pk,ms,lat = w.replay(b,bench.STEPS,plan)
                        h,count = packet_identity(pk)
                        bad = _agree(e, h != gold.setdefault((name,b),h))
                        bench.record("pool_replay", case=name, kind=kind, batch=b, path=label,
                                     rep=rep, phase="measure" if rep else "warmup", plan=plan,
                                     tokens=count, ms=ms, begin=start, end=now(), intervals=lat,
                                     digest=h, bad_ranks=bad)
                        if bad:
                            raise RuntimeError("packet mismatch")
            if name == "mixed" and option != "short":
                for b in batches:
                    if kind == "keys" and b != 8:
                        continue
                    plan = chosen[name,b]
                    request(b,MIN_OUTPUT,0,plan,0)
                    # A 32K untruncated decode for each lane, including after EOS.
                    request(b,32768,0,plan,1)
                    if b == 8 and kind != "keys":
                        request(b,32768,2048,plan,1)
        sync()
        w.graphs.clear()
        w.lanes.clear()
        w.starts.clear()
        w.resident = ()
        e._ds41_workspace.clear()
        sync()

    try:
        for kind in (("pool","demand","keys") if option != "repeat" else ("demand","pool")):
            begin = now()
            old = pool
            pool = attach(e, page_mib=16, capability=e._vmm_capability,
                          max_slots=None if kind=="demand" else 8, private_keys=kind=="keys")
            pool.nested = True
            if old is not None:
                old.close()
            sync()
            bench.record("pool_alloc", kind=kind, begin=begin, end=now(), kv=pool.stats())
            # Touch each field's last position and verify the 1M virtual range on every rank.
            if kind == "pool":
                slot = e.journal.paged
                slot.ensure(1 << 20)
                idx = [(f.end(1 << 20)//2)-1 for f in slot.layout.fields]
                for i in idx:
                    slot.bank[i].fill_(7)
                sync()
                bad = _agree(e, not all(slot.bank[i].item() == 7 for i in idx))
                bench.record("pool_boundary", bad_ranks=bad, end=now(), kv=pool.stats())
                if bad:
                    raise RuntimeError("1M addressing failed")
                slot.trim(BASE)
            set_plan(e, "tp8")
            e.npu_graph = _capture(e)
            phase(kind)
            e.npu_graph = None
            gc.collect()
            torch.npu.empty_cache()
        bench.record("pool_complete", end=now())
    finally:
        if pool is not None:
            pool.close()
