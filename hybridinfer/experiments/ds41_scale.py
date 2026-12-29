"""Paired stock vs selected multibatch graph. No change to B1 or serial prefill."""
from .benchmark_lengths import MIN_OUTPUT
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, SIZES, digest, sync
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import packet_identity
from hybridinfer import create
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls, index_modes, single_plan
from .ds41_timeline import workloads


def arms(rep):
    return ("stock","tuned") if rep % 2 or not rep else ("tuned","stock")


def milestones(packets, first, stamps, limit):
    counts = np.cumsum(controls(np.stack(packets))[...,1], axis=0)+1
    if np.any(counts[-1] < limit):
        raise RuntimeError("truncated output")
    marks = [[stamps[int(np.searchsorted(counts[:,j], limit*k//4))]
              for k in range(1,5)] for j in range(len(first))]
    tpot = [(q[-1]-f)/(limit-1) for q,f in zip(marks,first)]
    return marks,tpot


@torch.inference_mode()
def run(model_dir, bench):
    root = Path(os.environ["DS41_CACHE"])
    kernel,_,options = os.environ["DS41_OPTIONS"].partition(",")
    reference = kernel == "reference"
    check_only = os.environ.get("DS41_STAGE") == "batch_check"
    singles_only = os.environ.get("DS41_STAGE") == "batch_single"
    if reference and (check_only or singles_only):
        raise ValueError("candidate kernel required")
    if reference:
        kernel = "stock"
    variant,_,minimum = options.partition(",")
    variant = variant or "v11"
    threshold = int(minimum or 65536)
    scenes = list(workloads(bench.LENGTHS))
    mixed = scenes[-1][1]
    if len(set(mixed)) != 6 or bench.REPS < 3 or not 16 <= bench.STEPS <= 64:
        raise ValueError("expected six lengths, >=3 repeats, 16..64 replays")
    origin = perf_counter()

    def now():
        return round((perf_counter()-origin)*1000, 4)

    w = create(dict(model="ds41", backend="tpot41", mode="batch", model_dir=model_dir,
                    prefill_graph=True, batch_kernel=kernel,
                    variants=("v11","v14","v19") if singles_only else ("v11","v14"),
                    batch_long_index=variant, batch_index_min_tokens=threshold,
                    mixed_profiles=[mixed[:b] for b in (2,4,8)]))
    e = w.engine
    pool = e.journal.paged.pool
    try:
        if reference or singles_only:
            scenes = [(c,lengths,(1,)) for c,lengths,_ in scenes if c != "mixed"]
        ids = {n: prompts_for(e,bench.make_pattern(e,n),8) for n in set(mixed)}
        plans = {}
        for case,sizes,batches in scenes:
            for b in batches:
                plans[case,b,"stock"] = ("auto" if b == 1 else
                                          w.capture_index_plan(index_modes(sizes[:b]),fusion="both"))
                plans[case,b,"tuned"] = "auto"
                if singles_only:
                    plans[case,b,"stock"] = single_plan(sizes[0],("v11","v14"))
        w.unpin()
        bench.record("scale_ready", output_limit=MIN_OUTPUT, reference=reference, kernel=w.batch_kernel, batch_long_index=variant, batch_index_min_tokens=threshold, reps=bench.REPS, steps=bench.STEPS,
                     check_only=check_only, singles_only=singles_only,
                     kv=w.kv_stats(), end=now(), free_gib=torch.npu.mem_get_info()[0]/2**30)
        gold, outputs = {}, {}

        def request(b, arm, rep, limit=MIN_OUTPUT):
            sync()
            for slot,n in zip(pool.slots,sizes):
                slot.trim(BASE+n)
            plan = plans.get((case,b,arm),"auto")
            req = dict(prefix_ids=handles[:b], suffix_ids=[p[-128:] for p in prompts[:b]],
                       max_new_tokens=limit, plan=plan)
            first, stamps, packets, prefill = [], [], [], []

            def observe(tag,j,data):
                if tag == "first":
                    first.append(now())
                elif tag == "packet":
                    stamps.append(now())
                    packets.append(data)
                else:
                    prefill.append((tag,j,data,now()))

            sync()
            t0 = now()
            res = w.infer(req,observer=observe,ignore_eos=True)
            end = now()
            out = res["token_ids"]
            if res["cache_hits"] != [n-128 for n in sizes[:b]] or any(len(row)!=limit for row in out):
                raise RuntimeError("invalid length or prefix")
            hashes = list(map(digest,out))
            prefix = [digest(row[:64]) for row in out]
            bad = _agree(e,hashes != outputs.setdefault((case,b,limit),hashes)
                         or [digest(row[:MIN_OUTPUT]) for row in out] != outputs[case,8,MIN_OUTPUT][:b])
            marks,tpot = milestones(packets,first,stamps,limit)
            bench.record("scale_request", case=case, batch=b, arm=arm, rep=rep, plan=plan, limit=limit,
                         phase="measure" if rep else "warmup", begin=t0, end=end, first=first,
                         quartiles=marks, prefill=prefill, stamps=stamps, rounds=len(stamps),
                         kept=controls(np.stack(packets))[...,1].T.tolist(),
                         hits=res["cache_hits"], tpot=tpot, throughput=b*limit*1000/(end-t0),
                         output=hashes, first64=prefix, first1024=[digest(row[:MIN_OUTPUT]) for row in out], eos=[row.count(e.eos_id) for row in out],
                         bad_ranks=bad)
            if bad:
                raise RuntimeError("output differs")

        # Complete all short comparisons before starting the longer runs.
        for long in ((False,) if reference or check_only else (False, True)):
            for case,sizes,batches in scenes:
                if long and case not in (("262144","524288") if singles_only else ("mixed","524288")):
                    continue
                prompts = [ids[n][i] for i,n in enumerate(sizes)]
                start = now()
                handles = w.load_prefixes([(root/str(n-128),p[:-128]) for n,p in zip(sizes,prompts)])
                sync()
                bench.record("scale_install", case=case, lengths=sizes, inputs=list(map(digest,prompts)),
                             long=long, begin=start, end=now(), kv=w.kv_stats())
                for arm in arms(0):
                    request(8,arm,0)
                if long:
                    for b in ((1,) if singles_only else SIZES if case == "mixed" else (8,)):
                        for arm in arms(1 if case == "mixed" else 2):
                            request(b,arm,1,32768)
                    continue
                for b in batches:
                    for rep in range(bench.REPS+1):
                        for order,arm in enumerate(arms(rep)):
                            plan = plans[case,b,arm]
                            start = now()
                            pk,ms,lat = w.replay(b,bench.STEPS,plan)
                            h,count = packet_identity(pk)
                            bad = _agree(e,h != gold.setdefault((case,b),h))
                            bench.record("scale_replay", case=case, batch=b, arm=arm, rep=rep,
                                         plan=plan, order=order, begin=start, end=now(), ms=ms,
                                         digest=h, tokens=count, intervals=lat, bad_ranks=bad)
                            if bad:
                                raise RuntimeError("packet differs")
                for b in batches:
                    for rep in range(1,4):
                        for arm in arms(rep):
                            request(b,arm,rep)
                bench.record("scale_done", case=case,end=now())
        from .ds41_scale_probe import probe
        if hasattr(e.target_moe.lib, "project_ffn_tp8_dual"):
            probe(w,bench)
        bench.record("scale_complete", end=now())
    finally:
        w.close()
