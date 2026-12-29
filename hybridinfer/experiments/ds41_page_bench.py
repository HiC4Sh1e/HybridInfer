"""Contiguous versus page-backed DS41. Separate admission timing from decode replay."""
from .benchmark_lengths import ds41_output
import gc
import os
from time import perf_counter

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import (BASE, SIZES, PrefixKV, _capture, capture_variants, digest, set_plan, sync)
from .ds41_chunk_check import _boundary
from .ds41_multi_bench import _agree, prompts_for
from hybridinfer.backends.tpot41.ascend950.ds41_pages import attach
from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, controls
from .ds41_timeline import summarize, workloads


def plans(ns):
    if len(ns) == 1:
        return "v14" if ns[0] <= 16384 else "v11"
    return tuple("v13" if n <= 16384 else "v11" for n in ns)


def capture(worker, lengths):
    plans_by_batch = {}
    for case, sizes, batches in workloads(lengths):
        for b in batches:
            p = plans(sizes[:b])
            plans_by_batch[case, b] = p if b == 1 else worker.capture_index_plan(p)
    return plans_by_batch


def packet_identity(pk):
    from hashlib import sha256
    ctl = controls(pk)
    if (np.any(ctl[..., 1] < 1) or np.any(ctl[..., 1] > 6)
            or np.any(ctl[..., 2] + 1 != ctl[..., 1])):
        raise RuntimeError("invalid acceptance counters")
    data = np.concatenate([ctl.astype(np.int64), pk[..., 4:]], axis=-1)
    return sha256(data.tobytes()).hexdigest(), int(ctl[..., 1].sum())


def fingerprint(lane, pos, anchor):
    from hashlib import sha256
    data = _boundary(lane, pos-128, pos, anchor)
    return {name: sha256(v.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            for name, v in data.items()}


def run(e, bench, cache, graphs, root, lengths):
    origin = perf_counter()

    def now():
        return round(1000*(perf_counter()-origin), 4)

    steps, reps = bench.STEPS, bench.REPS
    if reps < 3 or len(lengths) != 6:
        raise ValueError("use six lengths and at least three samples")
    prefill = PrefillGraphs(e)
    primary, reference, packets, signatures, prompts = {}, {}, {}, {}, {}
    serial = 0
    limit = ds41_output()

    def phase(worker, kind):
        nonlocal serial
        is_page = kind == "paged"
        modes = capture(worker, lengths)
        sync()
        bench.record("pages_setup", output_limit=limit, kind=kind, end=now(), steps=steps, repeats=reps,
                     free_gib=torch.npu.mem_get_info()[0]/2**30, kv=worker.kv_stats())
        for case, ns, batches in workloads(lengths):
            start = now()
            if not is_page and case != "mixed":
                for j, ids in enumerate(prompts_for(e, bench.make_pattern(e, ns[0]), 8)):
                    prompts[ns[0], j] = ids
            keys = [(n, j) for j, n in enumerate(ns)]
            hashes = [digest(prompts[k]) for k in keys]
            handles = worker.load_prefixes([(root/str(n-128), prompts[n, j][:-128]) for n,j in keys])
            sync()
            before = worker.kv_stats()
            bench.record("prefix_install", case=case, kind=kind, begin=start, end=now(),
                         lengths=ns, kv=before, free_gib=torch.npu.mem_get_info()[0]/2**30)

            def trial(label, subset, rep=0, fast=False):
                nonlocal serial
                serial += 1
                b = len(subset)
                query = [prompts[k] for k in subset]
                plan = modes[case,b] if fast else ("tp8" if b==1 else "both")
                request = dict(max_new_tokens=limit, plan=plan)
                if fast:
                    request.update(prefix_ids=handles[:b], suffix_ids=[p[-128:] for p in query])
                else:
                    request["token_ids"] = query
                events, state = [], {}
                for bank in worker.resident:
                    bank.graphs = None if label=="reference" else prefill
                    bank.prefill_chunk = 128
                def observe(tag, j, data):
                    if tag in ("chunk", "ready"):
                        torch.npu.synchronize()
                    events.append((tag, j, data, now()))
                    if tag == "first" and label in ("reference", "warmup"):
                        pos, anchor, _, _ = worker.starts[j]
                        state[j] = fingerprint(worker.lanes[j], pos, anchor)
                sync()
                nc = len(prefill.graphs)
                begin = now()
                result = worker.infer(request, observer=observe, ignore_eos=True)
                end = now()
                output = result["token_ids"]
                if any(len(row) != limit for row in output):
                    raise RuntimeError("incomplete page request")
                rows = summarize(events, [n for n,j in subset], output, result["cache_hits"])
                failures, changed = 0, []
                for j,(key,row,ids) in enumerate(zip(subset, rows, output, strict=True)):
                    if label == "reference":
                        reference[key] = ids
                        signatures[key] = state[j]
                    target = reference[key]
                    if j in state:
                        changed += [f"{j}/{k}" for k,v in state[j].items() if signatures[key][k] != v]
                    count = abs(len(target)-len(ids)) + sum(a!=b for a,b in zip(target,ids))
                    failures += count
                    row.update(errors=count, sequence=key[1], input_digest=hashes[key[1]],
                               reference_digest=digest(target))
                bad = _agree(e, bool(failures))
                state_bad = _agree(e, bool(changed))
                bench.record("timeline", serial=serial, phase=label, case=case, rep=rep, kind=kind,
                             variant="eager128" if label=="reference" else "graph128",
                             prefix_handles=fast, plan=plan, begin=begin, end=end,
                             rounds=result["rounds"], captured=len(prefill.graphs)-nc,
                             bad_ranks=bad, bad_states=state_bad,
                             state_fields=sum(map(len, state.values())),
                             local_diff=changed[:12], rows=rows)
                if label == "measure":
                    primary[kind,case,b,rep] = (bad, state_bad)

            if not is_page and case != "mixed":
                for key in keys:
                    trial("reference", [key])
            # Inspect all eight lanes after installing the same snapshots, off the timer.
            trial("warmup", keys)
            for b in batches:
                subset = keys[:b]
                for rep in range(1,reps+1):
                    trial("measure", subset, rep, fast=is_page)
                base = "tp8" if b == 1 else "both"
                for rep in range(1,reps+1):
                    tests = [("base",base), ("tuned",modes[case,b])]
                    for path,mode in tests[::1 if rep%2 else -1]:
                        begin = now()
                        pk, ms, lat = worker.replay(b, steps, mode)
                        end = now()
                        identity, count = packet_identity(pk)
                        gold = packets.setdefault((case,b),identity)
                        bad = _agree(e, identity != gold)
                        ctl = controls(pk)
                        bench.record("page_replay", kind=kind, case=case, batch=b, rep=rep, path=path,
                                     plan=mode, begin=begin, end=end, ms=ms, steps=steps, tokens=count,
                                     digest=identity, bad_ranks=bad, intervals=lat,
                                     committed=ctl[...,1].tolist())
            sync()
            after = worker.kv_stats()
            bench.record("pages_end", case=case, kind=kind, kv=after, end=now())
        worker.starts.clear()
        worker.resident = ()
        worker.graphs.clear()
        worker.cache.invalidate()
        worker.lanes.clear()
        e._ds41_workspace.clear()

    # Hold the index implementation constant for both cross-layout comparisons.
    graphs.update(capture_variants(e, ("v11","v14")))
    phase(DeepSeekBatch(e, cache, graphs, SIZES, fusion="both"), "contiguous")
    sync()
    graphs.clear()
    e.npu_graph = None
    gc.collect()
    torch.npu.empty_cache()
    pool = attach(e, capability=getattr(e, "_vmm_capability", None))
    try:
        set_plan(e, "tp8")
        e.npu_graph = _capture(e)
        singles = {"tp8":e.npu_graph, **capture_variants(e, ("v11","v14"))}
        phase(DeepSeekBatch(e, PrefixKV(e, cache.identity), singles, SIZES, fusion="both"), "paged")
        sync()
        bench.record("pages_complete", trials=serial, measured=len(primary), end=now())
    finally:
        pool.close()
