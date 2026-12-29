"""Paired full-model prefill trials and request timelines, including warmups."""
from .benchmark_lengths import ds41_output
import os
from time import perf_counter

import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import SIZES, digest, sync
from .ds41_multi_bench import prompts_for, _agree
from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, controls


def workloads(lengths):
    for n in lengths:
        yield str(n), [n] * 8, SIZES
    if len(lengths) == 6:
        a, b, c, d, e, f = lengths
        yield "mixed", [a, f, b, e, c, d, f, a], (2, 4, 8)


def summarize(events, sizes, outputs, hits):
    rows = [dict(slot=j, length=n, hit=hit, chunks=[], packets=[], tokens=len(ids),
                 output_digest=digest(ids))
            for j, (n, ids, hit) in enumerate(zip(sizes, outputs, hits, strict=True))]
    delivered = [0] * len(rows)
    for kind, index, data, when in events:
        if kind == "packet":
            for j, (_, keep, _) in enumerate(controls(data)):
                count = min(int(keep), rows[j]["tokens"] - delivered[j])
                if count:
                    rows[j]["packets"].append([when, count])
                    delivered[j] += count
        elif kind == "chunk":
            rows[index]["chunks"].append([when, data])
        elif kind == "first":
            delivered[index] = len(data)
            rows[index]["first"] = when
        else:
            rows[index][kind] = when
    for j, row in enumerate(rows):
        if delivered[j] != row["tokens"] or not delivered[j]:
            raise RuntimeError("invalid output timeline")
        if row["hit"] != row["length"] - 128 or row["hit"]/row["length"] < .95:
            raise RuntimeError("unexpected cache hit")
        if sum(n for _, n in row["chunks"]) != 128:
            raise RuntimeError("unexpected prefill work")
        row["last"] = row["packets"][-1][0] if row["packets"] else row["first"]
    return rows


def run(e, bench, cache, graphs, root, lengths):
    origin = perf_counter()
    def now():
        return round((perf_counter()-origin)*1000, 4)

    limit = ds41_output()
    worker = DeepSeekBatch(e, cache, graphs, SIZES, fusion="both")
    graph = PrefillGraphs(e)
    sync()
    bench.record("timeline_setup", end=now(), free_gib=torch.npu.mem_get_info()[0]/2**30,
                 output_limit=limit, repeats=bench.REPS)
    expected, prompts = {}, {}
    serial = 0
    variants = ("eager128", "graph128", "graph64", "graph32")

    def trial(phase, case, keys, variant, rep):
        nonlocal serial
        serial += 1
        sizes = [n for n, _ in keys]
        ids = [prompts[key] for key in keys]
        inputs = [digest(p) for p in ids]
        width = int(variant[5:])
        for bank in worker.resident:
            bank.prefill_chunk = width
            bank.graphs = graph if variant.startswith("graph") else None
        plan = "tp8" if len(ids) == 1 else "both"
        events = []
        def observe(kind, j, data):
            if kind in ("chunk", "ready"):
                # Completion boundaries, not merely enqueue times. All arms pay
                # this instrumentation cost. Never insert a decode barrier.
                torch.npu.synchronize()
            events.append((kind, j, data, now()))
        nc = len(graph.graphs)
        sync()
        begin = now()
        result = worker.infer(dict(token_ids=ids, max_new_tokens=limit, plan=plan), observer=observe, ignore_eos=True)
        end = now()
        outputs = result["token_ids"]
        if any(len(row) != limit for row in outputs):
            raise RuntimeError("incomplete timeline request")
        rows = summarize(events, sizes, outputs, result["cache_hits"])
        errors = 0
        for row, key, actual, inp in zip(rows, keys, outputs, inputs, strict=True):
            if phase == "reference":
                expected[key] = actual
            target = expected[key]
            mismatches = abs(len(target) - len(actual)) + sum(x != y for x, y in zip(target, actual))
            row.update(input_digest=inp, reference_digest=digest(target), errors=mismatches,
                       sequence=key[1])
            errors += mismatches
        bad = _agree(e, errors != 0)
        bench.record("timeline", serial=serial, phase=phase, case=case, rep=rep,
                     variant=variant, plan=plan, begin=begin, end=end, rounds=result["rounds"],
                     captured=len(graph.graphs)-nc, bad_ranks=bad, rows=rows)

    for case, sizes, batches in workloads(lengths):
        before = now()
        if case != "mixed":
            n = sizes[0]
            for j, ids in enumerate(prompts_for(e, bench.make_pattern(e, n), 8)):
                prompts[n, j] = ids
        keys = [(n, j) for j, n in enumerate(sizes)]
        worker.load_prefixes([(root/str(n-128), prompts[n, j][:-128]) for n, j in keys])
        sync()
        bench.record("prefix_install", case=case, begin=before, end=now(), lengths=sizes)
        if case != "mixed":
            for key in keys:
                trial("reference", case, [key], "eager128", 0)
        if case == str(lengths[0]):
            for v in variants:
                for b in SIZES:
                    trial("warmup", case, keys[:b], v, 0)
            bench.record("graphs_ready", ms_by_shape={str(w):sum(t for (k, _), t in
                         graph.capture_ms.items() if k == w) for w in (32, 64, 128)},
                         free_gib=torch.npu.mem_get_info()[0]/2**30, end=now())
        else:
            for v in variants:
                trial("warmup", case, keys[:batches[0]], v, 0)
        for b in batches:
            for r in range(bench.REPS):
                for v in variants[::1 if (r+b+lengths.index(sizes[0]))%2 == 0 else -1]:
                    trial("measure", case, keys[:b], v, r+1)
    bench.record("timeline_complete", trials=serial, end=now())
