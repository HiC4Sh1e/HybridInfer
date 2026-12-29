"""Separate eager direct-write savings from graph replay. B1 at every stage."""
from .benchmark_lengths import MIN_OUTPUT
from time import perf_counter

import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest, prefill, sync
from .ds41_chunk_check import _boundary
from .ds41_multi_bench import _agree, prompts_for
from hybridinfer.backends.tpot41.ascend950.ds41_prefill import _PrefillMoE, _layer
from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch
from .ds41_timeline import summarize


class _Direct(PrefillGraphs):
    """Use the same B1 direct-write tiles outside graph capture."""
    def __init__(self, engine):
        super().__init__(engine)
        self.moe = _PrefillMoE(engine.target_moe, 1)

    def _run(self, i, values):
        h, out, pre, post, comb = self.moe(i, *values)
        layers = self.owner.model.layers
        if i+1 < len(layers) and layers[i+1].engram is None:
            return _layer(layers[i+1], h, pre, (out, post, comb), None)
        return h, out, pre, post, comb


def _native_slice(e, ids, pos, final):
    # A shape control only. Keep the native per-call head, discarding nonfinal logits.
    anchor = prefill(e, ids, pos)
    return anchor if final else None


def _aligned(graph):
    """Diagnostic: use the 128-token block's key-axis width, with causal masks."""
    import torch.nn.functional as F

    def run(e, ids, pos, final):
        if final:
            return graph(e, ids, pos, final)
        end = pos + len(ids)
        horizon = (end + 127) // 128 * 128
        changed = []
        try:
            for layer in e.model.layers:
                a = layer.attn
                if not a.rank_indices:
                    continue
                original = a._select
                width = horizon // a.r
                def select(x, q, start, keys, fn=original, n=width):
                    # TPOT41 masks indices >= (query_position + 1) // r.
                    # No future keys or tokens are read.
                    return fn(x, q, start, F.pad(keys, (0, 0, 0, n-keys.size(1))))
                changed.append((a, vars(a).get("_select")))
                a._select = select
            return graph(e, ids, pos, final)
        finally:
            for a, saved in changed:
                if saved is None:
                    del a._select
                else:
                    a._select = saved
    return run


def compare(ref, cur):
    if ref.keys() != cur.keys():
        raise ValueError("incompatible state fields")
    names = list(ref)
    different = torch.stack([(ref[k] != cur[k]).any() for k in names]).int()
    dist.all_reduce(different)
    return {name: n for name, n in zip(names, different.tolist()) if n}


def run(e, bench, cache, graphs, root, lengths):
    origin = perf_counter()
    def now():
        return round((perf_counter()-origin)*1000, 4)

    worker = DeepSeekBatch(e, cache, graphs, (1,))
    direct, graph = _Direct(e), PrefillGraphs(e)
    sync()
    bench.record("timeline_setup", end=now(), output_limit=MIN_OUTPUT, repeats=bench.REPS)
    serial = 0
    for n in lengths:
        start = now()
        ids = bench.make_pattern(e, n)
        fingerprint = digest(ids)
        worker.load_prefixes([(root/str(n-128), ids[:-128])])
        sync()
        bench.record("prefix_install", case=str(n), begin=start, end=now(), lengths=[n])
        schedule = [("reference", "eager128", 0)]
        schedule.extend(("warmup", v, 0) for v in ("direct128", "graph128", "graph64", "graph32"))
        options = ("eager128", "direct128", "graph128")
        for r in range(bench.REPS):
            schedule.extend(("measure", v, r+1) for v in options[::1 if r%2 == 0 else -1])
        schedule = [(phase, v, r, 0) for phase, v, r in schedule]
        variants = ("eager128", "graph128", "eager64", "graph64", "align64",
                    "eager32", "graph32", "align32")
        prompts = prompts_for(e, ids, 8)
        if n in (262144, 524288):
            schedule.extend(("diagnostic", v, 0, j) for j in range(8) for v in variants)
        for phase, variant, rep, seq in schedule:
            serial += 1
            ids = prompts[seq]
            fingerprint = digest(ids)
            cache.graphs = (direct if variant == "direct128" else graph if variant.startswith("graph")
                            else _aligned(graph) if variant.startswith("align") else
                            None if variant == "eager128" else _native_slice)
            cache.prefill_chunk = 128 if variant == "direct128" else int(variant[5:])
            events, state = [], {}
            def observer(kind, j, data):
                if kind in ("chunk", "ready"):
                    torch.npu.synchronize()
                events.append((kind, j, data, now()))
                if phase != "measure" and kind == "first":
                    state.update(_boundary(e, BASE+n-128, BASE+n, worker.starts[0][1]))
            nc = len(graph.graphs)
            sync()
            begin = now()
            result = worker.infer(dict(token_ids=[ids], max_new_tokens=MIN_OUTPUT, plan="tp8"),
                                  observer=observer, ignore_eos=True)
            end = now()
            outputs = result["token_ids"]
            rows = summarize(events, [n], outputs, result["cache_hits"])
            if phase == "reference" or (phase == "diagnostic" and variant == "eager128"):
                expected, ref = outputs[0], state
            diff = compare(ref, state) if phase in ("warmup", "diagnostic") else {}
            same = {}
            if phase == "diagnostic":
                if variant.startswith("eager"):
                    same_width = state
                elif variant.startswith("graph"):
                    same = compare(same_width, state)
            actual = outputs[0]
            if len(actual) != MIN_OUTPUT:
                raise RuntimeError("incomplete graph check")
            errors = abs(len(actual)-len(expected)) + sum(x != y for x, y in zip(actual, expected))
            rows[0].update(input_digest=fingerprint, sequence=seq, reference_digest=digest(expected),
                           errors=errors)
            bad = _agree(e, errors != 0)
            bench.record("timeline", serial=serial, phase=phase, case=str(n), rep=rep,
                         variant=variant, plan="tp8", begin=begin, end=end, rounds=result["rounds"],
                         captured=len(graph.graphs)-nc, bad_ranks=bad, rows=rows,
                         state_diff=diff, fields=len(state), same_width_diff=same)
    bench.record("timeline_complete", trials=serial, end=now())
