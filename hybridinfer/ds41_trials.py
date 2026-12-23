"""Paired TP8 replays. Run only on a fully reserved node with pinned prompts."""
import os
import time

import numpy as np
import torch

from .ds41 import BASE, _ring_state, capture_variants, digest, sync
from .ds41_multi_bench import flags, prompts_for, _agree
from .ds41_guard import probe, check_reference
from .ds41_runtime import DeepSeekBatch, _capture as capture_batch, controls, single_plan


def _suffix(lane, start):
    pos, anchor, state, _ = start
    result = dict(state, anchor=anchor.reshape(-1))
    for layer in lane.model.layers:
        a = layer.attn
        if a.produce:
            for k in ("kv", "keys"):
                result[f"{k}{a.layer}"] = getattr(a, k)[:, (pos-128)//a.r:pos//a.r].clone()
    return result


def _prefill(worker, bench, prompts, expected, n, strategy, modes):
    from .ds41_prefill import can_prefill, prefill_batch
    b = len(prompts)
    e = worker.engine
    lanes = worker.lanes[:b]
    pos = BASE + n
    sync()
    start = time.perf_counter()
    worker.prepare(prompts)
    sync()
    base = time.perf_counter() - start
    refs = [_suffix(l, s) for l, s in zip(lanes, worker.starts)]
    sync()
    start = time.perf_counter()
    if not can_prefill(lanes, worker.cache, prompts):
        raise RuntimeError("ineligible grouped inputs")
    mode = "grouped" if strategy == "prefill" else strategy
    if mode == "grouped":
        # Diagnostic only. Changing matrix shapes can change KV values.
        anchors, hits = prefill_batch(lanes, worker.cache, prompts, strict=False)
        worker.starts = [(pos, a, _ring_state(l), []) for l, a in zip(lanes, anchors)]
        worker.prepared_generation = worker.cache.generation
    else:
        hits = worker.prepare(prompts, prefill_mode=mode)
    sync()
    elapsed = time.perf_counter() - start
    diff = {}
    for j, lane in enumerate(lanes):
        trial = _suffix(lane, worker.starts[j])
        # Use a single host transfer per request.
        keys = list(trial)
        same = torch.stack([(trial[k] == refs[j][k]).all() for k in keys]).tolist()
        for k, ok in zip(keys, same):
            if not ok:
                diff[k] = diff.get(k, 0) + 1
    bad = _agree(e, bool(diff) or hits != [n - 128] * b)
    by_plan = {}
    for plan in ["tp8", *modes]:
        packets, _, _ = worker.replay(b, bench.STEPS, plan)
        by_plan[plan] = _agree(e, flags(packets, expected, pos).sum())
    errors = sum(by_plan.values())
    bench.record("prefill_trial", length=n, batch=b, mode=mode, bad_ranks=bad, by_plan=by_plan,
                 errors=errors, local_diff=diff, serial=base, grouped=elapsed, hits=hits)
    return not (bad or errors)


def _states(worker, b):
    out = {}
    for lane_id, lane in enumerate(worker.lanes[:b]):
        tensors = dict(_ring_state(lane), taps=lane.g_tap, tails=lane.g_tails)
        for i in (2, 8, 14, 20, 24, 28, 32, 36):
            st = lane.model.layers[i].attn._state
            tensors[f"picks{i}"] = st["picks"]
            tensors[f"out{i}"] = st["out_f32_16"][:6]
        for name, value in tensors.items():
            out[f"{lane_id}/{name}"] = value.clone()
    return out


def _test(worker, bench, n, ref, modes, phase="decode", *, reps=None):
    b = ref.shape[1]
    pos = BASE + n
    good = []
    for mode in modes:
        pk, _, _ = worker.replay(b, bench.STEPS, mode)
        bad = _agree(worker.engine, flags(pk, ref, pos).sum())
        diff = []
        if mode == "tp8":
            state = _states(worker, b)
        else:
            trial = _states(worker, b)
            matched = torch.stack([(trial[k] == v).all() for k, v in state.items()]).tolist()
            diff = [k for k, ok in zip(state, matched) if not ok]
            bad += _agree(worker.engine, bool(diff))
        bench.record("gate", length=n, batch=b, mode=mode, errors=bad, phase=phase, diff=diff[:20])
        if not bad:
            good.append(mode)
        elif mode == "tp8":
            raise RuntimeError("grouped reference does not match independent TP8")
    for rep in range(bench.REPS if reps is None else reps):
        for mode in (good if rep % 2 == 0 else reversed(good)):
            pk, elapsed, latency = worker.replay(b, bench.STEPS, mode)
            bad = _agree(worker.engine, flags(pk, ref, pos).sum())
            if worker.engine.rank == 0:
                np.savez(bench.OUT/f"{phase}-{n}-{b}-{mode}-{rep}.npz", packets=pk,
                         latency=latency, elapsed=elapsed)
            tokens = int(controls(pk)[..., 1].sum())
            bench.record("trial", length=n, batch=b, mode=mode, rep=rep, errors=bad,
                         elapsed=elapsed, tokens=tokens, phase=phase)
            if bad:
                good.remove(mode)
                if mode == "tp8":
                    raise RuntimeError("reference changed during replay")
                break


def _smoke(worker, bench, sizes, modes):
    e = worker.engine
    prompts = [e.encode_turn(x) for x in ("简述投机解码的计算过程。", "五加三等于多少？",
               "请用中文给出两个海洋动物。", "翻译成英文：太阳", "2, 4, 8, 16,",
               "请简述张量并行。", "地球的天然卫星叫什么？", "A short haiku about dawn")][:max(sizes)]
    ref = [worker.infer(dict(token_ids=ids, max_new_tokens=24, plan="tp8"))["token_ids"]
           for ids in prompts]
    for b in sizes:
        for mode in modes:
            out = worker.infer(dict(token_ids=prompts[:b], max_new_tokens=24, plan=mode))
            bad = _agree(e, sum(x != y for x, y in zip(ref[:b], out["token_ids"], strict=True)))
            bench.record("smoke", batch=b, mode=mode, errors=bad, rounds=out["rounds"])


def run(e, bench, cache, graphs, root, lengths):
    opts = set(os.environ.get("DS41_OPTIONS", "").split(","))
    sizes = sorted(set(map(int, os.getenv("DS41_BATCHES", "2,4,8").split(","))))
    plans = [p for p in ("moe", "attention", "both", "both_v13", "both_v11") if p in opts]
    shorts = [p for p in ("v6", "v7", "v12", "v13", "v14", "v15", "v16", "overlap") if p in opts]
    longs = ["v11"] if "v11" in opts else []
    gold = probe(bench, [e], graphs["tp8"], "startup")
    graphs.update(capture_variants(e, shorts + longs))
    for name, g in graphs.items():
        probe(bench, [e], g, name, gold)
    worker = DeepSeekBatch(e, cache, graphs, sizes)
    for b in sizes:
        probe(bench, worker.lanes[:b], worker.graphs[b, "tp8"].graph, f"base-{b}", gold)
        for p in plans:
            bench.record("capturing", batch=b, mode=p)
            index = p[5:] if p.startswith("both_v") else "tp8"
            ops = "both" if p.startswith("both_v") else p
            worker.graphs[b, p] = capture_batch(worker.lanes[:b], index, b >= 4, ops)
            probe(bench, worker.lanes[:b], worker.graphs[b, p].graph, f"{p}-{b}", gold)
            probe(bench, [e], graphs["tp8"], f"after-{p}-{b}", gold)
    if "smoke" in opts:
        _smoke(worker, bench, sizes, plans)
    for n in lengths:
        ids = bench.make_pattern(e, n)
        prompts = prompts_for(e, ids, max(sizes))
        cache.load(root / str(n-128), ids[:-128])
        refs = [None] * len(prompts)

        def reference(j, state, pos, anchor):
            refs[j], _, _ = bench.replay(e, graphs["tp8"], state, pos, anchor, bench.STEPS)
            bench.restore(e, state, pos)

        hits = worker.prepare(prompts, reference=reference)
        if hits != [n-128] * len(prompts) or min(hits) / n < .95:
            raise RuntimeError("unexpected prefix miss")
        expected = np.stack(refs, axis=1)
        check_reference(e, expected, worker.starts)
        if e.rank == 0:
            np.save(bench.OUT/f"ref-{n}.npy", expected)
        bench.record("inputs", length=n, hashes=list(map(digest, prompts)), hits=hits,
                     anchors=[int(s[1].item()) for s in worker.starts], hit_rate=min(hits)/n)
        pos, anchor, state, _ = worker.starts[0]
        test = shorts if n < 65536 else [single_plan(n), *longs]
        if n >= 65536 and "extend" in opts:
            test.extend(shorts)
        eligible = [p for p in test if bench.check(e, graphs, state, pos, anchor, p)]
        # Sub-percent effects need more alternating pairs. Hold rounds and
        # inputs fixed so the extra repetitions compare the same contexts.
        repeats = max(20, bench.REPS) if n < 65536 and "short20" in opts else bench.REPS
        _test(worker, bench, n, expected[:, :1], ["tp8", *eligible], reps=repeats)
        chosen = [p for p in plans if not p.startswith("both_v") or
                  p == ("both_v13" if n < 65536 else "both_v11")]
        for b in sizes:
            _test(worker, bench, n, expected[:, :b], ["tp8", *chosen])
        if opts.intersection({"prefill", "strict", "paired"}):
            for b in sizes:
                ok = False
                for strategy in ("paired", "prefill", "strict"):
                    if strategy in opts and not ok:
                        ok = _prefill(worker, bench, prompts[:b], expected[:, :b], n,
                                      strategy, chosen)
    bench.record("trials_complete")
