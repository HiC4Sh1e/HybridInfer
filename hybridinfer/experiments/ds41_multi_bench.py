"""Batch gates against independent TP8 replays on each real prompt."""
from __future__ import annotations
from .benchmark_lengths import MIN_OUTPUT

import os
import time

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest, sync
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, controls


def prompts_for(e, ids, count):
    """Change only the last 96 filler tokens. Leave the chat template intact."""
    cycles = [e.tokenizer.encode(s, add_special_tokens=False).ids
              for s in (" A B C D", " E F G H")]
    if any(len(c) != 4 for c in cycles):
        raise ValueError("expected four single-token letters")
    end = len(ids)
    while end and ids[end - 1] not in cycles[0]:
        end -= 1
    if end < len(ids) - 32 or not all(t in cycles[0] for t in ids[end-96:end]):
        raise ValueError("unknown repeated-sequence template")
    prompts = []
    for j in range(count):
        new = list(ids)
        new[end-96:end] = [cycles[j // 4][(cycles[0].index(t) + j) % 4]
                           for t in ids[end-96:end]]
        prompts.append(new)
    if prompts[0] != ids or len(set(map(digest, prompts))) != count:
        raise ValueError("prompts must be distinct")
    return prompts


def flags(pk, ref, pos):
    if pk.shape != ref.shape or pk.ndim != 3 or pk.shape[-1] != 10:
        raise ValueError("unexpected batch packets")
    ctrl = controls(pk)
    cursor, keep, accept = np.moveaxis(ctrl, -1, 0)
    return ((pk[..., 4:] != ref[..., 4:]).any(axis=-1)
            | (ctrl != controls(ref)).any(axis=-1) | (keep < 1) | (keep > 6)
            | (accept + 1 != keep) | (cursor != pos + np.cumsum(keep, axis=0)))


def _agree(e, errors):
    flag = torch.tensor([int(errors)], device=e.device, dtype=torch.int32)
    dist.all_reduce(flag)
    return int(flag.item())


def _compare_state(worker, bench, n, b, rounds):
    """Inspect lane zero after the identical number of speculative rounds."""
    e = worker.engine
    def saved(size):
        worker.replay(size, rounds, "tp8")
        result = dict(rings=e.journal.rings.clone(), taps=e.g_tap.clone(),
                      tails=e.g_tails.clone(), draft=e.g_block.clone())
        for i, stage in enumerate(e.draft.stages):
            result[f"d{i}"] = stage.ring.clone()
        for i in (2, 8, 14, 20, 24, 28, 32, 36):
            result[f"picks{i}"] = e.model.layers[i].attn._state["picks"].clone()
        return result
    ref, trial = saved(1), saved(b)
    diff = {k: int((v != trial[k]).sum().item()) for k, v in ref.items() if not torch.equal(v, trial[k])}
    bad = _agree(e, bool(diff))
    bench.record("batch_state", length=n, batch=b, rounds=rounds, bad_ranks=bad, errors=diff)


def run_batches(e, bench, cache, graphs, root, lengths):
    sizes = sorted(set(map(int, os.environ.get("DS41_BATCHES", "2,4,8").split(","))))
    if any(b not in (2, 4, 8) for b in sizes):
        raise ValueError("invalid batch sizes")
    cache.invalidate()
    def captured(b):
        bench.record("batch_capture", batch=b, free_gib=torch.npu.mem_get_info()[0] / 2**30)
    compare = os.getenv("DS41_PROBE") == "embedding"
    shared = {"embedding": True, "separate": False}.get(os.getenv("DS41_PROBE"))
    worker = DeepSeekBatch(e, cache, graphs, sizes, on_capture=captured,
                           comparison=compare, shared_embed=shared)
    # Non-repeating inputs exercise odd tails, partial rejection and per-row EOS.
    smoke = [e.encode_turn(x) for x in ("简述投机解码的计算过程。", "五加三等于多少？",
             "请用中文给出两个海洋动物。", "翻译成英文：太阳", "2, 4, 8, 16,",
             "请简述张量并行。", "地球的天然卫星叫什么？", "A short haiku about dawn")][:max(sizes)]
    ref = [worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, plan="tp8"),ignore_eos=True)["token_ids"]
           for ids in smoke]
    for b in sizes:
        out = worker.infer(dict(token_ids=smoke[:b], max_new_tokens=MIN_OUTPUT),ignore_eos=True)
        failures = _agree(e, sum(len(x) != MIN_OUTPUT or x != y
                                 for x, y in zip(ref[:b], out["token_ids"], strict=True)))
        bench.record("batch_smoke", batch=b, mismatches=failures, rounds=out["rounds"],
                     lengths=list(map(len, smoke[:b])), emitted=list(map(len, out["token_ids"])))
        if failures:
            if e.rank == 0:
                np.savez(bench.OUT/f"smoke-{b}.npz", **{f"r{j}": v for j, v in enumerate(ref[:b])},
                         **{f"b{j}": v for j, v in enumerate(out["token_ids"])})
            raise RuntimeError("ragged batch diverged from independent TP8")
    for n in lengths:
        ids = bench.make_pattern(e, n)
        prompts = prompts_for(e, ids, max(sizes))
        end = n - 128
        cache.load(root / str(end), ids[:end])
        sync()
        refs = [None] * len(prompts)
        elapsed = []
        def reference(j, state, pos, anchor):
            sync()
            t0 = time.perf_counter()
            refs[j], _, _ = bench.replay(e, graphs["tp8"], state, pos, anchor, bench.STEPS)
            sync()
            elapsed.append(time.perf_counter() - t0)
        start = time.perf_counter()
        hits = worker.prepare(prompts, reference=reference)
        sync()
        if min(hits) != end or end / n < 0.95:
            raise RuntimeError("unexpected batch prefix miss")
        expected = np.stack(refs, axis=1)
        bench.record("batch_inputs", length=n, hashes=list(map(digest, prompts)), hits=hits,
                     anchors=[int(x[1].item()) for x in worker.starts],
                     hit_rate=min(hits)/n, prepare_seconds=time.perf_counter()-start-sum(elapsed))
        if e.rank == 0:
            np.savez_compressed(bench.OUT/f"reference-{n}.npz", packets=expected)
        for b in sizes:
            if n == lengths[0]:
                _compare_state(worker, bench, n, b, 1)
            worker.replay(b, min(6, bench.STEPS))
            if compare:
                worker.replay(b, min(6, bench.STEPS), "alternate")
            for rep in range(bench.REPS):
                samples = {}
                modes = ("auto", "alternate") if compare else ("auto",)
                for mode in (modes[::-1] if rep % 2 else modes):
                    samples[mode] = worker.replay(b, bench.STEPS, mode)
                pk, ms, latency = samples["auto"]
                if compare:
                    original, t, lat = samples["alternate"]
                    if _agree(e, flags(original, expected[:, :b], BASE+n).sum()):
                        raise RuntimeError("separate embedding reference mismatch")
                    bench.record("separate_embed", length=n, batch=b, rep=rep, ms=t)
                    if e.rank == 0:
                        np.savez_compressed(bench.OUT/f"separate-{n}-{b}-{rep}.npz",
                                            packets=original, latency_ms=lat)
                errors = flags(pk, expected[:, :b], BASE+n)
                bad = _agree(e, errors.sum())
                bench.healthy(e)
                if e.rank == 0:
                    np.savez_compressed(bench.OUT/f"batch-{n}-{b}-{rep}.npz", packets=pk, latency_ms=latency)
                if bad:
                    bench.record("batch_failure", length=n, batch=b, rep=rep, mismatches=bad,
                                 first=np.argwhere(errors)[:5].tolist())
                    for step in (1, min(14, bench.STEPS), bench.STEPS):
                        _compare_state(worker, bench, n, b, step)
                    raise RuntimeError("batch packet mismatch")
                ctrl = controls(pk)
                kept = ctrl[..., 1].sum(axis=0)
                bench.record("batch_sample", length=n, batch=b, rep=rep, ms=ms, steps=len(pk),
                             mismatches=bad, tokens=kept.tolist(), accept=float(ctrl[..., 2].mean()/5),
                             tpot=float(b*ms/kept.sum()), per_lane_ms=(ms/kept).tolist(),
                             tok_s=float(kept.sum()*1000/ms))
            bench.record("batch_gate", length=n, batch=b, passed=True)
    bench.record("batch_complete")
