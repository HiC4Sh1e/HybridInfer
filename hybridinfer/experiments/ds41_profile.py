"""Profile builds only. Device cycles on each rank, independent of CPU dispatch."""
import ctypes
import time

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, sync
from hybridinfer.backends.tpot41.ascend950.ds41_batch import batch_step
from .ds41_multi_bench import flags, prompts_for
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, _Graph


class _Regions:
    # Three consecutive markers for calibration, one after embedding,
    # two per target layer, one at the end of verification.
    def __init__(self, lanes):
        self.lanes = lanes
        e = lanes[0]
        self.stream = int(e.stream.npu_stream)
        self.fn = e.comm_ops.lib.ds41_marker
        self.fn.argtypes = [ctypes.c_void_p] * 2
        self.fn.restype = ctypes.c_int
        self.data = torch.zeros((85, 4), device=e.device, dtype=torch.int64)
        self.packet = torch.empty((len(lanes), 10), device=e.device, dtype=torch.int64)

    def mark(self):
        if self.at >= len(self.data) or self.fn(self.data[self.at].data_ptr(), self.stream):
            raise RuntimeError("bad device marker")
        self.at += 1

    def step(self):
        batch = len(self.lanes)
        last = self.lanes[-1]
        embed = last.input_engram
        cls = type(last.target_moe)
        original = cls.__call__
        self.at = count = 0
        def final_embed(*a, **kw):
            out = embed(*a, **kw)
            self.mark()
            return out
        def traced(runner, layer, *a, **kw):
            nonlocal count
            if layer != count // batch:
                raise RuntimeError("unexpected expert execution order")
            if not count % batch:
                self.mark()
            out = original(runner, layer, *a, **kw)
            count += 1
            if not count % batch:
                self.mark()
            return out
        last.input_engram = final_embed
        cls.__call__ = traced
        try:
            for _ in range(3):
                self.mark()
            batch_step(self.lanes, shared_embed=batch >= 4)
            self.mark()
            torch.cat([l.g_out_pkt for l in self.lanes], out=self.packet.view(-1))
            if self.at != len(self.data):
                raise RuntimeError("incomplete profile")
        finally:
            cls.__call__ = original
            last.input_engram = embed


def capture(worker, b):
    e = worker.engine
    profile = _Regions(worker.lanes[:b])
    worker.reset(b, "tp8")
    profile.step()
    sync()
    worker.reset(b, "tp8")
    sync()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=e.stream):
        profile.step()
    sync()
    worker.graphs[b, "regions"] = _Graph(e, g, profile.packet)
    return profile


def run(e, bench, cache, graphs, root, lengths):
    worker = DeepSeekBatch(e, cache, graphs)
    captures = {}
    count = bench.STEPS
    if not 16 <= count <= 128:
        raise ValueError("expected 16 to 128 profiling rounds")
    for n in lengths:
        ids = bench.make_pattern(e, n)
        cache.load(root / str(n-128), ids[:-128])
        prompts = prompts_for(e, ids, 8)
        hits = worker.prepare(prompts)
        if min(hits) != n-128:
            raise RuntimeError("prefix not pinned")
        first = worker.starts[0]
        for mode in ("tp8", "rows", "reindex"):
            bench.collect_ticks(e, graphs[mode], first[2], first[0], first[1], mode, count)
        for b in (1, 2, 4, 8):
            if b not in captures:
                captures[b] = capture(worker, b)
            profile = captures[b]
            worker.replay(b, 5, "tp8")
            ref, ref_ms, _ = worker.replay(b, count, "tp8")
            worker.replay(b, 5, "regions")
            trace = worker.reset(b, "regions")
            stamps = torch.empty((count, 85, 4), device=e.device, dtype=torch.int64)
            packets = torch.empty((count, b, 10), device=e.device, dtype=torch.int64)
            sync()
            t = time.perf_counter()
            for i in range(count):
                trace.graph.replay()
                stamps[i].copy_(profile.data)
                packets[i].copy_(profile.packet)
            torch.npu.synchronize()
            us = (time.perf_counter()-t) * 1e6
            bench.healthy(e)
            ticks = stamps.cpu().numpy()
            pk = packets.cpu().numpy()
            bad = int(flags(pk, ref, BASE+n).sum())
            bad += int((np.diff(ticks[:, :, 0], axis=1) <= 0).any() or (ticks != ticks[:, :, :1]).any())
            fail = torch.tensor([bad], device=e.device, dtype=torch.int32)
            dist.all_reduce(fail)
            np.savez_compressed(bench.OUT/f"regions-{n}-{b}-{e.rank}.npz",
                                ticks=ticks[:, :, 0], us=us, reference_ms=ref_ms, bad=bad)
            bench.record("regions", length=n, batch=b, count=count, us=us, bad=int(fail.item()))
            if fail.item():
                raise RuntimeError("clock or replay validation failed")
    bench.record("profile_complete")
