"""TP8 full-model gate. Start with TPOT41_ROOT and DS41_MODEL set, after device allocation."""
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .benchmark_lengths import MIN_OUTPUT, ds41_capacity, ds41_output
from hybridinfer.backends.tpot41.ascend950.ds41 import (BASE, PREFILL_CHUNK, PrefixKV, _ring_state, capture_single, check_prefill_chunk,
                   model_identity, open_engine, prefill, sync)


def launch():
    chunk = check_prefill_chunk(int(os.getenv("DS41_PREFILL_CHUNK", PREFILL_CHUNK)))
    if os.getenv("DS41_STAGE") == "trial":
        from .ds41_trials import trial_options
        trial_options()  # Reject obsolete experiments before launching any workers.
    root = Path(os.environ["TPOT41_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env
        env = _discover_runtime_env()
        env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]),
                                              str(root), env.get("PYTHONPATH", "")])
        os.execve(sys.executable, [sys.executable, "-m", "torch.distributed.run",
                  "--standalone", "--nproc-per-node=8", "--module", "hybridinfer.experiments.ds41_bench"], env)
    import torch_npu  # noqa: F401
    sys.path.insert(0, str(root / "bench"))
    import megamla
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        root = Path(os.environ["DS41_MODEL"])
        if os.getenv("DS41_STAGE") == "batch_screen":
            from .ds41_batch_screen import run as screen_batch
            return screen_batch(root, megamla)
        if os.getenv("DS41_STAGE") in ("batch_scale","batch_check","batch_single"):
            from .ds41_scale import run as scale
            return scale(root, megamla)
        if os.getenv("DS41_STAGE") == "batch_clock":
            from .ds41_batch_clock import run as clock_batch
            return clock_batch(root, megamla)
        if os.getenv("DS41_STAGE") == "pool_service":
            from .ds41_service_bench import run as service
            return service(root, megamla)
        capability = None
        if os.getenv("DS41_STAGE") in ("pages", "page_sweep", "pool"):
            from hybridinfer.backends.tpot41.ascend950.ds41_vmm import probe
            capability = probe(torch.device("npu", rank))
            megamla.record("vmm", **capability)
        start = time.perf_counter()
        stage = os.getenv("DS41_STAGE")
        if stage == "pool":
            engine = open_engine(root, 1 << 20)
        elif stage in ("timeline", "pages", "page_sweep", "graphcheck"):
            limit = ds41_output() if stage in ("timeline", "pages") else MIN_OUTPUT
            capacity = ds41_capacity(max(megamla.LENGTHS), limit, 1 if stage == "graphcheck" else 8)
            engine = open_engine(root, capacity)
        else:
            engine = open_engine(root)
        if capability:
            engine._vmm_capability = capability
        try:
            megamla.record("loaded", seconds=time.perf_counter() - start, capacity=engine.journal.cap,
                           prefill_chunk=chunk,
                           dtype="bf16", torch=torch.__version__, torch_npu=torch_npu.__version__)
            run(engine, megamla, PrefixKV(engine, model_identity(root), prefill_chunk=chunk))
        finally:
            engine.close()
    finally:
        dist.destroy_process_group()


def verify_bulk(cache, ids, bench):
    """Probe one 128-token tile at each extension before enabling bulk prefill."""
    e = cache.engine
    pos = cache.pos
    if cache.state is None or len(ids) != 128:
        raise ValueError("need a pinned prefix followed by one tile")
    def sample(bulk):
        cache.restore()
        e.cfg.bulk_prefix = bulk
        t = time.perf_counter()
        anchor = prefill(e, ids, pos).clone()
        state = _ring_state(e)
        state["anchor"] = anchor
        for layer in e.model.layers:
            a = layer.attn
            if a.produce:
                for key in ("kv", "keys"):
                    state[f"{key}{a.layer}"] = getattr(a, key)[:, pos//a.r:(pos+128)//a.r].clone()
        sync()
        return state, time.perf_counter() - t
    ref, base = sample(False)
    trial, new = sample(True)
    diff = [key for key in ref if not torch.equal(ref[key], trial[key])]
    flag = torch.tensor([len(diff)], dtype=torch.int32, device=e.device)
    dist.all_reduce(flag)
    e.cfg.bulk_prefix = not flag.item()
    cache.restore()
    bench.record("bulk_probe", pos=pos, errors=int(flag.item()), local_diff=diff,
                 base_seconds=base, bulk_seconds=new)


@torch.inference_mode()
def run(e, bench, cache):
    graphs = capture_single(e, probe=os.getenv("DS41_PROBE") == "1")
    bench.record("ready", free_gib=torch.npu.mem_get_info()[0] / 2**30)
    root = Path(os.environ["DS41_CACHE"])
    lengths = sorted(set(bench.LENGTHS))
    if bench.STEPS < 1 or bench.REPS < 3 or BASE + max(lengths) + 6 * max(bench.STEPS, 6) > e.stop_pos:
        raise ValueError("unsafe number of verification rounds or insufficient repetitions")
    stage = os.getenv("DS41_STAGE", "single")
    if stage == "pool":
        from .ds41_pool_bench import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "page_sweep":
        from .ds41_page_sweep import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "pages":
        from .ds41_page_bench import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "graphcheck":
        from .ds41_graph_check import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "timeline":
        from .ds41_timeline import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "chunked":
        from .ds41_chunk_check import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "trial":
        from .ds41_trials import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage == "profile":
        from .ds41_profile import run
        return run(e, bench, cache, graphs, root, lengths)
    if stage not in ("single", "batch", "combined"):
        raise ValueError("unknown DS41_STAGE")
    if stage == "batch":
        from .ds41_multi_bench import run_batches
        return run_batches(e, bench, cache, graphs, root, lengths)

    ids = e.encode_turn("请用中文详细解释大语言模型中的投机解码，比较不同场景下的接受率。")
    if not len(ids) % 2:
        ids = e.encode_turn("简述投机解码的计算过程。")
    e._restore_base_1024()
    anchor = prefill(e, ids, BASE)
    bench.run_case(e, graphs, len(ids), anchor, ["rows"])

    # The assistant suffix and all possible speculative writes lie beyond
    # these pinned boundaries. Validate every token before reuse.
    last = bench.make_pattern(e, max(lengths))
    for n in lengths:
        ids = bench.make_pattern(e, n)
        end = n - 128
        if end % 128 or ids[:end] != last[:end] or end / n < 0.95:
            raise ValueError("invalid prefix")
        start = time.perf_counter()
        checkpoints = [int(p.name) for p in root.iterdir()
                       if p.name.isdecimal() and int(p.name) <= end and (p / "ready.json").is_file()]
        old = max(checkpoints, default=0)
        if old > len(cache.tokens):
            cache.load(root / str(old), last[:old])
        known = os.environ.get("DS41_LEGACY_64")
        if known and len(cache.tokens) < 65408 <= end:
            cache.load(known, last[:65408], legacy=True)
        bench.record("prefix_start", length=n, reused=len(cache.tokens))
        for boundary in [*range(65536 - 128, end, 65536), end]:
            if boundary <= len(cache.tokens):
                continue
            if os.getenv("DS41_OPTIONS") == "bulk" and len(cache.tokens) >= 65408:
                lo = len(cache.tokens)
                verify_bulk(cache, last[lo:lo+128], bench)
            cache.extend(last[:boundary], lambda at: bench.record("prime", length=n, at=at,
                          seconds=time.perf_counter()-start))
            e.cfg.bulk_prefix = False
            cache.store(root / str(boundary))
        if old != end and end == 65408 and known:
            cache.store(root / str(end))
        sync()
        bench.record("pinned", length=n, done=end, seconds=time.perf_counter()-start)
        start = time.perf_counter()
        anchor, matched = cache.admit(ids)
        sync()
        if matched != end:
            raise RuntimeError("unexpected prefix miss")
        bench.record("prompt", length=n, anchor=int(anchor.item()), input_hash=bench.fingerprint(ids),
                     hits=matched, hit_rate=matched/n, seconds=time.perf_counter()-start)
        bench.run_case(e, graphs, n, anchor, ["rows"])
        bench.record("gate", length=n, passed=True, input_hash=bench.fingerprint(ids), mode="rows")
        if "reindex" in graphs:
            parent = bench.OUT
            try:
                bench.OUT = parent / "reindex"
                bench.OUT.mkdir(exist_ok=True)
                bench.record("prompt", length=n, anchor=int(anchor.item()), input_hash=bench.fingerprint(ids),
                             hits=matched, hit_rate=matched/n)
                bench.run_case(e, graphs, n, anchor, ["reindex"])
                bench.record("gate", length=n, passed=True, mode="reindex")
                if n == lengths[-1]:
                    bench.record("complete")
            finally:
                bench.OUT = parent
    if stage == "combined":
        from .ds41_multi_bench import run_batches
        run_batches(e, bench, cache, graphs, root, lengths)
    bench.record("complete")


if __name__ == "__main__":
    launch()
