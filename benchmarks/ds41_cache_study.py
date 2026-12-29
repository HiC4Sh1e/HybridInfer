"""Separate cold creation, resident reuse, cache namespace isolation and explicit APC resets.

All captures are untimed. Keep the clean engine's first answer as the reference.
"""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950 import engine
from hybridinfer.models.ds41 import digest
if __package__:
    from .ds41_cache_trace import CacheStudyWorker
    from .vllm_ds41 import comparison_input, alternate_suffixes, probe_result
else:
    from ds41_cache_trace import CacheStudyWorker
    from vllm_ds41 import comparison_input, alternate_suffixes, probe_result


def controller(args):
    opts = engine.engine_options

    def traced(config):
        return dict(opts(config), worker_extension_cls=CacheStudyWorker.__module__+".CacheStudyWorker")
    with patch.object(engine, "engine_options", traced):
        return create(dict(model="ds41", backend="vllm-ascend", mode="engine", model_dir=str(args.model_dir),
                           max_seq_len=args.capacity, prefill_chunk=args.chunk, enable_prefix_caching=True,
                           gpu_memory_utilization=args.memory, trust_remote_code=args.trust_remote_code))


def conditions(namespaces=2, resets=0):
    if namespaces < 0 or resets < 0:
        raise ValueError("counts cannot be negative")
    yield "initial", None, False
    yield "resident", None, False
    for i in range(namespaces):
        yield f"new-{i}", f"hi-domain-{i}", False
    if namespaces:
        yield "return", None, False
    for i in range(resets):
        yield f"reset-{i}", None, True


def study(worker, args, ids, gold, suffixes, emit):
    rpc = worker.engine.collective_rpc
    for case, salt, reset in conditions(args.namespaces, args.resets):
        if reset and worker.reset_prefix_cache() is not True:
            raise RuntimeError("failed to reset the stock cache")
        for index, suffix in enumerate([None]*6 + suffixes):
            n = MIN_OUTPUT
            prompt = ids if suffix is None else ids[:-128]+suffix
            req = dict(token_ids=prompt, max_new_tokens=n, ignore_eos=True)
            if salt is not None:
                req["cache_salt"] = salt
            trace = None
            watch = index in (0, 5, 6, 7) and not args.no_trace
            if watch:
                rpc("ds41_cache_begin", args=(index != 5, getattr(args, "attention_trace", False)))
            try:
                result = worker.infer(req)
            finally:
                if watch:
                    (trace,) = [v for v in rpc("ds41_cache_end") if v is not None]
            hits, = result["cache_hits"]
            expected = 0 if index == 0 and case not in ("resident", "return") else 7040
            if suffix is None:
                row = dict(length=6144, suffix=128, input_digest=digest(ids), cached_tokens=hits,
                           output_digest=digest(result["token_ids"]))
            else:
                row = probe_result(ids, suffix, result)
            emit("sample", case=case, index=index, expected_hits=expected, trace=trace, **row)
            if suffix is None and (len(result["token_ids"]) != MIN_OUTPUT or row["output_digest"] != gold):
                raise RuntimeError("repeat prompt failed")
            if hits != expected:
                raise RuntimeError(f"cache isolation failed for {case} request {index}, {hits} != {expected}")


def run(args):
    ids, gold = comparison_input(args.model_dir, args.tpot41, 6144)
    suffixes = list(alternate_suffixes(args.model_dir, ids[-128:]))
    with args.output.open("x", encoding="utf8") as f:
        def emit(event, **row):
            f.write(json.dumps(dict(event=event, backend="vllm", **row))+"\n")
            f.flush()
            print(event, row.get("case"), row.get("index"), row.get("cached_tokens"),
                  row.get("output_digest", "")[:12], flush=True)

        start = perf_counter()
        worker = controller(args)
        try:
            info, = [v for v in worker.engine.collective_rpc("ds41_cache_info") if v is not None]
            emit("loaded", startup_s=perf_counter()-start, capacity=args.capacity, chunk=args.chunk,
                 namespaces=args.namespaces, resets=args.resets, profile=worker.profile,
                 attention_trace=args.attention_trace, **info)
            study(worker, args, ids, gold, suffixes, emit)
            emit("completed")
        finally:
            worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--capacity", type=int, default=262144+1024+MIN_OUTPUT+16)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--memory", type=float, default=.90)
    p.add_argument("--namespaces", type=int, default=2)
    p.add_argument("--resets", type=int, default=0, help="explicitly opt in to destructive resets on a private test engine")
    p.add_argument("--attention-trace", action="store_true")
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    args = p.parse_args()
    if args.namespaces < 0 or args.resets < 0 or args.no_trace and args.attention_trace:
        p.error("invalid counts or trace options")
    run(args)
