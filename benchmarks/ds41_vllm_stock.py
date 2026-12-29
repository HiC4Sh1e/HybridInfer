"""One vLLM V1 controller, normal multiprocess model runner, scheduler and APC."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
import argparse
import json
from pathlib import Path
from time import perf_counter

from hybridinfer import create
from hybridinfer.models.ds41 import BASE, digest
if __package__:
    from .vllm_ds41 import comparison_input, alternate_suffixes, probe_result
else:
    from vllm_ds41 import comparison_input, alternate_suffixes, probe_result

LENGTHS = (6144, 16384, 65536, 131072, 262144)


def request_row(result, length, expected, rep):
    tokens = result["token_ids"]
    cached, = result["cache_hits"]
    hits = None if cached is None else max(0, cached-BASE)
    actual = digest(tokens)
    return dict(mode="vllm", output_tokens=MIN_OUTPUT, length=length, rep=rep, phase="measure" if rep else "warmup",
                ok=len(tokens) == MIN_OUTPUT and actual == expected, output_digest=actual,
                hits=hits, engine_cached_tokens=cached,
                hit_rate=None if hits is None else hits/length, **result["stats"])


def run(args):
    def emit(event, **row):
        line = json.dumps(dict(event=event, backend="vllm", **row))
        with args.output.open("a", encoding="utf8") as out:
            out.write(line+"\n")
        print(line, flush=True)

    if args.output.exists() or len(set(args.lengths)) != len(args.lengths) or args.repeats < 1:
        raise ValueError("need a fresh output, distinct lengths and positive repeats")
    samples = {n: comparison_input(args.model_dir, args.tpot41, n) for n in args.lengths}
    capacity = max(16384, max(args.lengths)+BASE+MIN_OUTPUT+16, args.capacity or 0)
    config = dict(model="ds41", backend="vllm-ascend", mode="engine", model_dir=str(args.model_dir),
                  max_seq_len=capacity, prefill_chunk=args.chunk, enable_prefix_caching=not args.no_apc,
                  gpu_memory_utilization=args.memory, trust_remote_code=args.trust_remote_code)
    start = perf_counter()
    profile_lengths = getattr(args, "profile_lengths", ())
    inspect = getattr(args, "trace_prefill", False)
    if profile_lengths or inspect:
        if __package__:
            from .ds41_stock_device import profile_worker, device_trace, capture_prefill
        else:
            from ds41_stock_device import profile_worker, device_trace, capture_prefill
        worker = profile_worker(config)
    elif args.trace_parity or args.repeat_probes:
        if __package__:
            from .ds41_parity_trace import stock_worker, trace_probes
        else:
            from ds41_parity_trace import stock_worker, trace_probes
        worker = stock_worker(config)
    else:
        worker = create(config)
    try:
        info = {}
        if inspect:
            info, = [x for x in worker.engine.collective_rpc("ds41_cache_info") if x is not None]
        emit("loaded", startup_s=perf_counter()-start, profile=worker.profile, max_seq_len=capacity,
             memory=args.memory, chunk=args.chunk, trace_prefill=inspect,
             prefix_caching=worker.engine.vllm_config.cache_config.enable_prefix_caching, **info)
        for n, (ids, gold) in samples.items():
            emit("prefix", length=n, full_input=digest(ids), reference=gold)
            # vLLM installs the prefix during an ordinary untimed warmup.
            # Report the engine's own hit count, including any alignment loss.
            for rep in range(args.repeats+1):
                req = dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True)
                if inspect and n == 6144 and rep == 0:
                    result, extra = capture_prefill(worker, req)
                else:
                    result, extra = worker.infer(req), {}
                row = request_row(result, n, gold, rep)
                emit("request", **row, **extra)
                if not row["ok"]:
                    raise RuntimeError("output differs from TPOT41-Stock")
            if n == 6144:
                for suffix in alternate_suffixes(args.model_dir, ids[-128:]):
                    req = dict(token_ids=ids[:-128]+suffix, max_new_tokens=MIN_OUTPUT, ignore_eos=True)
                    trial, extra = capture_prefill(worker, req) if inspect else (worker.infer(req), {})
                    emit("prompt_probe", **probe_result(ids, suffix, trial), **extra)
        # Complete and flush every unprofiled request before warming the profiler.
        for n in sorted(profile_lengths, reverse=True):
            ids, gold = samples[n]
            # The small profiling pool can evict an earlier sliding-window
            # prefix. Refresh it outside the capture and retain the evidence.
            warm = worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
            row = request_row(warm, n, gold, 0)
            emit("profile_warmup", **row)
            if not row["ok"]:
                raise RuntimeError("profile warmup does not reproduce the repeated prompt")
            folder = args.output.parent / f"device-{n}"
            emit("device_trace", length=n, **device_trace(worker, ids, gold, folder))
        if args.check_boundaries:
            if __package__:
                from .ds41_boundaries import probe_boundaries
            else:
                from ds41_boundaries import probe_boundaries
            probe_boundaries(worker, samples[6144][0], args.model_dir, args.output, direct=False)
        if args.trace_parity:
            trace_probes(worker, samples[6144][0], args.model_dir, args.output, direct=False)
        if args.repeat_probes:
            path = args.output.with_suffix(".rechecks.jsonl")
            ids, gold = samples[6144]
            with path.open("x", encoding="utf8") as f:
                for run_id in range(args.repeat_probes):
                    if worker.reset_prefix_cache() is False:
                        raise RuntimeError("cache reset failed")
                    observe = run_id + 1 == args.repeat_probes
                    for _ in range(args.repeats+1):
                        res = worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
                        if digest(res["token_ids"]) != gold:
                            raise RuntimeError("complete prompt did not reproduce")
                    for suffix in alternate_suffixes(args.model_dir, ids[-128:]):
                        if observe:
                            worker.engine.collective_rpc("ds41_trace_begin")
                        trial = worker.infer(dict(token_ids=ids[:-128]+suffix, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
                        trace = None
                        if observe:
                            (trace,) = [s for s in worker.engine.collective_rpc("ds41_trace_end") if s is not None]
                        row = dict(rep=run_id, trace=trace, **probe_result(ids, suffix, trial))
                        f.write(json.dumps(row)+"\n")
                        f.flush()
        emit("completed")
    finally:
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=LENGTHS, choices=LENGTHS)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--memory", type=float, default=.90)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--check-boundaries", action="store_true", help="check two suffixes at five KV boundaries")
    p.add_argument("--no-apc", action="store_true", help="diagnose cold requests only")
    p.add_argument("--trace-parity", action="store_true", help="fingerprint untimed prefill and proposal rows")
    p.add_argument("--capacity", type=int, help="minimum model capacity for subset replays")
    p.add_argument("--repeat-probes", type=int, default=0, help="repeat full warmup and probes after APC resets")
    p.add_argument("--trace-prefill", action="store_true",
                   help="trace the cold 6K control and probes, excluding all timed repeats")
    p.add_argument("--profile-lengths", nargs="+", type=int, default=[], choices=LENGTHS,
                   help="separate eight-worker Level1 captures after normal measurements and probes")
    args = p.parse_args()
    if args.trace_prefill and args.lengths[0] != 6144:
        p.error("prefill traces require a clean 6K first case")
    if (args.profile_lengths or args.trace_prefill) and (
            args.trace_parity or args.repeat_probes or args.no_apc
            or len(set(args.profile_lengths)) != len(args.profile_lengths)
            or not set(args.profile_lengths).issubset(args.lengths)):
        p.error("profiling needs measured APC cases without other worker trace extensions")
    if args.repeat_probes and (args.repeat_probes < 2 or args.no_apc or 6144 not in args.lengths):
        p.error("--repeat-probes needs APC, at least two replays and the 6K prompt")
    if args.trace_parity and not args.check_boundaries:
        p.error("--trace-parity needs --check-boundaries")
    if args.check_boundaries and (6144 not in args.lengths or args.no_apc):
        p.error("--check-boundaries requires the 6144 prompt and prefix caching")
    run(args)
