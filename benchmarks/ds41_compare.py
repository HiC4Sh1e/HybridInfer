"""One sample definition for stock TP8, tuned Ascend950 and direct DS41 ranks."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock
from unittest.mock import patch

import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, rejection_schedule
from hybridinfer.backends.tpot41.ascend950.tpot41_profiles import PROFILES
from hybridinfer.models.ds41 import BASE, digest
from hybridinfer.core.timing import delivery_stats, round_timing
if __package__:
    from .vllm_ds41 import comparison_input
else:
    from vllm_ds41 import comparison_input

LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)


def barrier():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def memory():
    free, total = torch.npu.mem_get_info()
    usage = torch.tensor([torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved(), total-free],
                         device="npu", dtype=torch.int64)
    dist.all_reduce(usage, op=dist.ReduceOp.MAX)
    return dict(zip(("allocated_peak_mib", "reserved_peak_mib", "used_mib"), [b/2**20 for b in usage.tolist()]))


@contextmanager
def ranks(args):
    if args.backend == "direct":
        from vllm_ds41_rank import distributed_rank
        from hybridinfer.backends.vllm_ascend.ascend950.options import engine_options
        settings = engine_options(dict(model_dir=args.model_dir, prefill_chunk=args.chunk,
                                       max_seq_len=max(16384, max(args.lengths)+BASE+MIN_OUTPUT+16),
                                       trust_remote_code=args.trust_remote_code))
        with distributed_rank(settings) as cfg:
            yield dict(backend="vllm-ascend", mode="direct", vllm_config=cfg, kv_bytes=args.kv_gib << 30,
                       dspark=args.dspark, paired_engram=args.paired_engram, pinned_round=args.pinned_round,
                       compiled_prefill=args.compiled_prefill, fused_round_io=args.fused_round_io)
    else:
        os.environ["TPOT41_ROOT"] = str(args.tpot41.resolve())
        sys.path.insert(0, str(args.tpot41))
        if "LOCAL_RANK" not in os.environ:
            from start import _discover_runtime_env
            env = _discover_runtime_env()
            os.execve(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                       "--nproc-per-node=8", *sys.argv], env)
        import torch_npu  # noqa: F401
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("hccl")
        try:
            if args.tpot41_profile:
                yield dict(backend="tpot41", mode="batch", model_dir=args.model_dir, max_slots=1, batch_sizes=(1,),
                           kv_mode="contiguous", prefill_graph=True, tpot41_profile=args.tpot41_profile,
                           max_seq_len=max(524288, max(args.lengths)+2048))
                return
            tuned = args.backend == "ascend950"
            yield dict(backend="tpot41", mode="batch", model_dir=args.model_dir, max_slots=1, batch_sizes=(1,),
                       prefill_graph=True, optimized=tuned, capture_reindex=False, fusion="none",
                       variants=("v11", "v14", "v19") if tuned else ())
        finally:
            dist.destroy_process_group()


def native_request(worker, request, *, on_first=None):
    from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls
    events = []

    def observer(tag, idx, data):
        if tag in ("first", "packet"):
            events.append((clock(), data))
            if tag == "first" and on_first is not None:
                on_first()

    start = clock()
    result = worker.infer(request, observer=observer, ignore_eos=True)
    end = clock()
    deliveries = [(events[0][0], 1)]
    rounds, sent = [], 1
    for stamp, data in events[1:]:
        cursor, kept, accepted = map(int, controls(data)[0])
        count = min(kept, request["max_new_tokens"]-sent)
        if count > 0:
            deliveries.append((stamp, count))
            rounds.append([cursor-kept, accepted, count])
            sent += count
    if sent != request["max_new_tokens"]:
        raise RuntimeError("incomplete native delivery trace")
    stats = delivery_stats(deliveries, start, end, sent)
    accepted = sum(r[1] for r in rounds)
    stats.update(packets=[[(t-start)/1e6, n] for t, n in deliveries],
                 speculative_decoding=dict(rounds=rounds, draft_tokens=len(rounds)*5,
                                           accepted_tokens=accepted, draft_acceptance_rate=accepted/(5*len(rounds))))
    stats.update(round_timing(stats["packets"], stats["speculative_decoding"]))
    result["stats"] = stats
    return result


def device_trace(worker, request, *, direct, expected, folder):
    """Trace a separate decode on all eight TP ranks. Delay analysis until after the lease."""
    import torch_npu.profiler as prof
    folder = folder / f"rank-{dist.get_rank()}"
    folder.mkdir(parents=True, exist_ok=False)
    capture = prof.profile(
        activities=[prof.ProfilerActivity.NPU],
        on_trace_ready=prof.tensorboard_trace_handler(str(folder), analyse_flag=False),
        experimental_config=prof._ExperimentalConfig(
            profiler_level=prof.ProfilerLevel.Level1,
            aic_metrics=prof.AiCMetrics.PipeUtilization,
            data_simplification=False))
    started = False

    def begin():
        nonlocal started
        if started:
            raise RuntimeError("duplicate first token")
        capture.start()
        started = True
        barrier()

    barrier()
    try:
        if direct:
            prefill = worker._prefill

            def first(*args, **kwargs):
                token = prefill(*args, **kwargs)
                begin()
                return token

            with patch.object(worker, "_prefill", first):
                result = worker.infer(request)
        else:
            result = native_request(worker, request, on_first=begin)
        torch.npu.synchronize()
    finally:
        if started:
            capture.stop()
    ok = started and digest(result["token_ids"]) == expected and len(result["token_ids"]) == MIN_OUTPUT
    flag = torch.tensor(int(ok), dtype=torch.int32, device="npu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item():
        raise RuntimeError("device trace did not reproduce the reference")
    return result["stats"]["speculative_decoding"]


def select_graphs(worker, mode):
    worker.target.set_step_graphs(mode == "dspark_step_graph",
                                  joint=mode in ("dspark_round_graph", "dspark_context_graph", "dspark_heads_graph",
                                                 "dspark_inline_graph", "dspark_inline_heads_graph"),
                                  context=mode in ("dspark_context_graph", "dspark_heads_graph"),
                                  heads=mode in ("dspark_heads_graph", "dspark_inline_heads_graph"),
                                  inline=mode in ("dspark_inline_graph", "dspark_inline_heads_graph"))


def check_rollback(worker, request, greedy):
    """Inject known rejection locations after real draft forwards, outside all timed runs."""
    if len(greedy) != request["max_new_tokens"]:
        raise ValueError("rollback test needs the full greedy reference")
    sequence = rejection_schedule(len(greedy))
    propose = worker.target.propose
    origin = worker.target.pages.prefix + len(request["suffix_ids"])
    observed = []

    def forced(anchor, start, proposed):
        k = sequence[len(observed)]
        offset = start-origin
        if len(proposed) != 5 or anchor != greedy[offset]:
            raise RuntimeError("diverged before the controlled verification")
        observed.append(offset)
        chosen = greedy[offset+1:offset+1+k] + proposed[k:]
        if k < 5:
            chosen[k] = (greedy[offset+1+k]+1) % 129280
        return chosen

    def controlled(anchor, start):
        return forced(anchor, start, propose(anchor, start))

    joint = getattr(worker.target, "round_forward", None)

    def controlled_joint(anchor, start, history):
        overrides = forced(anchor, start, [-1]*5)
        return joint(anchor, start, history, overrides=overrides)

    method = ("round_forward", controlled_joint) if joint is not None else ("propose", controlled)
    with patch.object(worker.target, *method):
        result = worker.infer(dict(request, dspark=True))
    trace = result["stats"]["speculative_decoding"]["rounds"]
    frontier, expected = origin, []
    for count in sequence:
        expected.append([frontier, count, count+1])
        frontier += count+1
    if trace != expected or result["token_ids"] != greedy:
        raise RuntimeError("target verification or committed history differs after rejection")
    return dict(output_digest=digest(result["token_ids"]), rounds=trace)


@torch.inference_mode()
def run(args, setup):
    def emit(event, **row):
        if dist.get_rank() == 0:
            line = json.dumps(dict(event=event, backend=args.backend, **row))
            print(line, flush=True)
            with args.output.open("a", encoding="utf-8") as f:
                f.write(line+"\n")

    direct = args.backend == "direct"
    paired = (args.pair_steps or args.pair_rounds or args.pair_context or args.pair_heads
              or args.pair_inline or args.pair_inline_heads)
    barrier()
    start = clock()
    worker = create(dict(model="ds41", **setup))
    try:
        barrier()
        extra = {}
        if args.tpot41_profile:
            e = worker.engine
            extra.update(tpot41_profile=args.tpot41_profile, target_40l=e._fuse_target_40l,
                         draft_chain=e._fuse_draft_chain, verifier_seed=e._fuse_verifier_seed,
                         draft_tail_input=e._fuse_draft_tail_input,
                         row_split=getattr(e.fused_target_40l, "row_split", False),
                         capacity=setup["max_seq_len"])
        emit("loaded", startup_s=(clock()-start)/1e9, paired_engram=args.paired_engram, **extra,
             pinned_round=args.pinned_round, compiled_prefill=args.compiled_prefill,
             fused_round_io=args.fused_round_io, full_warmup=args.full_warmup, **memory())
        for length in args.lengths:
            ids, expected = comparison_input(args.model_dir, args.tpot41, length)
            worker.unpin()
            barrier()
            torch.npu.reset_peak_memory_stats()
            start = clock()
            if direct:
                handles = [worker.pin_pages(ids, len(ids)-128) if args.full_warmup else worker.pin(ids[:-128])]
            else:
                handles = worker.load_prefixes([(args.cache/str(length-128), ids[BASE:-128])])
            barrier()
            elapsed = (clock()-start)/1e9
            emit("prefix", length=length, full_input=digest(ids), install_s=elapsed, **memory())
            modes = ["greedy"] if direct else [args.backend]
            if direct and args.dspark:
                modes.append("dspark")
            if direct and args.graphs:
                modes.append("dspark_graph" if args.dspark else "greedy_graph")
            if paired:
                if not worker.target.graphs:
                    worker.target.set_graphs(True)
                modes = ["dspark_graph", "dspark_round_graph" if args.pair_rounds else "dspark_step_graph"]
                if args.pair_context:
                    modes = ["dspark_round_graph", "dspark_context_graph"]
                if args.pair_heads:
                    modes = ["dspark_context_graph", "dspark_heads_graph"]
                if args.pair_inline:
                    modes = ["dspark_context_graph", "dspark_inline_graph"]
                if args.pair_inline_heads:
                    modes = ["dspark_heads_graph", "dspark_inline_heads_graph"]
                schedule = [(mode, rep) for rep in range(args.repeats+1)
                            for mode in (modes[::-1] if rep and rep % 2 == 0 else modes)]
            else:
                schedule = [(mode, rep) for mode in modes for rep in range(args.repeats+1)]
            for mode, rep in schedule:
                if paired:
                    select_graphs(worker, mode)
                elif direct and rep == 0:
                    worker.target.set_graphs(mode.endswith("_graph"))
                request = dict(prefix_ids=handles, suffix_ids=ids[-128:], max_new_tokens=MIN_OUTPUT)
                if direct:
                    request.update(ignore_eos=True, dspark=mode.startswith("dspark"))
                else:
                    request.update(plan="tp8" if args.backend == "tp8" else "auto")
                barrier()
                torch.npu.reset_peak_memory_stats()
                result = worker.infer(request) if direct else native_request(worker, request)
                stats = result["stats"]
                actual = digest(result["token_ids"])
                hits = int(result["cache_hits"][0]) - (BASE if direct else 0)
                good = actual == expected and hits == length-128 and len(result["token_ids"]) == MIN_OUTPUT
                vote = torch.tensor(int(good), dtype=torch.int32, device="npu")
                dist.all_reduce(vote, op=dist.ReduceOp.MIN)
                emit("request", output_tokens=MIN_OUTPUT, mode=mode, length=length, rep=rep, phase="warmup" if rep == 0 else "measure",
                     output_digest=actual, ok=bool(vote.item()), hits=hits, hit_rate=hits/length,
                     e2e_tps=MIN_OUTPUT*1000/stats["elapsed_ms"], decode_tps=1000/stats["tpot_ms"],
                     graph=worker.target.graph_stats() if direct else {}, **stats, **memory())
                if not vote.item():
                    raise RuntimeError("output or hit count disagrees with archived TP8 case")
                if mode == "greedy":
                    greedy = result["token_ids"]
            if length in args.profile_lengths:
                if paired:
                    mode = modes[-1]
                    select_graphs(worker, mode)
                trace = device_trace(worker, request, direct=direct, expected=expected,
                                     folder=args.output.parent / f"device-{length}")
                emit("device_trace", mode=mode, length=length, ranks=dist.get_world_size(), output_digest=expected,
                     speculative_decoding=trace)
            if args.check_rollback:
                barrier()
                if paired:
                    select_graphs(worker, modes[-1])
                    greedy = worker.infer(dict(request, dspark=False))["token_ids"]
                    if digest(greedy) != expected:
                        raise RuntimeError("greedy rollback reference does not match TP8")
                trial = check_rollback(worker, request, greedy)
                barrier()
                emit("controlled_rejections", length=length, **trial)
            if args.trace_rounds:
                from ds41_round_trace import sample
                for mode in modes:
                    select_graphs(worker, mode)
                    barrier()
                    trace = sample(worker, request, expected)
                    if dist.get_rank() == 0:
                        with args.output.with_suffix(".stages.jsonl").open("a", encoding="utf8") as f:
                            f.write(json.dumps(dict(mode=mode, length=length, **trace))+"\n")
            if args.probe_outputs and length == 6144:
                from vllm_ds41 import alternate_suffixes, probe_result
                if paired:
                    select_graphs(worker, modes[-1])
                for suffix in alternate_suffixes(args.model_dir, request["suffix_ids"]):
                    barrier()
                    trial = dict(request, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT)
                    result = worker.infer(trial) if direct else native_request(worker, trial)
                    emit("prompt_probe", mode=modes[-1], **probe_result(ids, suffix, result))
            if args.check_alternate and length == 6144:
                from ds41_round_trace import alternate_prompts, check_local_rows
                if args.isolate_target:
                    emit("local_fp4", length=length, max_abs=check_local_rows(worker))
                barrier()
                for probe in alternate_prompts(worker, request, args.model_dir, joint=not args.pair_steps,
                                               context=args.pair_context or args.pair_heads,
                                               heads=args.pair_heads or args.pair_inline_heads,
                                               inline=args.pair_inline or args.pair_inline_heads,
                                               isolate=args.isolate_target):
                    if dist.get_rank() == 0:
                        with args.output.with_suffix(".probes.jsonl").open("a", encoding="utf8") as f:
                            f.write(json.dumps(probe)+"\n")
                    # A different draft trajectory need not change a target answer.
                    # Finish the independent stock comparison and record both schedules.
                    if not args.check_boundaries and (not probe["control_equal"] or not probe["rounds_equal"]):
                        raise RuntimeError("alternate prompt diverged from the DSpark control")
                worker.target.set_step_graphs(False)
        if args.check_boundaries:
            from ds41_boundaries import probe_boundaries
            select_graphs(worker, modes[-1])
            barrier()
            diagnostic_ids, _ = comparison_input(args.model_dir, args.tpot41, 6144)
            probe_boundaries(worker, diagnostic_ids, args.model_dir, args.output, direct=True,
                             writer=dist.get_rank() == 0, complete_pages=args.full_warmup)
            barrier()
        if args.trace_parity:
            from ds41_parity_trace import trace_probes
            trace_probes(worker, diagnostic_ids, args.model_dir, args.output, direct=True,
                         writer=dist.get_rank() == 0, complete_pages=args.full_warmup)
            barrier()
        if args.compare_prefills:
            from ds41_boundaries import compare_prefills
            compare_prefills(worker, diagnostic_ids, args.model_dir, args.output, writer=dist.get_rank() == 0)
            barrier()
        emit("completed")
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("tp8", "ascend950", "direct"))
    p.add_argument("model_dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--tpot41-profile", choices=PROFILES,
                   help="use one TPOT41 66e099a graph with its original contiguous KV pointers")
    p.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--profile-lengths", type=int, nargs="+", choices=LENGTHS, default=[],
                   help="collect a separate TP8 device trace after the first token at each listed length")
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--kv-gib", type=int, default=8)
    p.add_argument("--dspark", action="store_true")
    p.add_argument("--graphs", action="store_true")
    pair = p.add_mutually_exclusive_group()
    pair.add_argument("--pair-inline", action="store_true", help="stage private draft KV in the round graph")
    pair.add_argument("--pair-inline-heads", action="store_true", help="inline KV with sharded vocabulary heads")
    pair.add_argument("--pair-heads", action="store_true",
                      help="compare full and sharded vocabulary heads under joint and context replay")
    pair.add_argument("--pair-context", action="store_true",
                      help="compare round replay with and without six-row committed context replay")
    pair.add_argument("--pair-rounds", action="store_true",
                      help="alternate DSpark head-only and single-round graphs in one resident worker")
    pair.add_argument("--pair-steps", action="store_true",
                   help="alternate DSpark head-only and full decode-step graphs in one resident worker")
    p.add_argument("--check-boundaries", action="store_true", help="test identical prompts at five KV splits")
    p.add_argument("--isolate-target", action="store_true",
                   help="probe T6 again after a T1-only history, preserving accepted rows up to the split")
    p.add_argument("--probe-outputs", action="store_true",
                   help="record prefix digests for two 1024-token cross-backend checks at 6K")
    p.add_argument("--check-alternate", action="store_true",
                   help="also check two matched variants of the 6K prompt outside timing")
    p.add_argument("--trace-rounds", action="store_true",
                   help="trace one extra request per arm after each resident comparison")
    p.add_argument("--check-rollback", action="store_true",
                   help="force acceptance counts 0 to 5 over eighteen extra rounds outside timing")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--trace-parity", action="store_true", help="fingerprint untimed prefill and proposal rows")
    p.add_argument("--paired-engram", action="store_true", help="use stock TP8 Engram on the direct verify graph")
    p.add_argument("--pinned-round", action="store_true", help="exchange inline graph I/O via pinned host buffers")
    p.add_argument("--compiled-prefill", action="store_true", help="run the stock variable-length prefill graph")
    p.add_argument("--fused-round-io", action="store_true", help="fuse slot setup and distributed argmax in Triton")
    p.add_argument("--full-warmup", action="store_true", help="pin complete pages from a full warm prompt")
    p.add_argument("--compare-prefills", action="store_true", help="isolate chunk compilation and cache build shape")
    args = p.parse_args()
    if args.lengths is None:
        args.lengths = LENGTHS[:-1] if args.tpot41_profile else LENGTHS
    if args.tpot41_profile:
        expected = "ascend950" if args.tpot41_profile == "five_rows" else "tp8"
        if args.backend != expected:
            p.error(f"{args.tpot41_profile} requires {expected}")
        if 524288 in args.lengths:
            p.error("native profile capacity includes the system prefix, 1024 outputs and a speculative reserve")
    if args.compare_prefills and not (args.check_boundaries and args.compiled_prefill):
        p.error("--compare-prefills needs --check-boundaries --compiled-prefill")
    if args.full_warmup and args.backend != "direct":
        p.error("--full-warmup requires the direct model")
    if args.fused_round_io and not args.pair_inline_heads:
        p.error("--fused-round-io requires --pair-inline-heads")
    if args.compiled_prefill and args.backend != "direct":
        p.error("--compiled-prefill requires the direct model")
    if args.pinned_round and not (args.pair_inline or args.pair_inline_heads):
        p.error("--pinned-round needs an inline graph comparison")
    if args.paired_engram and (args.backend != "direct" or not args.dspark or not args.graphs):
        p.error("--paired-engram needs direct --dspark --graphs")
    if args.trace_parity and not args.check_boundaries:
        p.error("--trace-parity needs --check-boundaries")
    if not set(args.profile_lengths).issubset(args.lengths) or (args.profile_lengths and
            args.backend == "direct" and not args.dspark):
        p.error("profiles require measured lengths and direct replay needs --dspark")
    if args.repeats < 1 or (args.backend != "direct" and not args.cache):
        p.error("positive repeats required, native runs also need trusted --cache snapshots")
    if args.check_rollback and (args.backend != "direct" or not args.dspark):
        p.error("--check-rollback requires direct --dspark")
    paired = (args.pair_steps or args.pair_rounds or args.pair_context or args.pair_heads
              or args.pair_inline or args.pair_inline_heads)
    if paired and (args.backend != "direct" or not args.dspark or not args.graphs or args.repeats < 3):
        p.error("paired replay requires direct --dspark --graphs and at least three pairs")
    if args.isolate_target and not args.check_alternate:
        p.error("--isolate-target requires --check-alternate")
    if args.check_alternate and (6144 not in args.lengths or args.backend != "direct"
                                 or not args.dspark or not args.graphs):
        p.error("--check-alternate requires direct --dspark --graphs with length 6144")
    if args.check_boundaries and (not paired or 6144 not in args.lengths):
        p.error("--check-boundaries requires paired direct replay including 6144")
    if args.trace_rounds and not paired:
        p.error("--trace-rounds needs a paired comparison")
    with ranks(args) as setup:
        run(args, setup)


if __name__ == "__main__":
    main()
