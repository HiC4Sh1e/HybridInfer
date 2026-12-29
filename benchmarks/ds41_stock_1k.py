"""B1 stock TPOT41, unmodified graph(s), with and without a restored user prefix."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import PrefixKV, model_identity, sync
from hybridinfer.backends.tpot41.ascend950.tpot41_profiles import options
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, output_length, prefix_hashes, repeat_reference
from hybridinfer.core.timing import delivery_stats, round_timing
from hybridinfer.models.ds41 import BASE, digest, validate
if __package__:
    from .ds41_inputs import alternate_suffixes, stock_input as comparison_input
else:
    from ds41_inputs import alternate_suffixes, stock_input as comparison_input


SIZES = (6144, 16384, 65536, 131072, 262144)
VERSIONS = {"four": "241bc55346e30d94a2f7b1467bee33129d0c062d",
            "five": "66e099a4f36d3f59a108edb8943033993e4aaaf0"}


def flags(profile):
    four = profile == "four"
    return options("five") | {"TPOT41_FUSE_JE_DRAFT_CHAIN": str(int(four)),
                              "TPOT41_MOE_MX8_SHARED": str(int(four)),
                              "TPOT41_MOE_MX4_SHUP": str(int(four)),
                              "TPOT41_MOE_MX8_GATE": "0", "TPOT41_HEAD_MX4": str(int(four)),
                              "TPOT41_ACC_A5_OPS": "", "TPOT41_BACKEND": "bisheng"}


def baseline_env(profile):
    """Isolate historical local controls without changing their archived flags."""
    return flags(profile) | {"TPOT41_INDEX_KEYS": "off", "TPOT41_INDEX_HISTORY": "off",
                             "TPOT41_INDEX_PREFILL": "0"}


def check_graph(e, profile):
    four = profile == "four"
    active = (e._fuse_target_40l, e._fuse_draft_chain, e._fuse_verifier_seed, e._fuse_draft_tail_input,
              e.target_moe.use_mx4_direct, e.draft_moe.use_mx4_direct)
    switched = (getattr(e, "_fuse_je_draft_chain", False), e.target_moe.use_mx8_shared,
                getattr(e.target_moe, "use_mx4_shup", False), getattr(e.spec_ops, "use_head_mx4", False))
    graphs = len(e.npu_graphs) if hasattr(e, "npu_graphs") else 1
    if (not all(active) or not all(v == four for v in switched) or graphs != (2 if four else 1)
            or getattr(e.fused_target_40l, "row_split", False)):
        raise RuntimeError(f"wrong stock graph {active}, {switched}, {graphs}")
    return graphs


def agree(ids):
    value = torch.tensor(list(bytes.fromhex(digest(ids))), device="npu", dtype=torch.int32)
    high = value.clone()
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    if not torch.equal(value, high):
        raise RuntimeError("rank outputs differ")


def packet_cursor(cursor, field, count, accepted, dual):
    # 241bc55 publishes the previous position, 66e099a publishes the next one.
    if field != (cursor if dual else cursor+count) or not 1 <= count <= 6 or accepted != count-1:
        raise ValueError(f"packet mismatch {cursor} {field} {count} {accepted}")
    return cursor+count


def request(e, cache, suffix, limit, profiler=None):
    """Use the stock prefill and graph replay order. Only fixed-size traces ignore EOS."""
    dual = hasattr(e, "npu_graphs")
    start = clock()
    for _, hits, anchor in cache.admit_chunks(suffix, suffix_only=True):
        pass
    cursor = BASE + hits + len(suffix)
    output = [int(anchor.item())]
    packets = [(clock(), 1)]
    if profiler:
        profiler.start()
        sync()
    e._seed_graph_state(cursor, anchor)
    torch.npu.synchronize()
    rounds = []

    def enqueue(index):
        slot = index & 1
        with torch.npu.stream(e.stream):
            if dual:
                e.npu_graphs[slot].replay()
                packet = e.g_out_pkt_ring[slot]
            else:
                e.npu_graph.replay()
                packet = e.g_pkt_ring[slot]
                packet.copy_(e.g_out_pkt)
            e.g_pkt_ready[slot].record(e.stream)
        with torch.npu.stream(e.d2h_stream):
            e.d2h_stream.wait_event(e.g_pkt_ready[slot])
            e.g_pkt_cpu[slot].copy_(packet, non_blocking=True)
            e.g_pkt_copied[slot].record(e.d2h_stream)

    enqueue(0)
    enqueue(1)
    issued = 2
    while len(output) < limit:
        slot = len(rounds) & 1
        e.g_pkt_copied[slot].synchronize()
        packet = e.g_pkt_cpu[slot]
        field, keep, accepted = packet[:2].view(torch.int32)[:3].tolist()
        end = packet_cursor(cursor, field, keep, accepted, dual)
        count = min(keep, limit-len(output))
        output.extend(packet[4:4+count].tolist())
        packets.append((clock(), count))
        rounds.append([cursor, accepted, count])
        cursor = end
        if len(output) + 6*(issued-len(rounds)) < limit:
            enqueue(issued)
            issued += 1
    e.stream.synchronize()
    e.d2h_stream.synchronize()
    end = clock()
    if profiler:
        profiler.stop()
    e.reducer.check()
    agree(output)
    if hits != len(cache.tokens) or issued != len(rounds):
        raise RuntimeError("prefix or lookahead accounting mismatch")
    stats = delivery_stats(packets, start, end, len(output))
    spec = dict(rounds=rounds, draft_tokens=5*len(rounds), accepted_tokens=sum(r[1] for r in rounds))
    spec["draft_acceptance_rate"] = spec["accepted_tokens"]/spec["draft_tokens"]
    stamps = [[(t-start)/1e6, n] for t, n in packets]
    stats.update(round_timing(stamps, spec))
    return output, dict(hits=hits, tokens=len(output), packets=stamps, speculative_decoding=spec,
                        output_digest=digest(output), eos_count=output.count(e.eos_id), **stats)


def capture(folder):
    import torch_npu.profiler as prof
    dest = folder / f"rank-{dist.get_rank()}"
    dest.mkdir(parents=True, exist_ok=False)
    return prof.profile(activities=[prof.ProfilerActivity.NPU],
                        on_trace_ready=prof.tensorboard_trace_handler(str(dest), analyse_flag=False),
                        experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                                                                    data_simplification=False))


def native(e, ids, limit):
    sync()
    stamps, words = [], []
    start = clock()
    for chunk, done, info in e.generate_stream(ids, max_new_tokens=limit):
        if chunk:
            stamps.append((clock(), len(chunk)))
            words.extend(chunk)
    end = clock()
    agree(words)
    if not done or info["prefill_tokens"] != len(ids) or info["rounds"] != len(stamps)-1:
        raise ValueError("native streaming output incomplete")
    stats = delivery_stats(stamps, start, end, len(words))
    return words, dict(tokens=len(words), output_digest=digest(words), rounds=info["rounds"], hits=0,
                       itl_ms=(stamps[-1][0]-stamps[0][0])/1e6/info["rounds"], acceptance=info["acceptance"],
                       native_tpot_ms=info["tpot_ms"], **stats)


@torch.inference_mode()
def run(args):
    from engine import TPOTEngine

    def emit(event, **fields):
        if dist.get_rank() == 0:
            row = dict(event=event, mode=args.profile, **fields)
            with args.output.open("a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
            print(event, args.profile, fields.get("length"), fields.get("rep"),
                  fields.get("ok"), fields.get("tpot_ms"), flush=True)

    start = clock()
    e = TPOTEngine(str(args.model_dir), max_seq_len=524288)
    try:
        sync()
        graphs = check_graph(e, args.profile)
        emit("loaded", revision=VERSIONS[args.profile], startup_s=(clock()-start)/1e9, ranks=8,
             graphs=graphs, flags=flags(args.profile), output_tokens=args.tokens,
             repeats=args.repeats, capacity=524288, lengths=args.lengths)
        cache = PrefixKV(e, model_identity(args.model_dir), prefill_chunk=128)
        expected = repeat_reference(args.tokens)
        for length in args.lengths:
            full, archived = comparison_input(args.model_dir, args.tpot41, length)
            ids = full[BASE:]
            if digest(expected[:64]) != archived:
                raise ValueError("repeat pattern differs from archived input control")
            validate(ids, e.cfg.vocab_size, e.journal.cap, extra=args.tokens+16)
            prefix, suffix = ids[:-128], ids[-128:]
            sync()
            t0 = clock()
            cache.load(args.cache / str(len(prefix)), prefix)
            sync()
            emit("prefix", length=length, install_s=(clock()-t0)/1e9, prompt=digest(full),
                 prefix=digest(prefix), expected=digest(expected))
            for rep in range(args.repeats+1):
                sync()
                words, data = request(e, cache, suffix, args.tokens)
                ok = words == expected and data["hits"] == length-128
                emit("request", rep=rep, phase="measure" if rep else "warmup", length=length,
                     hit_rate=data["hits"]/length, ok=ok,
                     first_difference=next((i for i, (a,b) in enumerate(zip(words,expected),1) if a!=b),None),
                     **data)
                if not ok:
                    raise ValueError("repeated sequence or prefix failed the reference")
            if length == 6144 and args.probes:
                for tail in alternate_suffixes(args.model_dir, suffix):
                    sync()
                    words, data = request(e, cache, tail, args.tokens)
                    emit("probe", length=length, suffix=len(tail), prompt=digest(full[:-128]+tail),
                         prefix_digests=prefix_hashes(words), **data)
            if length in args.profile_lengths:
                sync()
                words, data = request(e, cache, suffix, args.tokens,
                                      capture(args.output.parent / f"device-{length}"))
                if words != expected:
                    raise RuntimeError("profile differs from expected output")
                emit("device_trace", length=length, ranks=8, **data)
        cache.invalidate()
        for length in args.native_lengths:
            full, _ = comparison_input(args.model_dir, args.tpot41, length)
            words, data = native(e, full[BASE:], args.tokens)
            emit("native", length=length, prompt=digest(full), ok=words == expected, **data)
            if words != expected:
                raise RuntimeError("stock generate_stream failed the complete reference")
        emit("completed")
    finally:
        e.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--profile", choices=VERSIONS, required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tokens", type=int, default=MIN_OUTPUT)
    p.add_argument("--lengths", type=int, nargs="+", choices=SIZES, default=SIZES)
    p.add_argument("--native-lengths", type=int, nargs="*", choices=SIZES, default=(6144,))
    p.add_argument("--profile-lengths", type=int, nargs="*", choices=SIZES, default=())
    p.add_argument("--probes", action="store_true")
    args = p.parse_args()
    args.tokens = output_length(args.tokens)
    if args.repeats < 1 or not set(args.profile_lengths).issubset(args.lengths):
        p.error("need a positive repeat count and profiling subset")
    if max([*args.lengths,*args.native_lengths])+BASE+args.tokens+24 > 524288:
        p.error("input and generation must fit the stock KV allocation")
    if args.output.exists():
        p.error("choose an unused output file")
    sys.path.insert(0, str(args.tpot41))
    os.environ.update(baseline_env(args.profile))
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env
        os.execve(sys.executable, [sys.executable, "-m", "torch.distributed.run",
                                  "--standalone", "--nproc-per-node=8", *sys.argv], _discover_runtime_env())
    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
