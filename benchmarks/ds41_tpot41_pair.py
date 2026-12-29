"""Alternate the two 40-layer libraries in one B1 engine. Run on a dedicated TP8 node."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from hybridinfer.backends.tpot41.ascend950.ds41 import _capture
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import _Graph
from hybridinfer.backends.tpot41.ascend950.tpot41_profiles import startup
from hybridinfer.models.ds41 import BASE, digest
if __package__:
    from .ds41_compare import LENGTHS, barrier, comparison_input, native_request, ranks
    from .vllm_ds41 import alternate_suffixes
else:
    from ds41_compare import LENGTHS, barrier, comparison_input, native_request, ranks
    from vllm_ds41 import alternate_suffixes


LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
MODES = ("local", "rows")


def add_local_graph(worker):
    """Share all packed weights, layer states and KV pointers. Retain both descriptor tables."""
    from engine.ops_fused import FusedTarget40L
    e = worker.engine
    primary = e.fused_target_40l
    if not primary.row_split or set(worker.graphs) != {(1, "tp8")}:
        raise ValueError("need the five_rows profile before installing the control")
    with startup("five"):
        local = FusedTarget40L(e.model.layers, e.normal_attn, e.indexed_attn, e.target_moe,
                              e.reducer, fused_normal_moe=primary._normal, fused_indexed_moe=primary._indexed)
        if local.row_split or local.lib._name == primary.lib._name:
            raise RuntimeError("control reused row-split library")
        try:
            e.fused_target_40l = local
            graph = _capture(e)
        finally:
            e.fused_target_40l = primary
    worker.local_target = local
    worker.graphs[1, "local"] = _Graph(e, graph, e.g_out_pkt.view(1, 10))
    worker.graphs[1, "rows"] = worker.graphs[1, "tp8"]


def all_ok(ok):
    vote = torch.tensor(int(ok), device="npu", dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    return bool(vote.item())


def inspect_rounds(worker, mode, rounds):
    # Run after timing. The same committed prefill state seeds both replays.
    e = worker.engine
    graph = worker.reset(1, mode)
    picks = [e.model.layers[i].attn._state["picks"] for i in LAYERS]
    packets, indices = [], []
    for i in range(rounds):
        graph.enqueue(i)
        packet = graph.read(i)
        packets.append(packet[0, [0, 1, 4, 5, 6, 7, 8, 9]])
        indices.append(torch.stack(picks).cpu().numpy().reshape(len(LAYERS), 6, 512))
    e.reducer.check()
    return np.stack(packets), np.stack(indices)


def diagnostics(worker, length, rounds):
    a, left = inspect_rounds(worker, "local", rounds)
    b, right = inspect_rounds(worker, "rows", rounds)
    # Max, not a sum over different ranks. Report even a single mismatching element.
    counts = np.count_nonzero(left != right, axis=(0, 2, 3)).tolist()
    values = torch.tensor([int(np.count_nonzero(a != b)), *counts], dtype=torch.int64, device="npu")
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    packet_errors, *diff = values.tolist()
    return dict(length=length, rounds=rounds, ranks=8, packet_differences=packet_errors,
                max_different_ids=dict(zip(LAYERS, diff)), ids_per_layer_per_rank=rounds*6*512)


@torch.inference_mode()
def run(args, setup):
    def emit(event, **fields):
        if dist.get_rank() == 0:
            line = json.dumps(dict(event=event, backend="ascend950", **fields))
            print(line, flush=True)
            with args.output.open("a", encoding="utf8") as f:
                f.write(line+"\n")

    worker = create(dict(model="ds41", **setup))
    try:
        add_local_graph(worker)
        barrier()
        emit("loaded", output_tokens=MIN_OUTPUT, capacity=setup["max_seq_len"], repeats=args.repeats, modes=MODES, ranks=8)
        for n in args.lengths:
            ids, gold = comparison_input(args.model_dir, args.tpot41, n)
            worker.unpin()
            handles = worker.load_prefixes([(args.cache / str(n-128), ids[BASE:-128])])
            request = dict(prefix_ids=handles, suffix_ids=ids[-128:], max_new_tokens=MIN_OUTPUT)
            emit("prefix", length=n, full_input=digest(ids), expected=gold)
            for rep in range(args.repeats+1):
                for mode in (MODES[::-1] if rep and rep % 2 == 0 else MODES):
                    barrier()
                    result = native_request(worker, dict(request, plan=mode))
                    output = digest(result["token_ids"])
                    hits, = result["cache_hits"]
                    ok = all_ok(hits == n-128 and output == gold and len(result["token_ids"]) == MIN_OUTPUT)
                    emit("request", output_tokens=MIN_OUTPUT, mode=mode, length=n, rep=rep, phase="measure" if rep else "warmup",
                         ok=ok, hits=hits, hit_rate=hits/n, output_digest=output, **result["stats"])
                    if not ok:
                        raise RuntimeError("failed prefix or TP8 output check")
            emit("indices", **diagnostics(worker, n, len(result["stats"]["speculative_decoding"]["rounds"])))
            # At 64K these short suffixes can start just below the row boundary.
            for suffix in alternate_suffixes(args.model_dir, ids[-128:]):
                tests = []
                for mode in MODES:
                    barrier()
                    trial = dict(request, plan=mode, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT)
                    tests.append(native_request(worker, trial))
                a, b = tests
                valid = all_ok(a["token_ids"] == b["token_ids"] and len(a["token_ids"]) == MIN_OUTPUT
                               and a["cache_hits"] == b["cache_hits"] == [n-128])
                trace = [r["stats"]["speculative_decoding"]["rounds"] for r in tests]
                emit("probe", length=n, suffix=len(suffix), ok=valid, rounds_equal=all_ok(trace[0] == trace[1]),
                     outputs=[digest(r["token_ids"]) for r in tests])
        emit("completed")
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS[:-1])
    p.add_argument("--repeats", type=int, default=8)
    p.set_defaults(backend="ascend950", tpot41_profile="five_rows")
    args = p.parse_args()
    if 524288 in args.lengths:
        p.error("five_rows capacity 526336 cannot fit 512K + 1024 system + 1024 output + lookahead")
    if args.repeats < 3 or len(args.lengths) != len(set(args.lengths)):
        p.error("use at least three alternating pairs and distinct lengths")
    with ranks(args) as setup:
        run(args, setup)


if __name__ == "__main__":
    main()
