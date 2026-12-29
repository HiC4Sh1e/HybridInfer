"""One clean cold request, two probes and resident same-layout ablations on HybridInfer Direct."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950.options import engine_options
from hybridinfer.backends.vllm_ascend.ascend950.steps import StepGraphs
from hybridinfer.backends.vllm_ascend.ascend950.rank import RoundMetadata
from hybridinfer.models.ds41 import digest
if __package__:
    from .ds41_compare import LENGTHS, barrier, device_trace
    from .vllm_ds41 import comparison_input, alternate_suffixes, probe_result
else:
    from ds41_compare import LENGTHS, barrier, device_trace
    from vllm_ds41 import comparison_input, alternate_suffixes, probe_result


def schedule(arms, repeats):
    if repeats < 3 or len(set(arms)) != len(arms) or not arms:
        raise ValueError("need distinct arms and three or more repeats")
    for rep in range(repeats + 1):
        # One common control. Each candidate sees AB, BA, AB... against
        # that control. Rotate the candidates after each adjacent pair.
        order = arms[1:]
        if order:
            offset = (max(0, rep-1)//2) % len(order)
            order = order[offset:]+order[:offset]
        order = arms[:1]+order
        if rep and rep%2 == 0:
            order = order[::-1]
        for position, mode in enumerate(order):
            yield rep, position, mode


class Variant:
    """Each graph owns its own captured tensors and target metadata producer."""
    def __init__(self, target, name):
        self.name = name
        self.steps = target.steps if name == "base" else StepGraphs(target)
        self.producer = None
        if name in ("producer", "both", "stable"):
            from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
            self.producer = RoundMetadata(TargetDeviceMetadata(), name == "stable")
            if name == "stable":
                self.steps.bind_metadata_inputs()

    @contextmanager
    def bind(self, target):
        if target.inline_start is not None or target.pages.live:
            raise RuntimeError("variant switch requires an idle request boundary")
        with patch.multiple(target, steps=self.steps, round_forward=self.steps.round,
                            target_metadata=self.producer, full_decode_context=self.name in ("full", "both")):
            yield


def repeat(result, ids, gold, cold):
    actual = digest(result["token_ids"])
    hit, = result["cache_hits"]
    if len(result["token_ids"]) != MIN_OUTPUT or actual != gold or hit != (0 if cold else len(ids)-128):
        raise RuntimeError("repeat answer or cache hit mismatch")
    return dict(output_tokens=MIN_OUTPUT, output_digest=actual, hits=max(0,hit-1024), hit_rate=max(0,hit-1024)/(len(ids)-1024),
                ok=True, **result["stats"])


@torch.inference_mode()
def run(args, cfg):
    writer = dist.get_rank() == 0

    def emit(event, **row):
        if writer:
            with args.output.open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(event=event, backend="direct", **row))+"\n")
            print(event, row.get("length"), row.get("mode"), row.get("rep"),
                  row.get("tpot_ms"), row.get("output_digest", "")[:12], flush=True)

    barrier()
    start = perf_counter()
    worker = create(dict(model="ds41", backend="vllm-ascend", mode="direct", vllm_config=cfg, kv_bytes=args.kv_gib << 30,
                         dspark=True, graphs=True, round_graph=True, inline_context=True, sharded_heads=True,
                         paired_engram=True, pinned_round=True, fused_round_io=True, compiled_prefill=True))
    try:
        target = worker.target
        variants = {name:Variant(target, name) for name in args.arms}
        barrier()
        emit("loaded", startup_s=perf_counter()-start, capacity=args.capacity, chunk=args.chunk, arms=args.arms,
             primary=args.primary, repeats=args.repeats, compiled_prefill=True)
        for n in args.lengths:
            ids, gold = comparison_input(args.model_dir, args.tpot41, n)
            worker.unpin()
            emit("prefix", length=n, full_input=digest(ids), reference=gold)
            with variants[args.primary].bind(target):
                cold, key = worker.prime(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True, dspark=True),
                                         len(ids)-128)
                emit("request", mode="clean", length=n, rep=0, phase="warmup", **repeat(cold, ids, gold, True))
                request = dict(prefix_ids=[key], suffix_ids=ids[-128:], max_new_tokens=MIN_OUTPUT, dspark=True, ignore_eos=True)
                for i in range(1,6):
                    result = worker.infer(request)
                    emit("request", mode="clean", length=n, rep=i, phase="measure",
                         **repeat(result, ids, gold, False))
                if n == 6144:
                    for suffix in alternate_suffixes(args.model_dir, ids[-128:]):
                        result = worker.infer(dict(request, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT))
                        emit("prompt_probe", mode="clean", **probe_result(ids, suffix, result))

            if n == 6144 and args.layout_study:
                # Reuse the independent model launch only after the first-start
                # answers are recorded. The study and re-prime are not timings.
                if __package__:
                    from .ds41_cache_direct import study
                else:
                    from ds41_cache_direct import study
                trial = SimpleNamespace(
                    output=args.output.with_suffix(".layout.jsonl"), capacity=args.capacity, chunk=args.chunk,
                    compiled_prefill=True, target_metadata=False, full_decode_context=False, attention_trace=True,
                    no_trace=False, layout=args.layout_study[0], alternate_layout=args.layout_study[1],
                    cases=("initial", "reverse", "producer", "natural", "alternate"),
                    prefill_producer=("producer", "natural", "alternate"))
                study(worker, trial, ids, gold, list(alternate_suffixes(args.model_dir, ids[-128:])))
                worker.unpin()
                with variants[args.primary].bind(target):
                    cold, key = worker.prime(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True, dspark=True),
                                             len(ids)-128)
                    emit("restored", length=n, phase="warmup", **repeat(cold, ids, gold, True))
                    request["prefix_ids"] = [key]

            # Keep clean-start quality and timing distinct from all resident trials.
            for rep, order, mode in schedule(args.arms, args.repeats):
                with variants[mode].bind(target):
                    barrier()
                    graph = target.steps.graphs["inline_heads"]
                    before = graph.replays
                    result = worker.infer(request)
                    spec = result["stats"]["speculative_decoding"]
                    if graph.replays-before != len(spec["rounds"]):
                        raise RuntimeError("candidate did not replay the measured graph")
                    emit("paired", length=n, mode=mode, rep=rep, order=order,
                         phase="measure" if rep else "warmup", replays=graph.replays-before,
                         metadata_builds=getattr(variants[mode].producer, "builds", 0),
                         metadata_reuses=getattr(variants[mode].producer, "reused", 0),
                         **repeat(result, ids, gold, False))
            for mode in args.arms:
                with variants[mode].bind(target):
                    if n == 6144:
                        for suffix in alternate_suffixes(args.model_dir, ids[-128:]):
                            result = worker.infer(dict(request, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT))
                            emit("resident_probe", mode=mode, **probe_result(ids, suffix, result))
                    if n in args.profile_lengths and mode == args.profile_arm:
                        trace = device_trace(worker, request, direct=True, expected=gold,
                                             folder=args.output.parent/f"device-{n}")
                        emit("device_trace", mode=mode, ranks=8, length=n, output_digest=gold,
                             speculative_decoding=trace)
        emit("completed")
    finally:
        worker.close()


if __name__ == "__main__":
    from vllm_ds41_rank import distributed_rank
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--tpot41", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS[:5])
    p.add_argument("--capacity", type=int, default=262144+1024+MIN_OUTPUT+16)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--kv-gib", type=int, default=4)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--arms", choices=("base", "full", "producer", "both", "stable"), nargs="+", default=["base","producer"])
    p.add_argument("--primary", default="base", help="graph for the first complete prompt and clean-start probes")
    p.add_argument("--profile-arm", default="base")
    p.add_argument("--profile-lengths", nargs="+", type=int, default=[])
    p.add_argument("--layout-study", nargs=2, type=Path, metavar=("ORIGINAL", "ALTERNATE"),
                   help="run separate untimed placement controls after recording clean probes")
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    if args.layout_study and (args.chunk != 2048 or args.output.with_suffix(".layout.jsonl").exists()
                              or not all(p.is_file() for p in args.layout_study)):
        p.error("expected two layout files, chunk 2048 and an unused study path")
    if (args.output.exists() or args.lengths[0] != 6144 or len(set(args.lengths)) != len(args.lengths)
            or args.capacity < max(args.lengths)+1024+MIN_OUTPUT+16 or args.kv_gib < 1 or args.primary not in args.arms
            or len(set(args.arms)) != len(args.arms) or args.repeats < 3
            or not set(args.profile_lengths).issubset(args.lengths)
            or (args.profile_lengths and args.profile_arm not in args.arms)):
        p.error("need a clean output, distinct arms and measured lengths starting with 6144 at matching capacity")
    settings = engine_options(dict(model_dir=args.model_dir, prefill_chunk=args.chunk,
                                   max_seq_len=args.capacity, trust_remote_code=args.trust_remote_code))
    with distributed_rank(settings) as cfg:
        run(args, cfg)
