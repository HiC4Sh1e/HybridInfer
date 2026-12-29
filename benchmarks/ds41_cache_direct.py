"""Replay the clean 6K APC sequence on the model executor. No reference answers go to the model."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950.options import engine_options
from hybridinfer.models.ds41 import digest
if __package__:
    from .ds41_layout import replay, reverse_one_pair
    from .ds41_cache_trace import CacheTrace, describe
    from .vllm_ds41 import comparison_input, alternate_suffixes, probe_result
else:
    from ds41_layout import replay, reverse_one_pair
    from ds41_cache_trace import CacheTrace, describe
    from vllm_ds41 import comparison_input, alternate_suffixes, probe_result


@contextmanager
def placement(pages, offset=0, clear=False):
    """Move all live groups together. Do not recycle from a pinned domain."""
    if pages.end or pages.pinned or type(offset) is not int or offset < 0:
        raise ValueError("expected an unused private pool")
    plan = pages._plan

    def relocated(end, reuse):
        count, tables, copies, zeros, contiguous = plan(end, reuse)
        if copies or offset+pages.pinned+count >= pages.blocks:
            raise ValueError("need a larger private pool and only complete page hits")
        updated = []
        for g, row in zip(pages.groups, tables, strict=True):
            shared = pages.prefix//g.block_size if reuse and not g.ring else 0
            updated.append(row[:shared] + tuple(i+offset for i in row[shared:]))
        if clear:
            begin = offset + pages.pinned + 1
            zeros = [0, *range(begin, begin+count)]
        else:
            zeros = [i+offset if i else 0 for i in zeros]
        return count, tuple(updated), copies, zeros, contiguous

    with patch.object(pages, "_plan", relocated):
        yield


def model_call(worker, call, detailed, writer, record, attention):
    if not writer or not record:
        return call(), None
    target = worker.target
    trace = CacheTrace(target.cache, target.cfg, detailed)
    trace.direct(target)
    if attention and detailed:
        trace.attention()
    try:
        result = call()
    finally:
        snapshot = trace.finish()
    return result, snapshot


def trial(worker, ids, gold, suffixes, case, emit, *, writer, observe=True, attention=False):
    key = None
    for index, suffix in enumerate([None]*6 + suffixes):
        n = MIN_OUTPUT
        base = dict(max_new_tokens=n, dspark=True, ignore_eos=True)
        record = observe and index in (0, 5, 6, 7)
        if index == 0:
            def start():
                return worker.prime(dict(base, token_ids=ids), 7040)
            (result, key), trace = model_call(worker, start, True, writer, record, attention)
        else:
            query = ids[-128:] if suffix is None else suffix
            req = dict(base, prefix_ids=[key], suffix_ids=query)
            result, trace = model_call(worker, lambda: worker.infer(req), index != 5, writer, record, attention)
        hits, = result["cache_hits"]
        expected = 0 if index == 0 else 7040
        if suffix is None:
            row = dict(length=6144, suffix=128, input_digest=digest(ids), cached_tokens=hits,
                       output_digest=digest(result["token_ids"]))
        else:
            row = probe_result(ids, suffix, result)
        emit("sample", case=case, index=index, expected_hits=expected, trace=trace, **row)
        if suffix is None and (len(result["token_ids"]) != MIN_OUTPUT or row["output_digest"] != gold):
            raise RuntimeError("repeat prompt failed")
        if hits != expected:
            raise RuntimeError("incorrect cache hits")


def study(worker, args, ids, gold, suffixes, *, startup=None):
    writer = dist.get_rank() == 0

    def emit(event, **row):
        if writer:
            with args.output.open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(event=event, backend="direct", **row))+"\n")
            print(event, row.get("case"), row.get("index"), row.get("cached_tokens"),
                  row.get("output_digest", "")[:12], flush=True)

    cache, pages = worker.target.cache, worker.target.pages
    emit("loaded", startup_s=startup, resident=startup is None, capacity=args.capacity, chunk=args.chunk,
         blocks=cache.num_blocks, groups=describe(cache), compiled_prefill=args.compiled_prefill,
         layout_replay=args.layout is not None, attention_trace=args.attention_trace,
         full_decode_context=args.full_decode_context, target_metadata=args.target_metadata)
    # The first domain starts at one. The next starts above the entire
    # measured peak including the transient tail and speculative margin.
    layout = json.loads(args.layout.read_text(encoding="utf8")) if args.layout else None
    alternate = json.loads(args.alternate_layout.read_text(encoding="utf8")) if args.alternate_layout else None
    use_producer = set(args.prefill_producer)
    if use_producer:
        from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
        producer = TargetDeviceMetadata()
    for case in args.cases:
        worker.unpin()
        start_page = pages.peak if case in ("shift", "shift-zero") else 0
        if layout is not None and case != "natural":
            selected = alternate if case == "alternate" else layout
            if case == "reverse":
                selected = reverse_one_pair(selected)
            context = replay(worker.target, selected, offset=start_page)
        else:
            context = placement(pages, start_page, case in ("zero", "shift-zero"))
        active = producer if case in use_producer else None
        with context, patch.object(worker.target, "prefill_metadata", active):
            trial(worker, ids, gold, suffixes, case, emit, writer=writer, observe=not args.no_trace,
                  attention=args.attention_trace)
        dist.barrier()
        emit("domain", case=case, offset=start_page, prefill_metadata=active is not None, **worker.kv_stats())
    emit("completed")


@torch.inference_mode()
def run(args, cfg, ids, gold, suffixes):
    start = perf_counter()
    worker = create(dict(model="ds41", backend="vllm-ascend", mode="direct", vllm_config=cfg, kv_bytes=args.kv_gib << 30,
                         dspark=True, graphs=True, round_graph=True, inline_context=True, sharded_heads=True,
                         paired_engram=True, pinned_round=True, fused_round_io=True,
                         compiled_prefill=args.compiled_prefill, target_metadata=args.target_metadata,
                         full_decode_context=args.full_decode_context))
    try:
        study(worker, args, ids, gold, suffixes, startup=perf_counter()-start)
    finally:
        worker.close()


if __name__ == "__main__":
    from vllm_ds41_rank import distributed_rank
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--tpot41", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=262144+1024+MIN_OUTPUT+16)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--kv-gib", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=("initial", "shift", "zero", "shift-zero", "reuse", "natural", "alternate", "producer", "reverse"),
                        default=["initial", "shift", "reuse", "zero", "shift-zero"])
    parser.add_argument("--compiled-prefill", action="store_true")
    parser.add_argument("--target-metadata", action="store_true")
    parser.add_argument("--full-decode-context", action="store_true")
    parser.add_argument("--layout", type=Path, help="only placement data extracted with ds41_layout")
    parser.add_argument("--alternate-layout", type=Path)
    parser.add_argument("--prefill-producer", nargs="+", default=[],
                        help="enable separate stock prefill producer for these conditions only")
    parser.add_argument("--attention-trace", action="store_true")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if (args.output.exists() or args.cases[0] != "initial" or len(set(args.cases)) != len(args.cases)
            or args.kv_gib < 1):
        parser.error("use a new output, a positive KV budget and distinct domains starting with initial")
    allowed = ({"initial", "shift", "natural", "alternate", "producer", "reverse"} if args.layout else
               {"initial", "reuse", "zero", "shift", "shift-zero"})
    if (not set(args.prefill_producer) <= set(args.cases)
            or ("producer" in args.cases and "producer" not in args.prefill_producer)
            or not set(args.cases) <= allowed or ("alternate" in args.cases) != bool(args.alternate_layout)
            or (args.layout and args.chunk != 2048) or (args.no_trace and args.attention_trace)):
        parser.error("incompatible replay conditions")
    inputs, expected = comparison_input(args.model_dir, args.tpot41, 6144)
    variants = list(alternate_suffixes(args.model_dir, inputs[-128:]))
    settings = engine_options(dict(model_dir=args.model_dir, prefill_chunk=args.chunk,
                                   max_seq_len=args.capacity, trust_remote_code=args.trust_remote_code))
    with distributed_rank(settings) as cfg:
        run(args, cfg, inputs, expected, variants)
