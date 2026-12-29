"""Compare staged B1 prefill with a single native call, then replay fixed decode graphs."""
import os

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, ROUNDS, SIZES, _ring_state, prefill
from .ds41_multi_bench import _agree, flags, prompts_for
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch


def _boundary(lane, start, end, anchor):
    data = dict(_ring_state(lane), anchor=anchor.clone())
    for layer in lane.model.layers:
        a = layer.attn
        if not a.produce:
            continue
        for key in ("kv", "keys"):
            data[f"{a.layer}/{key}"] = getattr(a, key)[:, start//a.r:end//a.r].clone()
        if end % a.r:
            data[f"{a.layer}/tail"] = a.tail.clone()
    return data


def run(e, bench, cache, graphs, root, lengths):
    # LENGTHS identifies the existing prefix snapshots. Report actual prompt
    # lengths separately so these cases cannot be mistaken for the decode matrix.
    suffix = int(os.getenv("DS41_SUFFIX", "257"))
    if suffix <= cache.prefill_chunk:
        raise ValueError("set DS41_SUFFIX larger than DS41_PREFILL_CHUNK")
    if BASE + max(lengths) - 128 + suffix + ROUNDS * bench.STEPS > e.stop_pos:
        raise ValueError("insufficient room for chunked prefill and decode")
    worker = DeepSeekBatch(e, cache, graphs, SIZES)
    for n in lengths:
        prefix = n - 128
        length = prefix + suffix
        if prefix / length < .95:
            raise ValueError("chunked test must reuse at least 95% of the prompt")
        prompts = prompts_for(e, bench.make_pattern(e, length), max(SIZES))
        cache.load(root / str(prefix), prompts[0][:prefix])
        pos = BASE + length
        refs, snapshots = [], []
        for ids in prompts:
            cache.restore()
            anchor = prefill(e, ids[prefix:], BASE + prefix).clone()
            snapshots.append(_boundary(e, BASE + prefix, pos, anchor))
            ref, _, _ = bench.replay(e, graphs["tp8"], _ring_state(e), pos, anchor, bench.STEPS)
            refs.append(ref)
        expected = np.stack(refs, axis=1)
        events = list(worker.prepare_chunks(prompts))
        counts = [min(cache.prefill_chunk, suffix-i) for i in range(0, suffix, cache.prefill_chunk)]
        if ([(x.slot, x.cache_hits, x.chunk_tokens) for x in events] !=
                [(j, prefix, c) for j in reversed(range(len(prompts))) for c in counts]
                or [x.batch_ready for x in events] != [False]*(len(events)-1)+[True]):
            raise RuntimeError("unexpected prefill schedule")
        checks = {}
        for j, (_, anchor, _, _) in enumerate(worker.starts):
            current = _boundary(worker.lanes[j], BASE + prefix, pos, anchor)
            for name, value in snapshots[j].items():
                checks[f"{j}/{name}"] = (value == current[name]).all()
        diff = [k for k, ok in zip(checks, torch.stack(list(checks.values())).tolist()) if not ok]
        bad = _agree(e, bool(diff))
        bench.record("chunked_state", prefix=prefix, length=length, suffix=suffix,
                     hit=prefix/length, chunks=counts, bad_ranks=bad, local_diff=diff[:12])
        if bad:
            raise RuntimeError("chunked prefill changed request state")
        for b in SIZES:
            pk, _, _ = worker.replay(b, bench.STEPS, "tp8")
            errors = _agree(e, flags(pk, expected[:, :b], pos).sum())
            bench.record("chunked_decode", length=length, batch=b, errors=errors,
                         checked_positions=b*ROUNDS*bench.STEPS)
            if errors:
                raise RuntimeError("decode after chunked prefill differs from independent TP8")
    bench.record("chunked_complete")
