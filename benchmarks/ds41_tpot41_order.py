"""Untimed TP8 audit with one fixed prefill and adjacent, same-order and self controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from hybridinfer.models.ds41 import BASE, digest
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls
if __package__:
    from .ds41_tpot41_pair import (LAYERS, LENGTHS, add_local_graph, all_ok, alternate_suffixes,
                                    barrier, comparison_input, ranks)
else:
    from ds41_tpot41_pair import (LAYERS, LENGTHS, add_local_graph, all_ok, alternate_suffixes,
                                  barrier, comparison_input, ranks)


# Two passes in opposite order, two consecutive trials per arm. Every graph
# runs four times, twice in each slot. No device reset between runs.
ORDER = ("local", "local", "rows", "rows", "rows", "rows", "local", "local")
CHECKS = (("adjacent", 1, 2), ("local_self", 0, 1), ("rows_self", 2, 3),
          ("first", 0, 2), ("second", 1, 3), ("reverse_first", 4, 6),
          ("reverse_second", 5, 7), ("local_repeat", 0, 6), ("rows_repeat", 2, 4))


def replay(worker, mode, limit):
    graph = worker.reset(1, mode)
    e = worker.engine
    start, anchor, _, _ = worker.starts[0]
    selected = [e.model.layers[i].attn._state["picks"] for i in LAYERS]
    output = [int(anchor.item())]
    cursor = start
    before, drafts, targets, picks, kept = [], [], [], [], []
    # Use a constant odd number of replays per trial. Do not let the number
    # of commits change which slot the next trial occupies. Ignore extra
    # replays beyond the requested output when comparing rounds.
    for i in range(limit - 1):
        graph.enqueue(i)
        packet = graph.read(i)
        if len(output) >= limit:
            continue
        end, count, accepted = map(int, controls(packet)[0])
        if not (end == cursor+count and 1 <= count <= 6 and accepted == count-1):
            raise RuntimeError("invalid round controls")
        before.append(cursor)
        kept.append(count)
        cursor = end
        drafts.append(e.g_block.cpu().numpy().copy().ravel())
        targets.append(packet[0, 4:10])
        picks.append(torch.stack(selected).cpu().numpy().reshape(len(LAYERS), 6, 512))
        output.extend(int(t) for t in targets[-1][:count])
    e.reducer.check()
    if len(output) < limit:
        raise ValueError("short diagnostic output")
    return dict(output=digest(output[:limit]), before=before, kept=kept, draft=np.stack(drafts),
                target=np.stack(targets), picks=np.stack(picks))


def difference(a, b):
    # Only compare indices while the cursor and the actual six input IDs
    # still agree. Count a divergence in a draft before the target launch.
    n = min(len(a["kept"]), len(b["kept"]))
    frontier = next((i for i in range(n) if a["before"][i] != b["before"][i] or
                     not np.array_equal(a["draft"][i], b["draft"][i])), n)
    ids = np.count_nonzero(a["picks"][:frontier] != b["picks"][:frontier], axis=(0, 2, 3))
    target = np.count_nonzero(a["target"][:frontier] != b["target"][:frontier])
    return [-frontier, int(a["output"] != b["output"]), int(a["kept"] != b["kept"]),
            int(frontier < n), int(target), *ids.tolist()]


def audit(worker, suffix, handles, gold):
    for event in worker.prepare_chunks([suffix], prefix_ids=handles):
        if event.cache_hits != len(worker.resident[0].tokens):
            raise ValueError("diagnostic prefix mismatch")
    trials = [replay(worker, mode, MIN_OUTPUT) for mode in ORDER]
    correct = all_ok(all(r["output"] == gold for r in trials) if gold else
                     all(r["output"] == trials[0]["output"] for r in trials))
    diffs = [difference(trials[i], trials[j]) for _, i, j in CHECKS]
    values = torch.tensor(diffs, dtype=torch.int64, device="npu")
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    comparisons = {}
    for (name, _, _), row in zip(CHECKS, values.tolist(), strict=True):
        length, out, changed, inputs, targets, *ids = row
        comparisons[name] = dict(common_rounds=-length, output_changed=bool(out), schedule_changed=bool(changed),
                                 target_input_changed=bool(inputs), target_differences=targets,
                                 max_different_ids=dict(zip(LAYERS, ids)))
    return dict(suffix=len(suffix), ok=correct, output_digests=[r["output"] for r in trials],
                kept=[r["kept"] for r in trials], comparisons=comparisons)


@torch.inference_mode()
def run(args, setup):
    def emit(event, **fields):
        if dist.get_rank() == 0:
            line = json.dumps(dict(event=event, **fields))
            print(line, flush=True)
            with args.output.open("a", encoding="utf8") as f:
                f.write(line+"\n")

    worker = create(dict(model="ds41", **setup))
    try:
        add_local_graph(worker)
        emit("loaded", output_tokens=MIN_OUTPUT, order=ORDER, ranks=8, capacity=setup["max_seq_len"])
        for n in args.lengths:
            ids, expected = comparison_input(args.model_dir, args.tpot41, n)
            worker.unpin()
            handles = worker.load_prefixes([(args.cache / str(n-128), ids[BASE:-128])])
            for suffix in (ids[-128:], *alternate_suffixes(args.model_dir, ids[-128:])):
                barrier()
                gold = expected if len(suffix) == 128 else None
                emit("order", length=n, prompt=digest(ids[:-128]+suffix), reference=gold,
                     **audit(worker, suffix, handles, gold))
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
    p.set_defaults(backend="ascend950", tpot41_profile="five_rows")
    args = p.parse_args()
    if 524288 in args.lengths:
        p.error("five_rows capacity 526336 cannot fit 512K + 1024 system + 1024 output + lookahead")
    with ranks(args) as setup:
        run(args, setup)


if __name__ == "__main__":
    main()
