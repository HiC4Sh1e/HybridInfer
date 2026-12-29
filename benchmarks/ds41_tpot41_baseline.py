"""Untimed default-graph diagnostics. Keep failed requests out of benchmark aggregates."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from hybridinfer import create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, prefix_hashes
from hybridinfer.models.ds41 import BASE, digest
if __package__:
    from .ds41_tpot41_pair import all_ok, alternate_suffixes, barrier, comparison_input, ranks
else:
    from ds41_tpot41_pair import all_ok, alternate_suffixes, barrier, comparison_input, ranks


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
        e = worker.engine
        emit("loaded", output_tokens=MIN_OUTPUT, profile=args.tpot41_profile, target_40l=e._fuse_target_40l, mx4=e.target_moe.use_mx4_direct)
        n = 6144
        ids, expected = comparison_input(args.model_dir, args.tpot41, n)
        prefix = ids[BASE:-128]
        suffixes = (ids[-128:], *alternate_suffixes(args.model_dir, ids[-128:]))
        direct = {}
        for mode in ("native", "fresh", "snapshot", "snapshot_graph"):
            worker.unpin()
            barrier()
            if mode == "fresh":
                worker.pin(prefix)
            if mode.startswith("snapshot"):
                handles = worker.load_prefixes([(args.cache / str(n-128), prefix)])
            for suffix in suffixes:
                k = len(suffix)
                limit = MIN_OUTPUT
                if mode == "native":
                    tokens = []
                    # Preserve the stock stream and restore EOS handling before the next case.
                    eos = e.eos_id
                    try:
                        e.eos_id = -1
                        for words, done, _ in e.generate_stream(prefix+suffix, max_new_tokens=limit):
                            tokens.extend(int(t) for t in words)
                    finally:
                        e.eos_id = eos
                    direct[k] = tokens
                    hits = 0
                else:
                    req = dict(max_new_tokens=limit, plan="tp8")
                    if mode == "fresh":
                        req.update(token_ids=prefix+suffix)
                    else:
                        req.update(prefix_ids=handles, suffix_ids=suffix)
                    if mode == "snapshot_graph" and worker.cache.graphs is None:
                        from hybridinfer.backends.tpot41.ascend950.ds41_prefill_graph import PrefillGraphs
                        worker.cache.graphs = PrefillGraphs(e)
                    result = worker.infer(req, ignore_eos=True)
                    tokens = result["token_ids"]
                    hits, = result["cache_hits"]
                if not all_ok(len(tokens) == limit):
                    raise RuntimeError("incomplete fixed-length baseline")
                current = digest(tokens)
                same = all_ok(tokens == direct[k])
                ok = all_ok(current == expected) if k == 128 else None
                emit("check", length=n, mode=mode, suffix=k, hits=hits, tokens=len(tokens),
                     input_digest=digest(ids[:-128]+suffix), output_digest=current, repeat_ok=ok,
                     same_as_native=same, prefix_digests=prefix_hashes(tokens))
        emit("completed")
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tpot41", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(backend="tp8", tpot41_profile="upstream", lengths=(6144,))
    args = parser.parse_args()
    with ranks(args) as setup:
        setup.update(prefill_graph=False, prefill_chunk=128)
        run(args, setup)


if __name__ == "__main__":
    main()
