"""B1 token-level smoke and optional archived TP8 comparison. Run as one controller."""
import argparse
import json
from pathlib import Path
import time

from hybridinfer import create
from hybridinfer.models.ds41 import BASE, digest


from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, prefix_hashes
if __package__:
    from .ds41_inputs import alternate_suffixes, comparison_input
else:
    from ds41_inputs import alternate_suffixes, comparison_input


def probe_result(ids, suffix, result):
    tokens = result["token_ids"]
    if len(tokens) != MIN_OUTPUT:
        raise RuntimeError("expected 1024 probe tokens")
    return dict(length=6144, suffix=len(suffix), input_digest=digest(ids[:-128]+suffix),
                cached_tokens=result.get("cache_hits", [None])[0],
                packet_counts=[n for _, n in result["stats"].get("packets", [])],
                output_digest=digest(tokens), prefix_digests=prefix_hashes(tokens),
                speculative_decoding=result["stats"]["speculative_decoding"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--tpot41", type=Path, required=True)
    parser.add_argument("--length", type=int, default=6144, choices=(6144, 16384, 65536, 131072, 262144, 524288))
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--input-only", action="store_true", help="CPU only, validate the input digest")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if a.repeats < 1:
        parser.error("--repeats must be positive")
    ids, gold = comparison_input(a.model_dir, a.tpot41, a.length)
    config = dict(model="ds41", backend="vllm-ascend", mode="engine", model_dir=str(a.model_dir),
                  max_seq_len=max(16384, len(ids)+4096), prefill_chunk=a.prefill_chunk,
                  enable_prefix_caching=a.enable_prefix_caching, trust_remote_code=a.trust_remote_code)

    def log(**event):
        line = json.dumps(event)
        print(line, flush=True)
        if a.output:
            with a.output.open("a", encoding="utf-8") as out:
                out.write(line + "\n")

    log(event="input", length=a.length, total=len(ids), input_digest=digest(ids), reference=gold)
    if a.input_only:
        return
    start = time.perf_counter()
    worker = create(config)
    try:
        log(event="loaded", startup_s=time.perf_counter()-start, profile=worker.profile,
            max_seq_len=config["max_seq_len"], prefill_chunk=a.prefill_chunk,
            enable_prefix_caching=a.enable_prefix_caching)
        for rep in range(a.repeats + 1):
            result = worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
            actual = digest(result["token_ids"])
            log(event="request", phase="measure" if rep else "warmup", rep=rep,
                output_digest=actual, matches_tp8=(actual == gold), cache_hits=result["cache_hits"],
                **result["stats"])
            if actual != gold:
                raise RuntimeError("output differs from TP8 reference")
    finally:
        worker.close()
    log(event="closed", healthy=worker.health())


if __name__ == "__main__":
    main()
