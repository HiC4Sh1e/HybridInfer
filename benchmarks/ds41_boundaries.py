"""Probe B1 stock and direct models across controlled cache boundaries, outside timed requests."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from pathlib import Path
import json

if __package__:
    from .vllm_ds41 import alternate_suffixes, probe_result
else:
    from vllm_ds41 import alternate_suffixes, probe_result


def probe_boundaries(worker, ids, model_dir, output, *, direct, writer=True, complete_pages=False):
    """Use unmodified model sampling. The probe never receives reference answers."""
    if len(ids) != 7168:
        raise ValueError("expected the 6K fixture plus 1024 system positions")
    path = Path(output).with_suffix(".boundaries.jsonl")
    if writer and path.exists():
        raise ValueError("use a new probe sidecar")
    for cut in (7040, 6912, 6784, 6144, 0):
        if direct:
            worker.unpin()
            key = (worker.pin_pages(ids[:cut], cut) if complete_pages else worker.pin(ids[:cut])) if cut else None
        for suffix in alternate_suffixes(model_dir, ids[-128:]):
            prompt = ids[:-128] + suffix
            if direct:
                request = (dict(prefix_ids=[key], suffix_ids=prompt[cut:]) if cut
                           else dict(token_ids=prompt))
                request["dspark"] = True
            else:
                if worker.reset_prefix_cache() is False:
                    raise RuntimeError("could not clear the stock prefix cache")
                if cut:
                    # Cache construction only. Decoding here could add a complete page beyond cut.
                    worker.infer(dict(token_ids=ids[:cut], max_new_tokens=1, ignore_eos=True))
                request = dict(token_ids=prompt)
            result = worker.infer(dict(request, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
            row = probe_result(ids, suffix, result)
            if writer:
                with path.open("a", encoding="utf8") as f:
                    f.write(json.dumps(dict(requested_prefix=cut, **row))+"\n")


def compare_prefills(worker, ids, model_dir, output, *, writer=True):
    """Keep the resident decode graph fixed while replaying a 2x2 prefill comparison."""
    path = Path(output).with_suffix(".prefills.jsonl")
    if not worker.target.compiled_prefill or (writer and path.exists()) or len(ids) != 7168:
        raise ValueError("expected compiled prefill, a fresh file and the 6K input")
    try:
        for compiled in (True, False):
            worker.target.compiled_prefill = compiled
            for full in (False, True):
                worker.unpin()
                key = worker.pin_pages(ids, 7040) if full else worker.pin(ids[:7040])
                request = dict(prefix_ids=[key], dspark=True, ignore_eos=True)
                for _ in range(6):
                    worker.infer(dict(request, suffix_ids=ids[-128:], max_new_tokens=MIN_OUTPUT, ignore_eos=True))
                for suffix in alternate_suffixes(model_dir, ids[-128:]):
                    result = worker.infer(dict(request, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
                    if writer:
                        row = dict(compiled=compiled, full=full, **probe_result(ids, suffix, result))
                        with path.open("a", encoding="utf8") as f:
                            f.write(json.dumps(row)+"\n")
    finally:
        worker.target.compiled_prefill = True
