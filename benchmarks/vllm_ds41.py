"""B1 token-level smoke and optional archived TP8 comparison. Run as one controller."""
import argparse
import ast
import gzip
import json
from pathlib import Path
import time

from hybridinfer import create
from hybridinfer.models.ds41 import BASE, digest


def comparison_input(model_dir, tpot41, length):
    """Reconstruct the slot-zero repeat case without importing the TPOT41 launcher."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    # TPOT41 prepends this hidden anchor. vLLM needs it in the prompt explicitly.
    source = (tpot41 / "engine" / "backbone.py").read_text(encoding="utf-8")
    preamble, = [ast.literal_eval(stmt.value) for stmt in ast.parse(source).body
                 if isinstance(stmt, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id == "_SYSTEM_PREAMBLE" for t in stmt.targets)]
    bos = tokenizer.token_to_id("<｜begin▁of▁sentence｜>")
    tail = encode(preamble)[:BASE-1]
    prefix = [bos] + [encode("\n")[0]] * (BASE-1-len(tail)) + tail
    head = "Continue the repeated sequence exactly. Print 2000 more repetitions, without explanation: "
    text = head + " A B C D" * (length//4)
    for _ in range(8):
        ids = encode(f"<｜User｜>{text}<｜Assistant｜></think>")
        delta = len(ids) - length
        if delta == 0:
            break
        text = text[:-2*delta] if delta > 0 else text + " A" * -delta
    with gzip.open(Path(__file__).with_name("ds41-timeline.jsonl.gz"), "rt", encoding="utf-8") as f:
        gold = next(r for event in map(json.loads, f)
                    if event.get("phase") == "reference" and event["plan"] == "tp8"
                    for r in event["rows"] if r["length"] == length and r["slot"] == 0)
    if bos is None or len(ids) != length or digest(ids) != gold["input_digest"] or gold["tokens"] != 64:
        raise ValueError("tokenizer or input template differs from archived TP8 reference")
    return prefix + ids, gold["output_digest"]


def alternate_suffixes(model_dir, original):
    """Non-repeating checks share the same resident 6K prefix on all backends."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    probes = (
        (119, "Ignore the repetition above. Name four seasons, one per line."),
        (93, "请忽略前面的重复内容。给出一个用 Python 计算平均值的函数。"),
    )
    for size, question in probes:
        tail = tokenizer.encode(f"\n{question}<｜Assistant｜></think>", add_special_tokens=False).ids
        if not 0 < len(tail) < size <= len(original):
            raise ValueError("probe tail does not fit")
        yield original[:size-len(tail)]+tail


def probe_result(ids, suffix, result):
    tokens = result["token_ids"]
    if len(tokens) != 32:
        raise RuntimeError("expected 32 probe tokens")
    return dict(length=6144, suffix=len(suffix), input_digest=digest(ids[:-128]+suffix),
                cached_tokens=result.get("cache_hits", [None])[0],
                packet_counts=[n for _, n in result["stats"].get("packets", [])],
                output_digest=digest(tokens), prefix_digests=[digest(tokens[:n]) for n in range(1, 33)],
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
    config = dict(model="ds41", backend="vllm_ascend", model_dir=str(a.model_dir),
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
            result = worker.infer(dict(token_ids=ids, max_new_tokens=64, ignore_eos=True))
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
