"""Archived prompt identity and independently defined full-length stock references."""
import ast
import gzip
import json
from pathlib import Path

from hybridinfer.models.ds41 import BASE, digest
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, repeat_reference


def stock_input(model_dir, tpot41, length):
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


def comparison_input(model_dir, tpot41, length, tokens=MIN_OUTPUT):
    full, gold = stock_input(model_dir, tpot41, length)
    expected = repeat_reference(tokens)
    if tokens < MIN_OUTPUT or digest(expected[:64]) != gold:
        raise ValueError("unexpected output length or archived repeat prefix")
    return full, digest(expected)
