"""Extract lengths and common-prefix statistics from public AgentX Weka traces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

SOURCE = ("https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k"
          "/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl")
SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"


def _pairs(requests, block_size, subagent=False):
    previous = None
    for current in requests:
        if current["type"] == "subagent":
            yield from _pairs(current["requests"], block_size, True)
            continue
        if previous and previous["model"] == current["model"]:
            # Hashes are comparable only within the same session. Preserve
            # order and stop at the first mismatch, even if later hashes match.
            hit = 0
            for a, b in zip(previous["hash_ids"], current["hash_ids"]):
                if a != b:
                    break
                hit += block_size
            hit = min(hit, previous["in"], current["in"])
            yield dict(input_tokens=current["in"], output_tokens=current["out"],
                       prefix_tokens=hit, subagent=subagent)
        previous = current


def _eligible(row, min_output):
    n, out, hit = (row[k] for k in ("input_tokens", "output_tokens", "prefix_tokens"))
    return (all(type(t) is int for t in (n, out, hit)) and n + out <= 256000
            and 0 < 0.95 * n <= hit < n and out >= min_output)


def extract(path, count=8, min_output=129):
    """Sample at most one request per session, alternating main and subagents."""
    if count < 1 or min_output < 2:
        raise ValueError("count must be positive and min_output >= 2")
    rows = []
    digest = sha256()
    with Path(path).open("rb") as src:
        for line in src:
            digest.update(line)
            if len(rows) == count:
                continue
            session = json.loads(line)
            if session["hash_id_scope"] != "local" or session["block_size"] != 64:
                raise ValueError("expected session-local 64-token hash blocks")
            for row in _pairs(session["requests"], session["block_size"]):
                if row["subagent"] == bool(len(rows) % 2) and _eligible(row, min_output):
                    rows.append(row)
                    break
    if len(rows) < count:
        raise ValueError(f"found only {len(rows)} eligible sessions for {count} rows")
    if digest.hexdigest() != SHA256:
        raise ValueError("unexpected trace SHA-256, use the pinned source in benchmarks/README.md")
    return dict(source=SOURCE, sha256=SHA256, rows=rows)


def load(path, count, decode_tokens, *, extend_short=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["sha256"] != SHA256 or data["source"] != SOURCE:
        raise ValueError("unexpected source metadata")
    rows = data["rows"][:count]
    from .experiments.benchmark_lengths import MIN_OUTPUT
    minimum = 1 if extend_short and decode_tokens+1 == MIN_OUTPUT else decode_tokens+1
    if len(rows) != count or not all(_eligible(row, minimum) for row in rows):
        raise ValueError("insufficient AgentX rows or output lengths for this benchmark")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--min-output", type=int, default=129)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.trace.resolve():
        parser.error("choose an output path distinct from the raw data")
    sample = extract(args.trace, args.count, args.min_output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
