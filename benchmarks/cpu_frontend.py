"""Verify the new local/cpu worker against independent B1 runs and the archived CPU baseline."""

import argparse
import json
from pathlib import Path

import torch

from hybridinfer import bench
from .check_chunked import matrix

REFERENCE = Path(__file__).parent / "data" / "cpu-1k.json"


def verify(agentx=None):
    reference = json.loads(REFERENCE.read_text(encoding="utf8"))
    cases = {"repeat": ["--decode-block", "8"], "chinese": ["--lengths", "36"]}
    if agentx:
        cases["agentx"] = ["--agentx", str(agentx), "--batches", "2,4,8"]
    result = {}
    for name, options in cases.items():
        args = bench.parse_args(["--case", name, "--warmup", "1", "--reps", "1", *options])
        current = bench.run(args)
        previous = reference["bench"][name]
        if not current["passed"] or current["output_digest"] != previous["output_digest"]:
            raise ValueError(f"{name}: mismatched token IDs")
        keys = (
            "input_digest",
            "input_lengths",
            "batch_size",
            "prefix_hits",
            "output_tokens",
            "output_digest",
            "checked_tokens",
        )
        for row, old in zip(current["results"], previous["results"], strict=True):
            if row["prefix_hit_rate"] < 0.95 or any(row[k] != old[k] for k in keys):
                raise ValueError(f"{name}: workload changed or prefix hit rate below 95%")
        result[name] = dict(
            groups=len(current["results"]),
            output_digest=current["output_digest"],
            checked_tokens=sum(r["checked_tokens"] for r in current["results"]),
            min_batch_hit_rate=min(r["prefix_hit_rate"] for r in current["results"]),
        )
    chunked = list(matrix())
    if chunked != reference["chunked"]:
        raise ValueError("chunking, maximum batch, or progress changed")
    result["chunked"] = dict(
        groups=len(chunked),
        checked_tokens=sum(r["checked_tokens"] for r in chunked),
        min_batch_hit_rate=min(r["hits"] / r["length"] for r in chunked),
    )
    return dict(
        backend="local/cpu",
        model="LocalDecoder",
        torch=torch.__version__,
        source=REFERENCE.name,
        output_tokens=1024,
        compared_to_reference=True,
        skipped=[] if agentx else ["agentx"],
        cases=result,
        groups=sum(r["groups"] for r in result.values()),
        checked_tokens=sum(r["checked_tokens"] for r in result.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--agentx", type=Path, help="include the same extracted shape file as cpu-1k")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    body = json.dumps(verify(args.agentx), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf8", newline="\n")
    print(body)
