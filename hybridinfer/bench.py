"""Run repeat, Chinese, or AgentX-shaped workloads against the local decoder."""
import argparse
from array import array
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from uuid import uuid4

import torch

from . import Engine, EngineConfig, agentx, create
from .experiments.benchmark_lengths import MIN_OUTPUT, output_length

LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)
HEAD = b"Continue the repeated sequence exactly. Print 2000 more repetitions, without explanation: "
CHINESE = "简述投机解码的计算过程。".encode()


def _numbers(values):
    result = []
    for value in values:
        for part in value.upper().split(","):
            n = int(part[:-1]) * 1024 if part.endswith("K") else int(part)
            if n <= 0 or n in result:
                raise ValueError("lengths and batch sizes must be unique positive integers")
            result.append(n)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("repeat", "chinese", "agentx"), default="repeat")
    p.add_argument("--lengths", nargs="+", help="comma- or space-separated, K=1024")
    p.add_argument("--batches", nargs="+", default=["1,2,4,8"])
    p.add_argument("--agentx", type=Path, help="statistics file from python -m hybridinfer.agentx")
    p.add_argument("--prefix-hit-rate", type=float, help="target for synthetic data (default 0.96)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    p.add_argument("--graph", action="store_true", help="capture the Ascend decode operation")
    p.add_argument("--packed", action="store_true", help="retain batched KV between decode calls")
    p.add_argument("--prefill-chunk", type=int, default=1024)
    p.add_argument("--decode-tokens", type=int, default=MIN_OUTPUT-1,
                   help="tokens after the first, promoted to at least 1023")
    p.add_argument("--decode-block", type=int, default=1, help="tokens per host result transfer")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    try:
        a.batches = _numbers(a.batches)
        if a.lengths:
            a.lengths = _numbers(a.lengths)
    except ValueError as exc:
        p.error(str(exc))
    if a.case == "agentx":
        if not a.agentx or a.prefix_hit_rate is not None or a.lengths:
            p.error("--case agentx needs --agentx and takes lengths and hits from that file")
        if a.output and a.output.resolve() == a.agentx.resolve():
            p.error("choose an output path distinct from the AgentX statistics")
    elif a.agentx:
        p.error("--agentx requires --case agentx")
    elif a.prefix_hit_rate is None:
        a.prefix_hit_rate = 0.96
    elif not 0 <= a.prefix_hit_rate < 1:
        p.error("prefix hit rate must be in [0, 1)")
    if a.graph and a.device.split(":")[0] != "npu":
        p.error("--graph is only available on an Ascend NPU")
    if max(a.batches) > 8 or a.reps < 1 or a.warmup < 0 or a.prefill_chunk < 1:
        p.error("batch must be 1..8, reps and chunk positive, warmup non-negative")
    if min(a.decode_tokens, a.decode_block) < 1:
        p.error("decode tokens and block size must be positive")
    a.decode_tokens = output_length(a.decode_tokens + 1) - 1
    if a.case != "agentx":
        a.lengths = a.lengths or LENGTHS
    if max(a.lengths or [256000]) + a.decode_tokens > 1 << 20:
        p.error("input plus decode exceeds the model context")
    return a


def _inputs(a, length):
    batch = max(a.batches)
    if a.case == "agentx":
        # AgentX supplies prompt and cache shapes. Keep observed output lengths
        # in the report, even when a short trace is extended for benchmarking.
        rows = agentx.load(a.agentx, batch, a.decode_tokens, extend_short=True)
        # Synthetic byte IDs, never hash IDs or text from the source traces.
        prompts = []
        for i, row in enumerate(rows):
            n = row["input_tokens"]
            pattern = sha256(f"agentx-{i}".encode()).digest()
            raw = bytes([i]) + pattern * (n // len(pattern) + 1)
            prompts.append(array("I", memoryview(raw)[:n]))
        return prompts, [r["prefix_tokens"] for r in rows], [r["output_tokens"] for r in rows]

    hit = min(length - 1, math.ceil(length * a.prefix_hit_rate))
    pattern = CHINESE if a.case == "chinese" else b" A B C D"
    head = b"" if a.case == "chinese" else HEAD
    raw = head + pattern * (length // len(pattern) + 1)
    first = array("I", memoryview(raw)[:length])
    prompts = [first]
    for i in range(1, batch):
        other = first[:]
        other[-1] = (first[-1] + i) % 256
        prompts.append(other)
    return prompts, [hit] * batch, []


def _prime(engine, prompts, hits, agentx_mode):
    engine.reset()
    engine.synchronize()
    start = perf_counter_ns()
    for prompt, hit in zip(prompts, hits):
        if hit:
            engine.prime(prompt[:hit])
        if not agentx_mode:
            break  # All synthetic rows share exactly this prefix.
    engine.synchronize()
    return (perf_counter_ns() - start) / 1e6


def _reference(engine, prompts, hits, steps):
    # Bypass graph replay and run each request independently on the same
    # model, dtype and prefix cache. Scratch-prefill parity is unit tested.
    decode_fn = engine.decode_fn
    engine.decode_fn = engine.model.decode
    outputs = []
    try:
        for prompt, hit in zip(prompts, hits):
            if engine.prefill([prompt]) != [hit]:
                raise RuntimeError("unexpected prefix match during singleton reference")
            row = engine.decode(steps + 1)[0]
            if len(row) != steps + 1:
                raise RuntimeError("incomplete singleton reference")
            outputs.append(row)
    finally:
        engine.reset()
        engine.decode_fn = decode_fn
    return outputs


def _trial(engine, prompts, a):
    engine.reset()
    engine.synchronize()
    start = perf_counter_ns()
    hits = engine.prefill(prompts)
    anchor = engine.step()
    engine.synchronize()
    end = perf_counter_ns()
    ttft = (end - start) / 1e6
    blocks, samples = [], []
    for offset in range(0, a.decode_tokens, a.decode_block):
        width = min(a.decode_block, a.decode_tokens - offset)
        start = perf_counter_ns()
        block = engine.decode(width)
        engine.synchronize()
        end = perf_counter_ns()
        samples.append(((end - start) / 1e6, width))
        blocks.append(block)
    rows = [[tok] + [t for block in blocks for t in block[i]] for i, tok in enumerate(anchor)]
    if len(rows) != len(prompts) or any(len(r) != a.decode_tokens + 1 for r in rows):
        raise RuntimeError("decoder returned an unexpected token count")
    return rows, hits, ttft, samples


def _latency(samples, tokens):
    # The final host transfer can be partial. Weight its per-token latency
    # by its actual width so it does not count as a complete block.
    ordered = sorted(ms / width for ms, width in samples for _ in range(width))
    elapsed = sum(ms for ms, _ in samples)
    return dict(tpot_ms=elapsed/len(ordered),
                p50_ms=ordered[math.ceil(0.50 * len(ordered)) - 1],
                p95_ms=ordered[math.ceil(0.95 * len(ordered)) - 1],
                p99_ms=ordered[math.ceil(0.99 * len(ordered)) - 1],
                throughput_tps=tokens * 1000 / elapsed, tokens=tokens,
                sample_count=len(samples))


def _measure(engine, prompts, hits, expected, output_lengths, a):
    lengths = [len(p) for p in prompts]
    digest = sha256()
    input_id = sha256()
    for prompt in prompts:
        input_id.update(len(prompt).to_bytes(4, "little"))
        input_id.update(bytes(list(prompt)))
    for _ in range(a.warmup):
        _, actual, _, _ = _trial(engine, prompts, a)
        if actual != hits:
            raise RuntimeError("unexpected warmup prefix match")
    matches = 0
    intervals, ttfts = [], []
    for _ in range(a.reps):
        rows, actual, ttft, measured = _trial(engine, prompts, a)
        if actual != hits:
            raise RuntimeError(f"unexpected prefix hits {actual}, expected {hits}")
        intervals.extend(measured)
        ttfts.append(ttft)
        for row, ref in zip(rows, expected):
            matches += sum(x == y for x, y in zip(row, ref))
            digest.update(bytes(row))

    n = len(prompts) * a.reps
    total = n * (a.decode_tokens + 1)
    result = dict(case=a.case, length=max(lengths), batch_size=len(prompts),
                  input_lengths=lengths, prefix_hits=actual,
                  prefix_hit_rate=sum(actual) / sum(lengths), ttft_ms=mean(ttfts),
                  timing_scope=f"decode_with_host_transfer_block_{a.decode_block}",
                  input_digest=input_id.hexdigest(), output_digest=digest.hexdigest(), output_tokens=a.decode_tokens+1,
                  accuracy=matches / total, passed=matches == total, checked_tokens=total,
                  **_latency(intervals, n * a.decode_tokens))
    if output_lengths:
        result["trace_output_lengths"] = output_lengths
    return result, intervals


def run(a):
    config = EngineConfig(device=a.device, dtype=a.dtype, prefill_chunk=a.prefill_chunk, seed=a.seed)
    if a.device in ("cpu", "cpu:0"):
        engine = create(dict(model="local", backend="cpu", packed_decode=a.packed, **asdict(config)))
    else:
        engine = Engine(config, packed_decode=a.packed)
    prime_ms, results, samples = [], [], []
    try:
        if a.graph:
            from .hardware.ascend950 import enable_graph
            enable_graph(engine)
        for length in sorted(a.lengths or (None,)):
            prompts, hits, out = _inputs(a, length)
            prime_ms.append(_prime(engine, prompts, hits, a.case == "agentx"))
            expected = _reference(engine, prompts, hits, a.decode_tokens)
            for size in a.batches:
                row, measured = _measure(engine, prompts[:size], hits[:size],
                                         expected[:size], out[:size], a)
                results.append(row)
                samples.extend(measured)
                if a.output:
                    print(f"{a.case} length={row['length']} batch={size} "
                          f"TPOT={row['tpot_ms']:.4f} ms p95={row['p95_ms']:.4f} ms "
                          f"hit={row['prefix_hit_rate']:.2%} match={row['accuracy']:.4%}",
                          flush=True)
        total = sum(r["tokens"] for r in results)
        hit = sum(sum(r["prefix_hits"]) for r in results)
        n = sum(sum(r["input_lengths"]) for r in results)
        checked = sum(r["checked_tokens"] for r in results)
        correct = sum(round(r["accuracy"] * r["checked_tokens"]) for r in results)
        digest = sha256("".join(r["output_digest"] for r in results).encode()).hexdigest()
        return dict(schema_version=1, model="LocalDecoder", device=a.device,
                    dtype=str(engine.dtype), seed=a.seed, engine_config=asdict(config),
                    torch_version=torch.__version__, graph=a.graph, packed_decode=a.packed,
                    graph_captures=getattr(engine.decode_fn, "captures", 0),
                    graph_replays=getattr(engine.decode_fn, "replays", 0),
                    graph_eager_calls=getattr(engine.decode_fn, "eager_calls", 0),
                    output_tokens=a.decode_tokens+1, decode_tokens=a.decode_tokens, decode_block=a.decode_block,
                    warmup=a.warmup, reps=a.reps, prime_ms=sum(prime_ms),
                    prefix_hit_rate=hit / n, accuracy=correct / checked,
                    passed=correct == checked, output_digest=digest,
                    results=results, engine_stats=engine.stats(),
                    **_latency(samples, total))
    finally:
        engine.close()


def main(argv=None):
    a = parse_args(argv)
    torch.set_num_threads(1)
    report = run(a)
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(exist_ok=True, parents=True)
        tmp = a.output.with_name(a.output.name + "." + uuid4().hex + ".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(a.output)
    else:
        print(body, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
