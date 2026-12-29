"""Output contract for newly generated benchmarks. Runtime requests have no such floor."""
from hashlib import sha256
from numbers import Integral
from struct import pack

MIN_OUTPUT = 1024


def output_length(requested=MIN_OUTPUT):
    if isinstance(requested, bool) or not isinstance(requested, Integral) or requested <= 0:
        raise ValueError("expected a positive integral output length")
    return max(MIN_OUTPUT, int(requested))


def checked_batch(result, batch_size, tokens=MIN_OUTPUT):
    rows = result["token_ids"]
    if len(rows) != batch_size or any(len(row) != tokens for row in rows):
        raise RuntimeError("incomplete fixed-output batch")
    return rows


def repeat_reference(count=MIN_OUTPUT):
    """Slot-zero DS41 repeat benchmark. The first token is the prefill anchor."""
    if type(count) is not int or count < 1:
        raise ValueError("invalid reference size")
    return [35] + ([406, 345, 420, 334] * ((count + 2) // 4))[:count-1]


def prefix_hashes(ids):
    """Incremental digest of each prefix using DS41's little-endian int32 format."""
    current, hashes = sha256(), []
    for token in ids:
        current.update(pack("<i", token))
        hashes.append(current.hexdigest())
    return hashes


def ds41_output():
    import os
    return output_length(int(os.environ.get("DS41_OUTPUT", MIN_OUTPUT)))


def ds41_capacity(length, tokens, batch=1):
    # Longest possible cursor movement, including completed speculative lanes.
    reserve = tokens+4 if batch == 1 else 6*(tokens-1)
    need = 1024+length+reserve+8
    if need > 1 << 20:
        raise ValueError("request plus speculative reserve exceeds 1M")
    return max(526336, (need+2047)//2048*2048)


def rejection_schedule(tokens):
    # A cycle covers every possible draft acceptance (0..5) and delivers 21.
    if tokens < 2:
        raise ValueError("a rollback test needs a token after the first")
    left = tokens - 1
    result = []
    while left:
        count = min(len(result) % 6 + 1, left)
        result.append(count-1)
        left -= count
    return result


def measured_length(rows):
    """Old 64-token logs lack the new output_tokens field. Never pool lengths."""
    lengths = {r.get("output_tokens", 64) for r in rows}
    if len(lengths) != 1:
        raise ValueError("missing or mixed output lengths")
    value, = lengths
    if type(value) is not int or (value != 64 and value < MIN_OUTPUT):
        raise ValueError("invalid output length")
    return value
