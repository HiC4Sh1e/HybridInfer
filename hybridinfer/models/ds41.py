"""Hardware-independent token layout for DeepSeek-V4.1 Flash inference."""
from hashlib import sha256

import numpy as np

BASE = 1024
ROUNDS = 6


def digest(ids):
    return sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def validate(ids, vocab, capacity, extra=0):
    if not ids or any(type(t) is not int or not 0 <= t < vocab for t in ids):
        raise ValueError("expected a non-empty sequence of valid token IDs")
    if BASE + len(ids) + extra > capacity - 8:
        raise ValueError("prompt plus decode exceeds the reserved KV bank")
