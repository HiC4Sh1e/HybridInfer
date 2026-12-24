"""Fixed-capacity window pages and exact-token prefix matching."""
from collections import OrderedDict
from dataclasses import dataclass
from array import array

import torch


def encode_ids(ids, cfg):
    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1:
            raise ValueError("expected a 1-D sequence of IDs")
        ids = ids.tolist()
    try:
        tokens = array("I", ids)
    except (TypeError, OverflowError) as e:
        raise ValueError("token IDs must be non-negative integers") from e
    if not 0 < len(tokens) <= cfg.max_seq_len:
        raise ValueError("empty prompt or context length exceeded")
    if max(tokens) >= cfg.vocab_size:
        raise ValueError("token outside model vocabulary")
    return tokens.tobytes()


def decode_ids(key):
    ids = array("I")
    ids.frombytes(key)
    return ids.tolist()


@dataclass
class Cursor:
    page: int
    length: int
    anchor: torch.Tensor
    fresh: bool = True


class WindowPages:
    """One page per live sliding window. Long prefixes need no discarded K/V."""
    def __init__(self, cfg, device, dtype):
        self.capacity = cfg.max_batch_size + cfg.prefix_capacity
        self.data = torch.zeros((self.capacity, cfg.layers, 2, cfg.heads, cfg.window,
                                 cfg.dim // cfg.heads), device=device, dtype=dtype)
        self.refs = [0] * self.capacity
        self.free = list(range(self.capacity-1, -1, -1))
        self.copies = 0

    def acquire(self):
        if not self.free:
            raise RuntimeError("no window pages available")
        i = self.free.pop()
        self.refs[i] = 1
        return i

    def share(self, index):
        if self.refs[index] <= 0:
            raise RuntimeError("attempt to share a released page")
        self.refs[index] += 1
        return index

    def drop(self, index):
        if self.refs[index] <= 0:
            raise RuntimeError("page released twice")
        self.refs[index] -= 1
        if not self.refs[index]:
            self.free.append(index)

    def writable(self, index):
        if self.refs[index] == 1:
            return index
        # Readers keep the original. The caller commits an entire fresh
        # window, so copying the old page to the new one is unnecessary.
        result = self.acquire()
        self.drop(index)
        self.copies += 1
        return result


class PrefixStore:
    """Bounded LRU of prompt snapshots. Match bytes, not just a hash."""
    def __init__(self, capacity, pages):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.pages = pages
        self.evictions = 0

    def match(self, tokens):
        key = max((key for key in self.entries if tokens.startswith(key)),
                  key=len, default=None)
        if key is None:
            return None
        self.entries.move_to_end(key)
        return self.entries[key]

    def _make_room(self):
        if len(self.entries) >= self.capacity:
            _, old = self.entries.popitem(last=False)
            self.pages.drop(old.page)
            self.evictions += 1

    def add(self, key, states, anchor):
        self._make_room()
        page = self.pages.acquire()
        self.pages.data[page].copy_(states)
        self.entries[key] = Cursor(page, len(key)//4, anchor.clone())

    def remember(self, key, cursor):
        """Keep a reference to an admitted prompt before its first decode."""
        if key in self.entries:
            self.entries.move_to_end(key)
            return
        self._make_room()
        self.entries[key] = Cursor(self.pages.share(cursor.page), cursor.length, cursor.anchor)

    def clear(self):
        for cursor in self.entries.values():
            self.pages.drop(cursor.page)
        self.entries.clear()
