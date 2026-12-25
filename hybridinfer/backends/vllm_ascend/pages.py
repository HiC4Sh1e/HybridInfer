"""HybridInfer-owned, single-request block tables for the DS41 Ascend layouts."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Group:
    block_size: int
    width: int
    ring: bool = False
    reach: int = 0

    def needed(self, end):
        return 1 if self.ring else (end + self.block_size - 1) // self.block_size


class Pages:
    """One immutable prefix plus one live B1 request. IDs are global across cache groups."""

    def __init__(self, groups, blocks, capacity, device, zero, *, copy_block=None, max_step=None):
        self.groups = tuple(groups)
        if (blocks < 2 or not self.groups or capacity <= 0
                or any(g.width <= 0 or g.block_size <= 0 or (g.ring and g.width != 1) or g.reach < 0
                       for g in self.groups)):
            raise ValueError("invalid KV layout")
        self.capacity, self.blocks, self.device = capacity, blocks, device
        self.max_step = max_step or capacity
        self._table = torch.zeros((len(groups), max(g.width for g in groups)), dtype=torch.int32, device=device)
        self.tables = tuple(self._table[i:i+1, :g.width] for i, g in enumerate(groups))
        self.zero, self.copy_block = zero, copy_block
        self._sizes = torch.tensor([[g.block_size] for g in groups], dtype=torch.int64, device=device)
        self._ring = torch.tensor([[g.ring] for g in groups], dtype=torch.bool, device=device)
        self._divisors = self._sizes.masked_fill(self._ring, capacity + 1)
        self._bases = None
        self.end = self.live = self.peak = self.pinned = self.prefix = self.committed = 0
        self._snapshot = ()

    def unpin(self):
        if self.end:
            raise RuntimeError("cannot release a prefix in use")
        self._snapshot = ()
        self.prefix = self.pinned = 0

    def _plan(self, end, reuse):
        first = self.pinned + 1
        tables, copies, clear = [], [], [0]
        contiguous = not reuse
        for i, g in enumerate(self.groups):
            n = g.needed(end)
            if n > g.width:
                raise ValueError("block table cannot address the requested positions")
            prior = self._snapshot[i] if reuse else ()
            # Only whole, immutable logical pages can be shared. The final partial
            # page and the ring need a private copy before any speculative writes.
            shared = self.prefix // g.block_size if reuse and not g.ring else 0
            fresh = n - shared
            physical = fresh
            if g.reach and not g.ring:
                # Include the open block at either boundary and up to five rejected rows.
                physical = min(fresh, g.needed(g.reach + self.max_step + 5 + g.block_size - 1))
            if physical < fresh:
                contiguous = False
            if first + physical > self.blocks:
                raise MemoryError(f"need at least {first+physical} blocks including null, have {self.blocks}")
            if g.ring:
                clear.append(first)
            if shared < len(prior):
                copies.append((i, prior[shared], first))
            tables.append(tuple(prior[:shared]) + tuple(first + j % physical for j in range(fresh)))
            first += physical
        return first - 1 - self.pinned, tuple(tables), copies, clear, contiguous

    @contextmanager
    def reserve(self, end, *, reuse=False, pin=False, cache_tokens=None, prompt_length=None):
        if self.end:
            raise RuntimeError("KV pages already reserved")
        if not 0 < end <= self.capacity:
            raise ValueError("request exceeds model capacity")
        if (reuse and (not self.pinned or end <= self.prefix)) or (pin and (self.pinned or reuse)):
            raise ValueError("invalid pinned KV request")
        if prompt_length is not None:
            if (type(prompt_length) is not int or not 0 < prompt_length < end
                    or type(cache_tokens) is not int or cache_tokens >= prompt_length):
                raise ValueError("publishing a cold request requires a complete-page cut inside the prompt")
        if cache_tokens is not None:
            boundary = prompt_length if prompt_length is not None else end
            # The decode reservation includes all speculative writes. Keep the
            # prefix's final SWA window resident even at the maximum frontier.
            if (not pin or type(cache_tokens) is not int or not 0 < cache_tokens <= boundary
                    or cache_tokens % 128 or boundary - cache_tokens > 128 or end - cache_tokens > self.max_step
                    or any(cache_tokens % g.block_size for g in self.groups if not g.ring)):
                raise ValueError("need whole pages, <=128 prompt tail rows and at most one chunk beyond the cut")
        count, tables, copies, clear, contiguous = self._plan(end, reuse)
        if copies and self.copy_block is None:
            raise RuntimeError("prefix needs a private tail or ring copy")
        self.end, self.live, self.committed = end, count, self.prefix if reuse else 0
        self.peak = max(self.peak, self.live + self.pinned)
        try:
            for table, ids in zip(self.tables, tables):
                table[0, :len(ids)] = torch.tensor(ids, dtype=torch.int32, device=self.device)
            if contiguous:
                self._bases = torch.tensor([[t[0] * g.block_size] for t, g in zip(tables, self.groups)],
                                           dtype=torch.int64, device=self.device)
            self.zero(clear)
            for args in copies:
                self.copy_block(*args)
            yield
            if pin:
                if self.committed < (end if prompt_length is None else prompt_length):
                    raise RuntimeError("cannot publish an incomplete prefix")
                if cache_tokens is None:
                    self.pinned, self.prefix, self._snapshot = count, end, tables
                else:
                    # A stock APC hit has no C2 ring. These cuts close every
                    # compression group. Never expose the extra warmup rows.
                    # Reserve the full physical range to avoid reusing holes.
                    self._snapshot = tuple(() if g.ring else ids[:cache_tokens // g.block_size]
                                           for g, ids in zip(self.groups, tables, strict=True))
                    self.pinned, self.prefix = count, cache_tokens
        finally:
            self._bases = None
            self.end = self.live = self.committed = 0
            self._table.zero_()

    def commit(self, start, count):
        if start != self.committed or count < 1 or start + count > self.end:
            raise ValueError("invalid KV commit")
        self.committed += count

    def slots(self, positions, start, rows):
        if rows < 1 or rows > self.max_step or start < 0 or start + rows > self.end:
            raise ValueError("unreserved KV positions")
        if self._bases is None:
            return self.indexed_slots(positions)
        out = self._aligned(rows)
        torch.add(self._bases, positions, out=out)
        return out.masked_fill_(self._ring, -1)

    def _aligned(self, rows):
        return torch.empty((len(self.groups), (rows + 15) // 16 * 16),
                           dtype=torch.int64, device=self.device)[:, :rows]

    def indexed_slots(self, positions):
        """Read the live table even when the first capture had contiguous blocks."""
        out = self._aligned(positions.numel())
        columns = positions // self._divisors
        ids = self._table.gather(1, columns)
        torch.add(ids * self._sizes, positions % self._sizes, out=out)
        return out.masked_fill_(self._ring, -1)

    def stats(self):
        result = dict(total=self.blocks, reserved_null=1, active=self.live, peak=self.peak,
                      free=self.blocks - self.live - self.pinned - 1)
        if self.pinned:
            result.update(pinned=self.pinned, prefix_tokens=self.prefix)
        return result
