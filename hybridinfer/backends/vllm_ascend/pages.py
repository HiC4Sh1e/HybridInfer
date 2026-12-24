"""B1 KV ownership. Manager pages use logical token positions, never TPOT41 byte addresses."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Group:
    block_size: int
    width: int
    ring: bool = False

    def needed(self, end):
        return 1 if self.ring else (end + self.block_size - 1) // self.block_size


class Pages:
    """One active lease. Keep all attention pages until release, even for sliding windows."""

    def __init__(self, groups, blocks, capacity, device, zero):
        self.groups = tuple(groups)
        if (blocks < 2 or not self.groups or capacity <= 0
                or any(g.width <= 0 or g.block_size <= 0 or (g.ring and g.width != 1)
                       for g in self.groups)):
            raise ValueError("invalid KV layout")
        self.capacity, self.blocks, self.device = capacity, blocks, device
        self.tables = tuple(torch.zeros((1, g.width), dtype=torch.int32, device=device)
                            for g in self.groups)
        self.zero = zero
        self._ring = torch.tensor([[g.ring] for g in self.groups], dtype=torch.bool, device=device)
        self._bases = None
        self.end = self.live = self.peak = 0

    @contextmanager
    def reserve(self, end):
        if self.end:
            raise RuntimeError("KV pages already reserved")
        if not 0 < end <= self.capacity:
            raise ValueError("request exceeds model capacity")
        counts = [g.needed(end) for g in self.groups]
        if any(n > g.width for n, g in zip(counts, self.groups)):
            raise ValueError("block table cannot address the requested positions")
        if sum(counts) >= self.blocks:
            raise MemoryError(f"need {sum(counts)} blocks plus null, have {self.blocks}")
        # Ensure admission is atomic. Blocks from different groups may alias the
        # same backing store, so an ID belongs to exactly one group per lease.
        self.end, self.live = end, sum(counts)
        self.peak = max(self.peak, self.live)
        try:
            first = 1
            zero_ids = [0]
            bases = []
            for table, group, count in zip(self.tables, self.groups, counts):
                table[0, :count] = torch.arange(first, first + count, dtype=torch.int32, device=self.device)
                bases.append([first * group.block_size])
                if group.ring:
                    zero_ids.append(first)
                first += count
            self._bases = torch.tensor(bases, dtype=torch.int64, device=self.device)
            self.zero(zero_ids)
            yield
        finally:
            self._bases = None
            self.end = self.live = 0
            for table in self.tables:
                table.zero_()

    def slots(self, positions, start, rows):
        if rows < 1 or start < 0 or start + rows > self.end:
            raise ValueError("unreserved KV positions")
        # Ascend passes 128-byte aligned int64 rows to the metadata builders.
        # The B1 reservation guarantees consecutive block IDs within each group.
        # Build all slot rows at once. A scattered allocator must gather by table instead.
        out = torch.empty((len(self.groups), (rows + 15) // 16 * 16),
                          dtype=torch.int64, device=self.device)[:, :rows]
        torch.add(self._bases, positions, out=out)
        return out.masked_fill_(self._ring, -1)

    def stats(self):
        return dict(total=self.blocks, reserved_null=1, active=self.live, peak=self.peak,
                    free=self.blocks - self.live - 1)
