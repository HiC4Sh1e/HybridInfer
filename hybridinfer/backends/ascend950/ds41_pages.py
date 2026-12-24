"""Page-backed TP8 compressed KV. No block translation in the decode loop.

The growing C2/C1 banks and their index keys are split into hardware pages.
Journal undo slots and attention use the same *virtual* offsets as TPOT41.
Only immutable complete pages of an explicitly pinned prefix can have aliases.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter


@dataclass(frozen=True)
class Field:
    start: int
    row: int
    ratio: int

    def end(self, position):
        return self.start + position // self.ratio * self.row


@dataclass(frozen=True)
class Layout:
    capacity: int
    size: int
    page: int
    fields: tuple

    @classmethod
    def from_model(cls, engine, page):
        bank = engine.journal.bank
        fields = []
        for layer in engine.model.layers:
            a = layer.attn
            if not a.produce:
                continue
            for view in (a.kv, a.keys):
                if (not view.is_contiguous() or view.size(0) != 1
                        or view.size(1) != engine.journal.cap // a.r):
                    raise ValueError("invalid source KV view")
                fields.append(Field(view.data_ptr()-bank.data_ptr(),
                                    view.element_size()*view.size(2), a.r))
        return cls(engine.journal.cap, bank.nbytes, page, tuple(fields))

    def __post_init__(self):
        if min(self.capacity, self.size, self.page) < 1 or self.page % 2:
            raise ValueError("invalid KV layout")
        cursor = 0
        for f in self.fields:
            if f.start != cursor or f.row < 1 or f.ratio not in (1, 2):
                raise ValueError("KV field layout differs from TPOT41")
            cursor = f.end(self.capacity)
        if cursor != self.size:
            raise ValueError("KV field coverage differs from bank size")

    @property
    def reservation(self):
        return (self.size+self.page-1)//self.page*self.page

    @lru_cache(maxsize=256)
    def regions(self, position):
        """Return occupied pages, whole immutable pages, and private byte slices."""
        if not 0 <= position <= self.capacity:
            raise ValueError("KV position exceeds bank")
        p = self.page
        live, full, edges = set(), set(), []
        for field in self.fields:
            a, b = field.start, field.end(position)
            if a == b:
                continue
            lo, hi = (a+p-1)//p, b//p
            live.update(range(a//p, (b+p-1)//p))
            if lo >= hi:
                edges.append((a, b))
            else:
                full.update(range(lo, hi))
                if a < lo*p:
                    edges.append((a, lo*p))
                if hi*p < b:
                    edges.append((hi*p, b))
        return frozenset(live), frozenset(full), tuple(edges)

    def target(self, end):
        if not 0 <= end <= self.capacity:
            raise ValueError("page request exceeds capacity")
        return min(self.capacity, ((end+2047)//2048 + 1)*2048)

    @lru_cache(maxsize=256)
    def prefix(self, position, share, private_keys):
        """KV and index fields alternate. Replicate keys only if explicitly requested."""
        _, full, edges = self.regions(position)
        if not share:
            return frozenset(), tuple((f.start, f.end(position)) for f in self.fields)
        if not private_keys:
            return full, edges
        # Add full private key spans to the already private partial pages.
        keys = set()
        for f in self.fields[1::2]:
            keys.update(range((f.start+self.page-1)//self.page, f.end(position)//self.page))
        return full-keys, edges + tuple((i*self.page, (i+1)*self.page) for i in sorted(keys))

    def budget(self, slots, rate, share=True, private_keys=False):
        from .ds41 import BASE
        if type(slots) is not int or not 1 <= slots <= 8:
            raise ValueError("max_slots must be between 1 and 8")
        if type(rate) not in (float, int) or not 0 <= rate <= 1:
            raise ValueError("prefix_hit_rate must be a fraction in [0, 1]")
        pos = BASE + int((self.capacity-BASE-8)*rate)//2*2 if rate else 0
        common = len(self.prefix(pos, share, private_keys)[0])
        total = self.reservation//self.page
        return common + slots*(total-common)


class PagePool:
    def __init__(self, layout, vm, *, share=True, private_keys=False):
        if layout.page % vm.granularity:
            raise ValueError("KV page not aligned to device granularity")
        self.layout, self.vm, self.share = layout, vm, share
        self.private_keys = private_keys
        self.nested = False
        self.capacity = None
        self.free = []
        self.unbound = []
        self.alloc_calls = self.free_calls = 0
        self.alloc_ms = self.map_ms = 0.
        self.refs = {}
        self.slots = []
        self.maps = self.unmaps = self.copies = self.high_water = 0

    def _alloc(self):
        start = perf_counter()
        page = self.vm.alloc(self.layout.page)
        self.alloc_ms += (perf_counter()-start)*1000
        self.alloc_calls += 1
        return page

    def preallocate(self, slots, rate, available=None):
        """Reserve the full VA per slot, and separately acquire unbound HBM handles."""
        if self.slots or self.capacity is not None:
            raise RuntimeError("pool already initialized")
        count = self.layout.budget(slots, rate, self.share, self.private_keys)
        size = count*self.layout.page
        if available is not None and available < size:
            raise MemoryError(f"KV pool needs {size} bytes per rank, only {available} available")
        self.capacity = count
        try:
            for _ in range(slots):
                self.unbound.append(Slot(self))
            for _ in range(count):
                self.free.append(self._alloc())
        except Exception as exc:
            self.close()
            raise MemoryError(f"could not reserve {slots} KV slots and {count} pages ({size} bytes)") from exc

    def check(self, needed):
        if self.capacity is not None and needed > len(self.free):
            raise MemoryError(f"KV pool exhausted: need {needed} additional pages, "
                              f"{len(self.free)} free of {self.capacity}. "
                              "Reduce batch/output or lower prefix_hit_rate at startup.")

    def take(self):
        if self.capacity is None:
            return self._alloc()
        self.check(1)
        return self.free.pop()

    def recycle(self, page):
        if self.capacity is None:
            self.vm.free(page)
            self.free_calls += 1
        else:
            self.free.append(page)

    def new(self, position):
        if self.capacity is not None and not self.unbound:
            raise ValueError("max_slots exceeded")
        slot = Slot(self) if self.capacity is None else self.unbound.pop()
        try:
            slot.ensure(position)
            slot.bank = self.vm.tensor(slot.address, self.layout.size)
        except Exception:
            slot.close()
            raise
        self.slots.append(slot)
        return slot

    def stats(self):
        mapped = sum(len(s.pages) for s in self.slots)
        if mapped != sum(self.refs.values()):
            raise RuntimeError("KV physical page reference mismatch")
        held = len(self.refs)+len(self.free)
        if held != self.alloc_calls-self.free_calls:
            raise RuntimeError("KV handle accounting mismatch")
        return dict(pool_pages=self.capacity, free_pages=len(self.free),
                    reserved_bytes=held*self.layout.page,
                    virtual_bytes=(len(self.slots)+len(self.unbound))*self.layout.reservation,
                    alloc_calls=self.alloc_calls, free_calls=self.free_calls,
                    alloc_ms=self.alloc_ms, map_ms=self.map_ms,
                    page_bytes=self.layout.page, physical_pages=len(self.refs),
                    mapped_pages=mapped, aliases=mapped-len(self.refs),
                    physical_bytes=len(self.refs)*self.layout.page,
                    dense_bytes=len(self.slots)*self.layout.size,
                    maps=self.maps, unmaps=self.unmaps, high_water=self.high_water,
                    edge_copy_bytes=self.copies)

    def close(self):
        self.vm.sync()
        for s in self.slots:
            s.close()
        self.slots.clear()
        while self.unbound:
            self.unbound.pop().close()
        while self.free:
            self.vm.free(self.free.pop())
            self.free_calls += 1
        if self.refs:
            raise RuntimeError("orphaned physical KV pages")


class Slot:
    def __init__(self, pool):
        self.pool, self.layout, self.vm = pool, pool.layout, pool.vm
        self.address = self.vm.reserve(self.layout.reservation)
        self.pages = {}
        self.bank = None
        self.limit = 0
        self.protected = 0

    def _address(self, index):
        return self.address + self.layout.page*index

    def _map(self, index, handle=None):
        private = handle is None
        if private:
            handle = self.pool.take()
        try:
            start = perf_counter()
            self.vm.map(self._address(index), self.layout.page, handle)
            self.pool.map_ms += (perf_counter()-start)*1000
        except Exception:
            if private:
                self.pool.recycle(handle)
            raise
        refs = self.pool.refs
        self.pages[index] = handle
        refs[handle] = refs.get(handle, 0)+1
        self.pool.maps += 1
        self.pool.high_water = max(self.pool.high_water, len(refs))

    def _drop(self, index):
        h = self.pages[index]
        self.vm.unmap(self._address(index))
        del self.pages[index]
        self.pool.unmaps += 1
        refs = self.pool.refs
        refs[h] -= 1
        if not refs[h]:
            self.pool.recycle(h)
            del refs[h]

    def ensure(self, end, *, synchronized=False):
        """Cover a contiguous logical span, including speculative lookahead.

        The additional 2048 positions also cover the index kernel's rounded
        scan tiles. No page calls on a hit inside the existing reservation.
        """
        if end < 0 or end > self.layout.capacity:
            raise ValueError("page request exceeds capacity")
        if end <= self.limit:
            return
        target = self.layout.target(end)
        missing = self.layout.regions(target)[0] - self.pages.keys()
        if missing:
            self.pool.check(len(missing))
            if not synchronized:
                self.vm.sync()
            for i in sorted(missing):
                self._map(i)
        self.limit = target

    def demand(self, start, end):
        additional = len(self.layout.regions(self.layout.target(end))[0] - self.pages.keys()) if end > self.limit else 0
        if start < self.protected:
            for i in self.layout.regions(self.protected)[1] - self.layout.regions(start)[1]:
                additional += self.pool.refs[self.pages[i]] > 1
        return additional

    def discard(self):
        """Only after synchronization and invalidation of this slot's snapshot."""
        for i in list(self.pages):
            self._drop(i)
        self.limit = self.protected = 0

    def trim(self, end):
        """Discard a previous request's suffix. The caller has synchronized all ranks."""
        target = self.layout.target(end)
        for i in sorted(self.pages.keys() - self.layout.regions(target)[0]):
            self._drop(i)
        self.limit = min(self.limit, target)
        self.protected = min(self.protected, target)

    def writable(self, start, end, *, synchronized=False):
        """Break sharing before a miss can overwrite any pinned field."""
        if not 0 <= start <= end:
            raise ValueError("invalid KV write range")
        if start < self.protected:
            self.pool.check(self.demand(start, end))
        self.ensure(end, synchronized=synchronized)
        if start >= self.protected:
            return
        protected = self.layout.regions(self.protected)[1]
        keep = self.layout.regions(start)[1]
        p = self.layout.page//2
        for i in sorted(protected-keep):
            if self.pool.refs[self.pages[i]] <= 1:
                continue
            saved = self.bank[i*p:(i+1)*p].clone()
            self.vm.sync()
            self._drop(i)
            self._map(i)
            self.bank[i*p:(i+1)*p].copy_(saved)
        self.protected = start

    def replace(self, end):
        """Reclaim stale or shared pages before a complete snapshot overwrite."""
        if not 0 < end <= self.layout.capacity:
            raise ValueError("invalid replacement length")
        target = self.layout.target(end)
        stale = self.pages.keys() - self.layout.regions(target)[0]
        stale.update(i for i,h in self.pages.items() if self.pool.refs[h] > 1)
        needed = self.layout.regions(target)[0] - (self.pages.keys()-stale)
        self.pool.check(len(needed)-sum(self.pool.refs[self.pages[i]] == 1 for i in stale))
        if stale:
            self.vm.sync()
            for i in sorted(stale):
                self._drop(i)
        self.limit = self.protected = 0
        self.ensure(end)

    def share_from(self, source, pos):
        """Install the prefix by aliasing full pages and copying private edges."""
        if source.pool is not self.pool or source is self or pos > source.limit:
            raise ValueError("invalid source mapping")
        live = self.layout.regions(self.layout.target(pos))[0]
        full, edges = self.layout.prefix(pos, self.pool.share, self.pool.private_keys)
        stale = {i for i,h in self.pages.items() if
                 (h != source.pages[i] if i in full else i not in live or self.pool.refs[h] > 1)}
        needed = live - full - (self.pages.keys()-stale)
        self.pool.check(len(needed)-sum(self.pool.refs[self.pages[i]] == 1 for i in stale))
        self.vm.sync()
        self.limit = 0
        for i in sorted(stale):
            self._drop(i)
        for i in sorted(full-self.pages.keys()):
            self._map(i, source.pages[i])
        self.ensure(pos)
        for a, b in edges:
            self.bank[a//2:b//2].copy_(source.bank[a//2:b//2])
            self.pool.copies += b-a
        if full:
            source.protected = max(source.protected, pos)
            self.protected = pos
        else:
            self.protected = 0

    def close(self):
        if self.address is None:
            return
        self.bank = None
        for index in list(self.pages):
            self._drop(index)
        self.vm.release(self.address)
        self.address = None


def check_page_mib(page_mib):
    if type(page_mib) is not int or page_mib not in (2, 4, 8, 16):
        raise ValueError("page_mib must be 2, 4, 8 or 16")
    return page_mib


def reserve_collective(pool, device, slots, rate):
    """Complete or roll back on every rank before entering graph collectives."""
    import torch
    import torch.distributed as dist
    status = torch.zeros(1, dtype=torch.int32, device=device)
    error = None
    try:
        pool.preallocate(slots, rate, torch.npu.mem_get_info()[0])
    except Exception as exc:
        error = exc
        status.fill_(1)
    dist.all_reduce(status)
    if status.item():
        pool.close()
        raise MemoryError(f"KV startup reservation failed on {int(status.item())} rank(s): "
                          f"{error or 'peer rank allocation failed'}") from error


def attach(engine, *, page_mib=2, capability=None, share=True, max_slots=None,
           prefix_hit_rate=0.95, private_keys=False):
    """Replace the bank once, before capturing any user graphs."""
    from .ds41 import BASE
    from .ds41_slots import _bank_view
    from .ds41_vmm import AscendVMM, probe

    check_page_mib(page_mib)
    cap = capability or probe(engine.device)
    vm = AscendVMM(engine.device, attr=cap["attr"])
    layout = Layout.from_model(engine, page_mib << 20)
    pool = PagePool(layout, vm, share=share and cap["alias"], private_keys=private_keys)
    if max_slots is not None:
        reserve_collective(pool, engine.device, max_slots, prefix_hit_rate)
    old = engine.journal.bank
    engine._restore_base_1024()
    try:
        slot = pool.new(BASE)
        for f in layout.fields:
            a, b = f.start//2, f.end(BASE)//2
            slot.bank[a:b].copy_(old[a:b])
        vm.sync()
        updates = [(l.attn, _bank_view(l.attn.kv, old, slot.bank),
                    _bank_view(l.attn.keys, old, slot.bank)) for l in engine.model.layers
                   if l.attn.produce]
        engine.journal.bank = slot.bank
        engine.journal.paged = slot
        for attn, kv, keys in updates:
            attn.kv, attn.keys = kv, keys
        engine._restore_base_1024()
    except Exception:
        pool.close()
        raise
    return pool
