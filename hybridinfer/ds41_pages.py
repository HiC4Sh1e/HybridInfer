"""Page-backed TP8 compressed KV. No block translation in the decode loop.

The growing C2/C1 banks and their index keys are split into hardware pages.
Journal undo slots and attention use the same *virtual* offsets as TPOT41.
Only immutable complete pages of an explicitly pinned prefix can have aliases.
"""
from dataclasses import dataclass
from functools import lru_cache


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


class PagePool:
    def __init__(self, layout, vm, *, share=True):
        if layout.page % vm.granularity:
            raise ValueError("KV page not aligned to device granularity")
        self.layout, self.vm, self.share = layout, vm, share
        self.refs = {}
        self.slots = []
        self.maps = self.unmaps = self.copies = self.high_water = 0

    def new(self, position):
        slot = Slot(self)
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
        return dict(page_bytes=self.layout.page, physical_pages=len(self.refs),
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
            handle = self.vm.alloc(self.layout.page)
        try:
            self.vm.map(self._address(index), self.layout.page, handle)
        except Exception:
            if private:
                self.vm.free(handle)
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
            self.vm.free(h)
            del refs[h]

    def ensure(self, end):
        """Cover a contiguous logical span, including speculative lookahead.

        The additional 2048 positions also cover the index kernel's rounded
        scan tiles. No page calls on a hit inside the existing reservation.
        """
        if end < 0 or end > self.layout.capacity:
            raise ValueError("page request exceeds capacity")
        if end <= self.limit:
            return
        target = min(self.layout.capacity, ((end+2047)//2048 + 1)*2048)
        missing = self.layout.regions(target)[0] - self.pages.keys()
        if missing:
            self.vm.sync()
            for i in sorted(missing):
                self._map(i)
        self.limit = target

    def writable(self, start, end):
        """Break sharing before a miss can overwrite any pinned field."""
        if not 0 <= start <= end:
            raise ValueError("invalid KV write range")
        self.ensure(end)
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
        target = min(self.layout.capacity, ((end+2047)//2048 + 1)*2048)
        stale = self.pages.keys() - self.layout.regions(target)[0]
        stale.update(i for i,h in self.pages.items() if self.pool.refs[h] > 1)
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
        live, full, edges = self.layout.regions(pos)
        if not self.pool.share:
            full = frozenset()
            edges = [(f.start, f.end(pos)) for f in self.layout.fields]
        self.vm.sync()
        self.limit = 0
        for i in list(self.pages):
            if (i not in live or i in full or self.pool.refs[self.pages[i]] > 1):
                self._drop(i)
        for i in sorted(full):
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


def attach(engine, *, page_mib=2, capability=None, share=True):
    """Replace the bank once, before capturing any user graphs."""
    from .ds41 import BASE
    from .ds41_slots import _bank_view
    from .ds41_vmm import AscendVMM, probe

    check_page_mib(page_mib)
    cap = capability or probe(engine.device)
    vm = AscendVMM(engine.device, attr=cap["attr"])
    layout = Layout.from_model(engine, page_mib << 20)
    pool = PagePool(layout, vm, share=share and cap["alias"])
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
