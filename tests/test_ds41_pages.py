"""Page ownership and offsets without requiring an Ascend runtime."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

from hybridinfer.backends.tpot41.ascend950.ds41_pages import Field, Layout, PagePool, attach
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create


class Memory:
    """Record the VA-to-handle map. CPU tensors model private edge writes only."""
    granularity = 8

    def __init__(self):
        self.address = self.handle = self.syncs = 0
        self.mapped, self.reservations, self.live = {}, {}, set()

    def reserve(self, size):
        self.address += size
        self.reservations[self.address] = size
        return self.address

    def release(self, address):
        size = self.reservations.pop(address)
        assert not any(address <= a < address+size for a in self.mapped)

    def alloc(self, size):
        self.handle += 1
        self.live.add(self.handle)
        return self.handle

    def free(self, handle):
        assert handle not in self.mapped.values()
        self.live.remove(handle)

    def map(self, address, size, handle):
        assert address not in self.mapped and handle in self.live
        self.mapped[address] = handle

    def unmap(self, address):
        self.mapped.pop(address)

    def tensor(self, address, size):
        return torch.zeros(size//2, dtype=torch.bfloat16)

    def sync(self):
        self.syncs += 1


class Pages(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(32768, 98304, 2048, (Field(0,2,2), Field(32768,2,1)))
        self.vm = Memory()
        self.pool = PagePool(self.layout, self.vm)

    def tearDown(self):
        self.pool.close()
        self.assertFalse(self.vm.live or self.vm.mapped or self.vm.reservations)

    def test_service_budget_counts_complete_pages_only(self):
        cap, page = 1 << 20, 16 << 20
        fields = []
        offset = 0
        for r in (2,2,2,1):
            for width in (1024,256):
                fields.append(Field(offset,width,r))
                offset = fields[-1].end(cap)
        layout = Layout(cap,offset,page,tuple(fields))
        self.assertEqual(layout.reservation, 200*page)
        self.assertEqual(layout.budget(8,0.95), 298)
        self.assertEqual(layout.budget(8,0.95,private_keys=True), 550)
        self.assertEqual(layout.budget(8,0.95,share=False), 1600)
        self.assertEqual(layout.budget(8,0), 1600)
        self.assertEqual(layout.budget(1,0.95), 200)
        self.assertEqual(layout.budget(8,1), 256)
        self.assertEqual(layout.target(cap-8), cap)

    def test_fixed_slots_recycle_without_physical_calls(self):
        self.pool.preallocate(2, .9)
        total = self.pool.capacity
        self.assertEqual(len(self.vm.reservations), 2)
        self.assertEqual(len(self.vm.live), total)
        self.assertFalse(self.vm.mapped)
        a,b = [self.pool.new(1024) for _ in range(2)]
        with self.assertRaisesRegex(ValueError,"max_slots"):
            self.pool.new(1024)
        with patch.object(self.vm,"alloc",side_effect=AssertionError), patch.object(
                self.vm,"free",side_effect=AssertionError):
            a.ensure(32768)
            initial = self.pool.stats()
            with self.assertRaisesRegex(MemoryError,"exhausted"):
                b.ensure(32768)
            self.assertEqual(initial, self.pool.stats())
            b.share_from(a, 31300)
            b.ensure(32768)
            self.assertGreater(self.pool.stats()["aliases"],0)
            before = self.pool.stats()
            with self.assertRaisesRegex(MemoryError,"exhausted"):
                b.writable(0,32768)
            self.assertEqual(before,self.pool.stats())
            b.discard()
            a.trim(1024)
            b.ensure(32768)
        after = self.pool.stats()
        self.assertEqual(after["alloc_calls"],total)
        self.assertEqual(after["reserved_bytes"],total*self.layout.page)
        self.assertEqual(after["physical_pages"]+after["free_pages"],total)

    def test_nested_snapshots_validate_tokens_and_keep_the_short_ring(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, PrefixKV
        from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch

        self.pool.preallocate(2, .95)
        def lane():
            slot = self.pool.new(BASE)
            attn = NS(layer=2,r=1,produce=True,kv=slot.bank[:16384].view(1,-1,1),
                      keys=slot.bank[16384:].view(1,-1,1),tail=None)
            journal = NS(paged=slot,bank=slot.bank,cap=32768,rings=torch.zeros(2))
            return NS(journal=journal,rank=0,device="cpu",stop_pos=32760,cfg=NS(vocab_size=42),
                      model=NS(layers=[NS(attn=attn)],shared={},hash=NS(history=torch.zeros(3))),
                      draft=NS(stages=[]))
        w = DeepSeekBatch.__new__(DeepSeekBatch)
        w._check = lambda: None
        w.lanes = [lane(),lane()]
        w.engine = e = w.lanes[0]
        w.cache = PrefixKV(e,"model")
        entries = []
        with TemporaryDirectory() as tmp, patch("hybridinfer.backends.tpot41.ascend950.ds41.sync"):
            for n in (8000,16000):
                e.model.position = BASE+n
                e.journal.rings.fill_(n)
                ids = [4]*n
                w.cache.pin(ids,torch.tensor([[1]]))
                path = Path(tmp)/str(n)
                w.cache.store(path)
                entries.append((path,ids))
            ids = w.load_prefixes(entries)
            self.assertEqual([len(b.tokens) for b in w.resident],[8000,16000])
            self.assertEqual([b.engine.journal.rings[0] for b in w.resident],[8000,16000])
            self.assertGreater(w.kv_stats()["aliases"],0)
            before = w.kv_stats()
            with self.assertRaisesRegex(MemoryError,"snapshots"):
                w.load_prefixes([(None,[4]*30000),(None,[5]*30000)])
            self.assertEqual(tuple(ids),w._prefix_ids)
            self.assertEqual(w.kv_stats(),before)
            with self.assertRaisesRegex(ValueError,"identical leading tokens"):
                w.resident[1].load(*entries[1],source=w.resident[0])

    def test_partial_oom_and_map_failure_return_handles(self):
        with self.assertRaisesRegex(MemoryError,"only 1 available"):
            self.pool.preallocate(2,.95,available=1)
        self.assertFalse(self.vm.live or self.vm.reservations)
        alloc = self.vm.alloc
        def fail(size):
            if len(self.vm.live) == 3:
                raise RuntimeError("driver OOM")
            return alloc(size)
        with patch.object(self.vm,"alloc",side_effect=fail), self.assertRaises(MemoryError):
            self.pool.preallocate(2,.95)
        self.assertFalse(self.vm.live or self.vm.reservations)
        self.pool = PagePool(self.layout,self.vm)
        self.pool.preallocate(2,.95)
        with patch.object(self.vm,"map",side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.pool.new(1024)
        self.assertEqual(len(self.pool.free),self.pool.capacity)

    def test_peer_oom_rolls_back_local_success(self):
        from hybridinfer.backends.tpot41.ascend950.ds41_pages import reserve_collective
        with patch.object(torch,"npu",NS(mem_get_info=lambda: (1<<30,1<<30)),create=True), patch(
                "torch.distributed.all_reduce",side_effect=lambda t: t.fill_(1)):
            with self.assertRaisesRegex(MemoryError,"peer rank"):
                reserve_collective(self.pool,"cpu",2,.95)
        self.assertFalse(self.vm.live or self.vm.reservations)

    def test_nested_prefix_and_private_index_pages(self):
        self.pool.private_keys = True
        self.pool.preallocate(2,.95)
        a,b = self.pool.new(32768),self.pool.new(1024)
        a.bank.fill_(3)
        b.share_from(a,16384)
        self.assertEqual(self.pool.stats()["aliases"],8)
        self.assertEqual(b.bank[16384:32768].float().sum(),3*16384)
        self.assertEqual(self.pool.stats()["edge_copy_bytes"],32768)
        b.writable(16384,20000)
        self.assertEqual(self.pool.stats()["aliases"],8)
        previous = self.pool.stats()
        b.share_from(a,16384)
        self.assertEqual(previous["maps"],self.pool.maps)
        self.assertEqual(previous["aliases"],self.pool.stats()["aliases"])

    def test_no_page_activity_on_reserved_decode(self):
        s = self.pool.new(1024)
        s.writable(1024, 16384)
        initial = self.pool.stats(), self.vm.syncs
        s.writable(16384, 16384+378)
        self.assertEqual(initial, (self.pool.stats(), self.vm.syncs))
        self.assertLess(initial[0]["physical_bytes"], self.layout.size)
        s.ensure(self.layout.capacity)
        self.assertEqual(self.pool.stats()["physical_bytes"], self.layout.size)
        with self.assertRaisesRegex(ValueError, "capacity"):
            s.ensure(self.layout.capacity+1)

    def test_share_edges_write_and_shrink(self):
        a, b = self.pool.new(16386), self.pool.new(1024)
        a.bank.fill_(9)
        b.share_from(a, 16386)
        _, full, edges = self.layout.regions(16386)
        for i in full:
            self.assertEqual(a.pages[i], b.pages[i])
        for start, end in edges:
            self.assertTrue((b.bank[start//2:end//2] == 9).all())
        self.assertEqual(self.pool.stats()["aliases"], len(full))
        self.assertEqual(self.pool.copies, 6)
        b.writable(16386, 16600)
        self.assertEqual(self.pool.stats()["aliases"], len(full))
        b.writable(1024, 2048)
        self.assertEqual(self.pool.stats()["aliases"], 1)
        a.writable(0, 1234)
        self.assertEqual(self.pool.stats()["aliases"], 0)
        b.share_from(a, 16386)
        before = self.pool.stats()["mapped_pages"]
        a.replace(4096)
        self.assertEqual(self.pool.stats()["aliases"], 0)
        self.assertLess(self.pool.stats()["mapped_pages"], before)
        self.assertEqual(len(self.vm.live), self.pool.stats()["physical_pages"])
        with self.assertRaisesRegex(ValueError, "source"):
            b.share_from(a, 16386)

    def test_alias_unavailable(self):
        self.pool.share = False
        a, b = self.pool.new(16384), self.pool.new(1024)
        a.bank.fill_(10)
        b.share_from(a, 16384)
        self.assertEqual(self.pool.copies, 49152)
        self.assertEqual(self.pool.stats()["aliases"], 0)
        self.assertEqual(b.bank[16384:24576].sum(dtype=torch.float32), 81920)

    def test_unaligned_fields_and_odd_tail(self):
        layout = Layout(18, 54, 8, (Field(0,2,2), Field(18,2,1)))
        for n in range(19):
            live, full, edges = layout.regions(n)
            actual = [b for i in full for b in range(i*8, i*8+8)]
            actual += [v for a,b in edges for v in range(a,b)]
            self.assertEqual(sorted(actual), list(range(n//2*2))+list(range(18,18+n*2)))
            self.assertEqual(live, set(i//8 for i in actual))
        with self.assertRaises(ValueError):
            Layout(18,54,8,(Field(0,2,2),Field(20,2,1)))

    def test_partial_failure_releases_physical_page(self):
        with patch.object(self.vm, "map", side_effect=RuntimeError("map failed")):
            with self.assertRaisesRegex(RuntimeError, "map failed"):
                self.pool.new(1024)
        self.assertFalse(self.vm.live)

    def test_attach_rebinds_all_fields_and_preserves_system_prefix(self):
        bank = torch.arange(6144, dtype=torch.bfloat16)
        a = NS(kv=bank[:2048].view(1,1024,2), keys=bank[2048:].view(1,1024,4),
               r=2, produce=True)
        j = NS(bank=bank, cap=2048)
        engine = NS(model=NS(layers=[NS(attn=a)]), journal=j, device="cpu",
                    _restore_base_1024=lambda: None)
        with patch("hybridinfer.backends.tpot41.ascend950.ds41_vmm.AscendVMM", return_value=self.vm):
            pool = attach(engine, capability=dict(attr=4,alias=True))
        try:
            self.assertIs(j.bank, j.paged.bank)
            self.assertNotEqual(j.bank.data_ptr(), bank.data_ptr())
            self.assertEqual(a.keys.data_ptr()-j.bank.data_ptr(), 4096)
            self.assertTrue(torch.equal(a.kv[0,:512].flatten(), bank[:1024]))
            self.assertTrue(torch.equal(a.keys[0,:512].flatten(), bank[2048:4096]))
        finally:
            pool.close()

    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.open_engine")
    def test_invalid_choices_fail_before_weight_load(self, load):
        for config in [dict(kv_mode="unknown"), dict(prefix_hit_rate=float("nan")),
                       dict(prefix_hit_rate=-.01),dict(prefix_hit_rate=95),dict(prefix_hit_rate=True),
                       dict(max_slots=0),dict(max_slots=16),dict(max_slots=True),dict(private_keys=1),
                       dict(max_slots=2,batch_sizes=[1,2,4]),dict(mixed_profiles=[[2,4,8]]), dict(kv_mode="paged", page_mib=3),
                       dict(kv_mode="paged", share_pages="no"),
                       dict(kv_mode="paged", page_mib=True)]:
            with self.assertRaises(ValueError):
                create(dict(config, model_dir="fake"))
        load.assert_not_called()
