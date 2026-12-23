"""Page ownership and offsets without requiring an Ascend runtime."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

from hybridinfer.ds41_pages import Field, Layout, PagePool, attach
from hybridinfer.ds41_runtime import create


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
        with patch("hybridinfer.ds41_vmm.AscendVMM", return_value=self.vm):
            pool = attach(engine, capability=dict(attr=4,alias=True))
        try:
            self.assertIs(j.bank, j.paged.bank)
            self.assertNotEqual(j.bank.data_ptr(), bank.data_ptr())
            self.assertEqual(a.keys.data_ptr()-j.bank.data_ptr(), 4096)
            self.assertTrue(torch.equal(a.kv[0,:512].flatten(), bank[:1024]))
            self.assertTrue(torch.equal(a.keys[0,:512].flatten(), bank[2048:4096]))
        finally:
            pool.close()

    @patch("hybridinfer.ds41_runtime.open_engine")
    def test_invalid_choices_fail_before_weight_load(self, load):
        for config in [dict(kv_mode="unknown"), dict(kv_mode="paged", page_mib=3),
                       dict(kv_mode="paged", share_pages="no"),
                       dict(kv_mode="paged", page_mib=True)]:
            with self.assertRaises(ValueError):
                create(dict(config, model_dir="fake"))
        load.assert_not_called()
