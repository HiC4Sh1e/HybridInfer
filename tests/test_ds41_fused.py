import unittest
from types import SimpleNamespace as NS

from hybridinfer.backends.tpot41.ascend950.ds41_fused import NormalBatch


class _Calls:
    def __init__(self):
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return 0


def _lanes(b):
    normal = NS(lib=NS(ag_run_normal_tiles=_Calls()))
    return [NS(normal_attn=normal, device="cpu") for _ in range(b)]


class FusedTest(unittest.TestCase):
    def test_normal_reuses_device_table(self):
        lanes = _lanes(4)
        grouped = NormalBatch(lanes)
        for _ in range(2):
            for j, proxy in enumerate(grouped.proxies):
                row = list(range(31))
                row[26] = None
                self.assertEqual(0, proxy.fn_hc_comm(row, 100+j, 1024, 512, 32, 6, 1, 1e-6,
                                                     1, 1e-6, 1e-6, 20, 9, 0, 123, 200))
        self.assertEqual(len(grouped.tables), 1)
        table, = grouped.tables.values()
        self.assertEqual(table[:, 31].tolist(), list(range(100, 104)))
        self.assertEqual([c[0] for c in grouped.fn.calls], [table.data_ptr()]*2)
        self.assertFalse(hasattr(lanes[0].normal_attn, "fn_hc_comm"))


    def test_overlap_rejects_shared_writes(self):
        lanes = _lanes(2)
        lanes[0].normal_attn.lib.ag_run_normal_overlap = _Calls()
        args = (1024, 512, 32, 6, 1, 1e-6, 1, 1e-6, 1e-6, 20, 9, 0, 123, 200)
        for alias in (10, 14, 15, 25, 27, 28, 29, 30, None):
            op = NormalBatch(lanes, overlap=True)
            a = list(range(31))
            b = list(range(100,131))
            b[:10] = a[:10]
            a[26] = b[26] = None
            op.bind(a, 500, *args)
            if alias:
                b[alias] = a[alias]
                with self.assertRaisesRegex(ValueError, "private attention"):
                    op.bind(b, 501, *args)
            else:
                self.assertEqual(op.bind(b, 501, *args), 0)
                self.assertEqual(len(op.fn.calls), 1)
        self.assertFalse(lanes[0].normal_attn.lib.ag_run_normal_tiles.calls)

    def test_rejects_aliasing_and_bad_layout(self):
        grouped = NormalBatch(_lanes(2))
        row = list(range(31))
        args = (100, 1024, 512, 32, 6, 1, 1e-6, 1, 1e-6, 1e-6, 20, 9, 0, 123, 200)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            grouped.bind(row, *args)
        row[26] = None
        grouped.bind(row, *args)
        with self.assertRaisesRegex(ValueError, "shared cursor"):
            grouped.bind(row, *args)
        self.assertFalse(grouped.fn.calls)
