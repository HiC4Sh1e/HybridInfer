"""Run on CPU with TRITON_INTERPRET=1 when the local Triton supports it."""
import importlib.util
import os
import unittest

import torch

from hybridinfer.backends.vllm_ascend.ascend950.heads import winners
from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages


@unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1" and importlib.util.find_spec("triton"),
                     "optional Triton CPU interpreter")
class RoundIO(unittest.TestCase):
    def test_rank_tile_tie(self):
        from hybridinfer.backends.vllm_ascend.ascend950.triton_round import select
        rng = torch.Generator().manual_seed(42)
        pairs = torch.randn(8, 6, 8, 2, generator=rng)
        pairs[..., 1] = torch.randint(16160, (8, 6, 8), generator=rng)
        pairs[0, 1, 6, 0] = pairs[6, 1, 2, 0] = 30.
        pairs[3, 4, 0, 0] = pairs[3, 4, 1, 0] = 40.
        self.assertEqual(select(pairs).tolist(), winners(pairs).tolist())

    def test_triton_slot_rows_cross_page_and_ring(self):
        from hybridinfer.backends.vllm_ascend.ascend950.triton_round import prepare
        pages = Pages([Group(128, 64), Group(64, 128, reach=512), Group(1,1,True)], 300, 8192, "cpu",
                      lambda ids: None, max_step=1024)
        with pages.reserve(7342):
            for start in (512, 1023, 6398, 6913, 7336):
                packed = torch.tensor([start, 1234, 4, 3, 2, -1, -1, -1, -1, -1], dtype=torch.int32)
                ps, sl, x, h = prepare(packed, pages, 42)
                self.assertEqual(ps.tolist(), list(range(start,start+6)))
                self.assertTrue(torch.equal(sl, pages.indexed_slots(ps)))
                self.assertEqual(sl.stride(), (16,1))
                self.assertEqual(x.tolist(), [1234, 42, 42, 42, 42])
                self.assertEqual(h.tolist(), [[4,3,2]])


if __name__ == "__main__":
    unittest.main()
