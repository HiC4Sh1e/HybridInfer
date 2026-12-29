import unittest
import numpy as np

from hybridinfer.experiments.ds41_analyze_profile import INDEXED, phases, regions


class ProfileTest(unittest.TestCase):
    def test_mixed_paths(self):
        times = np.zeros((16, 8, 64, 16), dtype=np.int64)
        base = 1000000 + np.arange(16)[:, None, None] * 4000000
        for i, mark in enumerate((0, 1, 3, 4, 6, 7, 9)):
            times[..., mark] = base + i * 1500
        times[:, :4, :, 6] = 0
        result = phases(dict(ticks=times, layers=INDEXED, elapsed_us=64000))
        np.testing.assert_array_equal(result["exchange"], [0]*4 + [1.5]*4)
        np.testing.assert_array_equal(result["gather_mix"], [3]*4 + [1.5]*4)
        np.testing.assert_array_equal(result["total"], [9]*8)

    def test_marker_cost(self):
        step = np.cumsum([0, 1000, 1000] + [11000]*82)
        times = np.arange(16)[:, None]*1000000 + step
        data = dict(ticks=times, bad=0, us=16000, reference_ms=13.12)
        row = regions(data)
        self.assertEqual((row["normal"], row["indexed"], row["moe"]), (320, 80, 400))
        self.assertEqual(row["total"], 820)
        with self.assertRaises(ValueError):
            regions(dict(data, bad=1))
        with self.assertRaises(ValueError):
            regions(dict(data, us=32000))
