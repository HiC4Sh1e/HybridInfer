from unittest import TestCase

import numpy as np

from benchmarks.ds41_tpot41_order import CHECKS, ORDER, difference


def trial():
    return dict(before=[66560, 66566, 66572], kept=[6, 6, 3], output="same",
                draft=np.zeros((3, 6), dtype=np.int64), target=np.zeros((3, 6), dtype=np.int64),
                picks=np.zeros((3, 8, 6, 512), dtype=np.int32))


class SameOrder(TestCase):
    def test_compare_only_same_inputs(self):
        a, b = trial(), trial()
        b["draft"][1, 5] = 1
        b["kept"][1] = 5
        b["before"][2] -= 1
        b["target"][1:] = 1
        b["picks"][1:] = 1
        self.assertEqual(difference(a, b), [-1, 0, 1, 1, 0]+[0]*8)
        b["picks"][0, 3, 1, 42] = 2
        self.assertEqual(difference(a, b)[5:], [0, 0, 0, 1, 0, 0, 0, 0])

    def test_same_input_error_visible(self):
        a, b = trial(), trial()
        b["output"] = "changed"
        b["target"][2, 0] = 1
        self.assertEqual(difference(a, b), [-3, 1, 0, 0, 1]+[0]*8)

    def test_own_arm_and_reverse_controls(self):
        for name, i, j in CHECKS:
            if name == "adjacent":
                self.assertNotEqual(ORDER[i], ORDER[j])
            elif name.endswith("_self"):
                self.assertEqual(ORDER[i], ORDER[j])
                self.assertNotEqual(i % 2, j % 2)
            else:
                self.assertEqual(i % 2, j % 2)
                self.assertEqual(ORDER[i] == ORDER[j], name.endswith("_repeat"))
