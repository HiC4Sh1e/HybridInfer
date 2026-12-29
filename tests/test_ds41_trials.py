"""Offline matrix coverage and evidence checks. No target hardware required."""
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch


class TrialOptionsTests(unittest.TestCase):
    def test_disabled_prefill_options_fail_before_worker_launch(self):
        from hybridinfer.experiments.ds41_bench import launch
        from hybridinfer.experiments.ds41_trials import trial_options
        for name in ("prefill", "strict", "paired", "grouped"):
            with patch.dict(os.environ, DS41_STAGE="trial", DS41_OPTIONS="smoke," + name):
                with self.assertRaisesRegex(ValueError, "B=1"):
                    launch()
        with patch.dict(os.environ, DS41_OPTIONS="both_v11,smoke"):
            self.assertEqual(trial_options(), {"both_v11", "smoke"})


@unittest.skipUnless(find_spec("hybridrsi"), "requires HybridRSI offline analysis")
class TrialTests(unittest.TestCase):
    def setUp(self):
        from hybridinfer.experiments.ds41_trial_report import LENGTHS, matrix
        self.select = matrix
        self.rows = []
        self.prefill = []
        for n in LENGTHS:
            for b in (1, 2, 4, 8):
                name = ("v14" if b == 1 else "v13") if n < 65536 else "v11"
                self.rows.append(dict(length=n, batch=b, plan=name if b == 1 else f"both_{name}",
                                      reps=6, steps=40, mismatches=0, screen=False))
                if b != 1:
                    self.prefill.append(dict(length=n, batch=b, plan="paired", passed=True))

    def test_fixed_selection_keeps_negative_results(self):
        alternative = dict(self.rows[0], plan="v15", screen=True)
        self.assertEqual(self.select([alternative, *reversed(self.rows)]), self.rows)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.select([alternative, *self.rows[1:]])

    def test_incomplete_or_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.select([*self.rows, self.rows[0]])
        for change in (dict(reps=5), dict(steps=39), dict(mismatches=1)):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.select([*self.rows[:-1], dict(self.rows[-1], **change)])

    def test_mismatched_prefill(self):
        self.assertEqual(self.select(self.prefill, prefill=True), self.prefill)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.select(self.prefill[1:], prefill=True)
        self.prefill[-1]["passed"] = False
        with self.assertRaisesRegex(ValueError, "prefill mismatch"):
            self.select(self.prefill, prefill=True)
