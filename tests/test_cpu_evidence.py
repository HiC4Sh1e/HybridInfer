"""Reproduce the offline fit and guard the boundary between training and validation."""

import json
import unittest

from benchmarks.cpu_calibrate import DATA, SIZES, build, replay_pair, records
from benchmarks.cpu_validate import report
from hybridinfer.backends.cpu.cost import calibration


class CalibrationEvidence(unittest.TestCase):
    def test_pinned_measurements(self):
        fitted = build()
        self.assertEqual(fitted, calibration())
        for name in ("four", "five"):
            self.assertEqual(set(fitted[name]["points"]), {"6144", "262144"})
        for key, values in fitted["batch"]["points"].items():
            self.assertEqual(set(values), {"6144", "524288", "mixed"})
            self.assertEqual(values.keys(), fitted["batch"]["tuned_ratios"][key].keys())
        data = records(DATA, "ds41-scale")
        for row in data:
            if row["event"] == "scale_replay" and row["case"] == "6144" and row["batch"] == 2:
                row["digest"] = "mismatch"
                break
        with self.assertRaises(ValueError):
            replay_pair(data, "6144", 2)

    def test_held_out_data(self):
        checked = report()
        cases = checked["cases"]
        self.assertEqual([r["case"] for r in cases["kernels"]], list(SIZES[1:4]) * 2)
        self.assertEqual(sum(r["tpot_ms"]["observed"]["n"] for r in cases["single"]), 60)
        for arm in ("", "_tuned"):
            replays = cases["replay" + arm]
            self.assertEqual(len(replays), 12)
            self.assertEqual({r["case"] for r in replays}, set(SIZES[1:-1]))
            self.assertTrue(all(r["round_ms"]["observed"]["n"] == 7 for r in replays))
        for arm in ("long_batch", "long_tuned"):
            self.assertEqual(sum(r["batch"] for r in cases[arm]), 22)
            self.assertTrue(all(r["output_tokens"] == 32768 for r in cases[arm]))
        published = json.loads((DATA / "cpu-simulation.json").read_text(encoding="utf8"))
        for key, metrics in checked["summary"].items():
            for metric, values in metrics.items():
                for name, v in values.items():
                    self.assertAlmostEqual(v, published["summary"][key][metric][name], places=7)
        for key in ("gather", "batch_gain", "replay_gain"):
            for row in checked[key]:
                self.assertAlmostEqual(row["predicted_gain_pct"] - row["observed_gain_pct"], row["error_pp"])
