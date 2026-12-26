"""CPU regressions using only archived 241bc55 delivery logs."""
import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec("hybridrsi"), "HybridRSI is required for replay statistics")
class FourKeysReportTest(unittest.TestCase):
    def fixture(self):
        from benchmarks.ds41_four_keys_report import read, ROOT
        records=read(ROOT/"ds41-stock-1k-four.jsonl.gz")
        rows=[dict(records[0],tokens=1024,repeats=4)]
        for x in records:
            if x.get("length")!=6144:
                continue
            if x["event"]=="prefix":
                rows.append(dict(x,reference=x["expected"]))
            if x["event"]=="request" and x["rep"]<=4:
                order=["local","l24"]
                if x["rep"] in (2,4):
                    order.reverse()
                rows.extend(dict(x,mode=k,group="pilot") for k in order)
        return rows+[dict(event="completed")]

    def test_identical_replays(self):
        from benchmarks.ds41_four_keys_report import analyze
        data=analyze(self.fixture(),Path("."))
        case,=data["results"]
        test,=case["tests"]
        self.assertFalse(data["six_lengths"])
        self.assertFalse(data["stable_shadows"])
        self.assertTrue(test["alternating"])
        self.assertEqual(test["same_round_count"],4)
        self.assertEqual(test["gain"],0)
        self.assertFalse(test["passed"])

    def test_wrong_output_and_timing(self):
        from benchmarks.ds41_four_keys_report import analyze
        for field,bad in (("output_digest","wrong"),("tokens",64),("itl_ms",0.1)):
            rows=self.fixture()
            rows[4][field]=bad
            with self.assertRaises((ValueError,AssertionError)):
                analyze(rows,Path("."))

    def test_missing_arm_and_reordered_pairs(self):
        from benchmarks.ds41_four_keys_report import analyze
        rows=self.fixture()
        with self.assertRaises(ValueError):
            analyze([r for r in rows if r.get("mode")!="l24"],Path("."))
        rows[6],rows[7]=rows[7],rows[6]
        with self.assertRaises(ValueError):
            analyze(rows,Path("."))
