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

    def test_five_control(self):
        from benchmarks.ds41_four_keys_report import analyze
        f = self.fixture()
        rows = [dict(f[0],profile="five",graphs=1,revision="66e099a4f36d3f59a108edb8943033993e4aaaf0")]
        for r in f[1:]:
            if r["event"] == "request":
                if r["mode"] == "local":
                    rows.append(dict(r,group="audit",mode="five"))
            else:
                rows.append(r)
        report = analyze(rows,Path("."))
        self.assertEqual(report["results"][0]["modes"]["five"]["measured"],4)
        with self.assertRaises(ValueError):
            analyze([dict(rows[0],graphs=2)]+rows[1:],Path("."))

    def test_transition_order_is_separate_from_backend(self):
        from benchmarks.ds41_four_keys_report import probe_order
        n=6144
        rows=[dict(event="loaded",tokens=7)]
        for i,mode in enumerate(("local","rows","l24","shared","local"),1):
            for tag in ("en","zh_after_en","zh_after_zh"):
                tail=119 if tag=="en" else 93
                diff=5 if tag=="zh_after_zh" else None
                rows.append(dict(event="probe_order",tag=tag,rep=i,mode=mode,
                                 length=n,hits=n-128,suffix=tail,prompt=str(tail),ids=tag,
                                 rounds=[[1024+n-128+tail,5,6]],same_rounds=True,
                                 first_difference=None,vs_first=dict(first_difference=diff,same_rounds=True)))
        en, switch, repeat=probe_order(rows)
        self.assertEqual(repeat["differs_from_first"],5)
        self.assertEqual(repeat["output_variants"],1)
        self.assertTrue(switch["local_repeat_ok"])
        for change in ({"ids":"x"},{"hits":0},{"rounds":[]},{"prompt":"y"}):
            with self.assertRaises(ValueError):
                probe_order(rows[:-1]+[dict(rows[-1],**change)])
        with self.assertRaises(ValueError):
            probe_order(rows[:-1])
