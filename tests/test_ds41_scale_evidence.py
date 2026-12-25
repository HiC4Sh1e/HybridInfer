"""Exercise archived device measurements on CPU without importing a model."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

BENCH = Path(__file__).resolve().parents[1]/"benchmarks"


@unittest.skipUnless(find_spec("hybridrsi"), "needs the sibling HybridRSI checkout")
class ScaleEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(BENCH), *sys.path]):
            import check_scale
            cls.audit = check_scale
        cls.ref, cls.previous = cls.audit.references()

    def test_completed_clock_and_negative_control(self):
        m = self.audit
        self.assertEqual(len(m.audit_profile(m.events("scale-profile"), self.ref)), 9)
        rows = m.audit_screen(m.events("scale-screen"), self.ref)
        for name in ("dual", "flow_dual"):
            bad = [r for r in rows if r["kernel"]==name and not r["packets_match"]]
            self.assertTrue(bad)
            self.assertTrue(all(r["output_b8"] for r in bad))
        for name in ("scale-select","scale-rows"):
            self.assertEqual(len(m.audit_probe(m.events(name))), 120)

    def test_packet_counts_match_all_four_milestones(self):
        record = dict(batch=1,limit=8,first=[1],end=18,stamps=[2,6,15],kept=[[3,2,2]],
                      quartiles=[[2,2,6,15]],tpot=[2])
        self.audit.check_request(record)
        for change in (dict(stamps=[2,1,15]),dict(kept=[[2,3,2]]),dict(kept=[[3,2,1]]),
                       dict(tpot=[1.9]),dict(kept=[[3,2,0]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.audit.check_request(dict(record,**change))

    def test_matrix_and_plan_integrity(self):
        m = self.audit
        records = m.events("scale")
        summary, real, timeline = m.audit_scale(records, self.ref, self.previous)
        self.assertEqual(len(summary),27)
        self.assertEqual(len(real),64)
        self.assertEqual(len([r for r in timeline if r["phase"]=="warmup"]),144)
        self.assertEqual(len(m.audit_single(m.events("scale-reference"),records,self.ref)),6)
        self.assertEqual(len(m.audit_probe(records)),120)
        i = next(i for i,r in enumerate(records) if r["event"]=="scale_request" and r["plan"]!="auto")
        with self.assertRaisesRegex(ValueError,"wrong replay plan"):
            m.audit_scale(records[:i]+[dict(records[i],plan="auto")]+records[i+1:],self.ref,self.previous)

    def test_independent_factory_run(self):
        m = self.audit
        short = m.events("scale-check")
        with self.assertRaisesRegex(ValueError,"unexpected scale configuration"):
            m.audit_scale(short,self.ref,self.previous)
        checked = m.audit_compatibility(m.events("scale"),short,self.ref,self.previous)
        self.assertEqual(len(checked),27)

    def test_single_variant_on_long_contexts(self):
        m = self.audit
        data = m.events("scale-b1")
        rows = m.audit_candidate_single(data,m.events("scale-reference"),self.ref)
        self.assertEqual([r["plan"] for r in rows],["v14","v14"]+["v19"]*4)
        self.assertEqual([r["length"] for r in rows if r["tuned_32768_tpot_ms"]],[262144,524288])
        self.assertEqual(len(m.audit_probe(data)),120)

    def test_arrivals_and_clipped_drafts(self):
        m = self.audit
        t = dict(first=[1.],stamps=[3.,5.,7.],kept=[[6,3,2]],limit=8,quartiles=[[3.,3.,3.,5.]])
        metrics = m.delivery_metrics([m.delivery(t,0)])
        self.assertEqual(metrics["itl_samples"],7)
        self.assertAlmostEqual(metrics["acceptance"],.6)
        self.assertAlmostEqual(metrics["raw_acceptance"],.7)
        self.assertAlmostEqual(metrics["itl_mean_ms"],4/7)
        self.assertAlmostEqual(metrics["itl_ms"],2.)
        self.assertEqual(metrics["decode_rounds"],2)
        self.assertAlmostEqual(metrics["tokens_per_round"],3.5)
        self.assertEqual(metrics["itl_p50_ms"],0)
        self.assertEqual(metrics["itl_p95_ms"],2)
        rows = m.compare_delivery(m.events("scale-check"),"check")
        self.assertEqual(sum(r["same_schedule"] for r in rows),81)
        self.assertTrue(all(r["output_ratio"]==1 for r in rows))

    def test_finish_spread_is_not_the_sum_of_idle_slot_rounds(self):
        m = self.audit
        data = m.events("scale")
        rows = m.compare_delivery(data,"scale")
        b8 = {r["case"]:r for r in rows if r["batch"]==8 and r["limit"]==32768}
        for arm in ("stock","tuned"):
            self.assertEqual(b8["524288"][arm+"_drained_slot_rounds"],118)
            self.assertEqual(b8["524288"][arm+"_mean_finish_spread_rounds"],18)
            self.assertEqual(b8["mixed"][arm+"_mean_finish_spread_ms"],0)
        self.assertAlmostEqual(b8["524288"]["stock_mean_finish_spread_ms"],830.4696,places=4)
        self.assertAlmostEqual(b8["524288"]["tuned_mean_finish_spread_ms"],724.3516,places=4)
        requests = [x for x in data if x["event"]=="scale_request" and x["case"]=="524288"
                    and x["limit"]==32768]
        with self.assertRaisesRegex(ValueError,"invalid final round"):
            m.compare_delivery([dict(requests[0],rounds=1),requests[1]],"invalid")
