"""Replay every packet from the release comparison without an accelerator."""
import gzip
from importlib.util import find_spec
import json
from pathlib import Path
from unittest import TestCase, skipUnless


DATA = Path(__file__).resolve().parents[1] / "benchmarks/data/main29"


@skipUnless(find_spec("hybridrsi"), "HybridRSI required for paired screening")
class TestRelease(TestCase):
    def test_packet_integrity_and_default_policy(self):
        from benchmarks.ds41_main29_report import report
        result = report([DATA/(k+".jsonl.gz") for k in ("capacity", "stock", "optimized", "screen")])
        for pair in result["comparisons"].values():
            self.assertTrue(all(r["same_rounds"] for r in pair["cases"].values()))
        for mode in ("stock", "optimized"):
            probes = result["comparisons"][mode+".jsonl.gz"]["probes"]
            self.assertEqual(set(probes), {93,119})
            self.assertTrue(all(p["first_difference"] is None for p in probes.values()))
        measured = result["runs"]["screen.jsonl.gz"]["cases"]
        self.assertEqual({k//1024 for k in measured}, {6,16,64,128,256,512})
        for size, values in measured.items():
            self.assertEqual(values["local_shared"]["passed"], size >= 131072)
            self.assertFalse(values["shared_group"]["passed"])
        default = result["runs"]["optimized.jsonl.gz"]
        self.assertIn("position=132096",default["options"])
        self.assertIn("history='off'",default["options"])
        self.assertEqual(set(default["cases"]),set(measured))
        self.assertEqual(len(result["runs"]["stock.jsonl.gz"]["cases"]),5)

    def test_reject_bad_packets_including_warmup(self):
        from benchmarks.ds41_main29_report import audit
        with gzip.open(DATA/"optimized.jsonl.gz","rt") as stream:
            rows = [json.loads(line) for line in stream]
        with self.assertRaises(ValueError):
            audit(rows[:-1])
        warmup = next(r for r in rows if r["event"] == "request")
        warmup["speculative_decoding"]["rounds"][0][0] += 1
        with self.assertRaises(ValueError):
            audit(rows)
