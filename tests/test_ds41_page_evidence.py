"""Guard archived device evidence. No devices, private data or model files needed."""
from contextlib import contextmanager
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BENCH = Path(__file__).resolve().parents[1]/"benchmarks"


@contextmanager
def tools():
    with patch.object(sys, "path", [str(BENCH), *sys.path]):
        from check_page_replays import audit, read_events
        yield audit, read_events


@unittest.skipUnless(find_spec("hybridrsi"), "needs the sibling HybridRSI checkout")
class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tools() as (_, read):
            cls.events = read(BENCH/"data"/"ds41-pages.jsonl.gz")
            cls.previous = read(BENCH/"ds41-timeline.jsonl.gz")

    def test_page_trace_matches_historical_tp8(self):
        with tools() as (audit,_):
            result = audit(self.events, self.previous)
        self.assertEqual(len(result["comparison"]), 27)
        self.assertEqual(len(result["gates"]), 81)
        for key in ("bad_states","bad_replays","bad_outputs","historical_reference_differences"):
            self.assertEqual(result[key], 0)
        self.assertTrue(all(r["same_packets"] for r in result["comparison"]))
        self.assertTrue(all(not (r["extra_maps"] or r["extra_unmaps"]) for r in result["memory"]))

    def test_detect_missing_replay_or_corrupt_counter(self):
        events = list(self.events)
        ix = next(i for i,t in enumerate(events) if t["event"]=="page_replay")
        with tools() as (audit,_):
            with self.assertRaisesRegex(ValueError, "missing replay"):
                audit(events[:ix]+events[ix+1:])
            events[ix] = deepcopy(events[ix])
            events[ix]["committed"][0][0] = 0
            with self.assertRaisesRegex(ValueError, "invalid decode packet"):
                audit(events)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit(self.events[:-1])

    def test_warmed_page_controls(self):
        with tools() as (_, read):
            from check_page_sweep import check, mean_timeline
            events = read(BENCH/"data"/"ds41-pages-sweep.jsonl.gz")
            result = check(events, self.previous)
            self.assertFalse(result["errors"])
            self.assertEqual(len(result["comparison"]), 60)
            self.assertEqual(mean_timeline(result["comparison"]).count('height="25"'), 30)
            corrupt = list(events)
            i = next(i for i,t in enumerate(events) if t["event"]=="sweep_replay")
            corrupt[i] = dict(events[i], phase="measure")
            with self.assertRaisesRegex(ValueError, "warmup"):
                check(corrupt, self.previous)
