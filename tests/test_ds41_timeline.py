import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hybridinfer.experiments.ds41_graph_check import _aligned
from hybridinfer.experiments.ds41_timeline import summarize, workloads
from hybridinfer.experiments.ds41_timeline_report import audit, request_metrics
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls


def run_fixture():
    events = [dict(event="timeline_setup", repeats=3)]
    def add(phase, b, arm, rep=0, seq=0):
        start = len(events) * 50
        width = int(arm[5:])
        rows = []
        for j in range(b):
            q = j if phase != "reference" else seq
            p = start + (b-j-1)*5 + 1
            rows.append(dict(length=6144, sequence=q, slot=j, hit=6016, begin=p,
                             ready=p+4, first=start+41, last=start+43, tokens=3,
                             chunks=[[p+i+1, width] for i in range(128//width)],
                             packets=[[start+43, 2]], input_digest=str(q),
                             output_digest="o", reference_digest="o", errors=0))
        events.append(dict(event="timeline", phase=phase, rep=rep, variant=arm, serial=len(events),
                           case="6144", rows=rows, plan="tp8" if b==1 else "both",
                           begin=start, end=start+44, bad_ranks=0, captured=0))
    for j in range(8):
        add("reference", 1, "eager128", seq=j)
    arms = ["eager128", "graph128", "graph64", "graph32"]
    for b in [1, 2, 4, 8]:
        for arm in arms:
            add("warmup", b, arm)
        for r in range(1, 4):
            for arm in arms if r % 2 else arms[::-1]:
                add("measure", b, arm, r)
    events.append(dict(event="timeline_complete", trials=len(events)-1))
    return events


class TimelineTests(unittest.TestCase):
    def test_diagnostic_width_preserves_keys_and_restores_selection(self):
        def select(x, q, start, keys):
            return keys
        attn = SimpleNamespace(rank_indices=True, r=2, _select=select)
        e = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(attn=attn)]))
        keys = torch.ones(1, 544, 4)

        def run(e, ids, pos, final):
            result = attn._select(None, None, pos, keys)
            self.assertEqual(result.shape, (1, 576, 4))
            self.assertTrue(torch.equal(result[:, :544], keys))
            self.assertFalse(result[:, 544:].any())
            raise RuntimeError("test interrupt")

        with self.assertRaisesRegex(RuntimeError, "test interrupt"):
            _aligned(run)(e, [1]*64, 1024, False)
        self.assertIs(attn._select, select)

    def test_matrix(self):
        events = run_fixture()
        results, rows = audit(events, (6144,))
        self.assertEqual(len(results), 16)
        self.assertEqual(len(rows), 248)
        self.assertTrue(all(r["tpot_ms"] == 1 for r in results))
        self.assertTrue(all(r["ttft_ms"] == 41 for r in results))
        self.assertEqual(list(workloads([1,2,3,4,5,6]))[-1],
                         ("mixed", [1,6,2,5,3,4,6,1], (2,4,8)))

    def test_reject_incomplete_or_changed_evidence(self):
        fixture = run_fixture()
        for field, value in (("first", -1), ("input_digest", "different"),
                             ("hit", 0), ("tokens", 7), ("chunks", [])):
            events = copy.deepcopy(fixture)
            events[-2]["rows"][0][field] = value
            with self.assertRaises(ValueError):
                audit(events, (6144,))
        with self.assertRaises(ValueError):
            audit(fixture[:-1], (6144,))
        fixture[-2]["rows"][0].update(errors=1, output_digest="bad")
        results, _ = audit(fixture, (6144,))
        self.assertEqual(sum(r["errors"] for r in results), 1)

    def test_speculative_packet_clipping(self):
        packet = np.zeros((2, 10), dtype=np.int64)
        packet[:, :2].view("<i4")[:, 1] = [2, 6]
        self.assertEqual(controls(packet)[:, 1].tolist(), [2, 6])
        events = []
        for j in (1, 0):
            events.extend([("begin", j, None, 1), ("chunk", j, 128, 2),
                           ("ready", j, 6016, 3), ("first", j, [1], 4)])
        for i in range(3):
            events.append(("packet", i, packet, 5+i))
        rows = summarize(events, [6144]*2, [[1]*6, [1]*4], [6016]*2)
        self.assertEqual(rows[0]["packets"], [[5, 2], [6, 2], [7, 1]])
        self.assertEqual(rows[1]["packets"], [[5, 3]])
        trial = dict(begin=0, end=8, rows=rows, serial=1, case="6144", variant="graph128",
                     phase="measure", rep=1, bad_ranks=0)
        for row in rows:
            row.update(input_digest="x", reference_digest="y", errors=0, sequence=0)
        self.assertEqual(list(request_metrics(trial))[1]["tpot_ms"], 1/3)
