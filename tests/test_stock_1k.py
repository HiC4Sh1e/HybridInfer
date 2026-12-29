"""Exercise the stock packet protocol on CPU with both graph interfaces."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from unittest import TestCase

import torch

from benchmarks import ds41_stock_1k as stock
from hybridinfer.backends.tpot41.ascend950 import replay
from benchmarks.ds41_stock_1k_report import audit_packets, check_device, report
from hybridinfer.experiments.benchmark_lengths import repeat_reference


def fake_engine(dual, pattern):
    ready, copied = [Mock(), Mock()], [Mock(), Mock()]
    e = NS(eos_id=-1, stream=Mock(), d2h_stream=Mock(), reducer=Mock(),
           g_pkt_cpu=torch.zeros((2, 10), dtype=torch.int64), g_pkt_ready=ready,
           g_pkt_copied=copied, _seed_graph_state=Mock())
    seq = repeat_reference(1030)
    emitted = 1
    slots = []

    def replay(slot):
        nonlocal emitted
        idx = len(slots)
        slots.append(slot)
        k = pattern[idx % len(pattern)]
        start = 7168+emitted-1
        out = e.g_out_pkt_ring[slot] if dual else e.g_out_pkt
        out[:2].view(torch.int32)[:3] = torch.tensor([start if dual else start+k, k, k-1])
        out[4:4+k] = torch.tensor(seq[emitted:emitted+k])
        emitted += k

    if dual:
        e.g_out_pkt_ring = torch.zeros_like(e.g_pkt_cpu)
        e.npu_graphs = [NS(replay=lambda j=j: replay(j)) for j in range(2)]
    else:
        e.g_out_pkt = torch.zeros(10, dtype=torch.int64)
        e.g_pkt_ring = torch.zeros_like(e.g_pkt_cpu)
        e.npu_graph = NS(replay=lambda: replay(0))
    return e, slots


class StockProtocol(TestCase):
    def test_recorded_stock_matrix(self):
        result = report()
        self.assertEqual(set(result["tpot_reduction"]), set(stock.SIZES))
        for run in result["runs"].values():
            self.assertEqual(run["tokens"], 1024)
            captures = run["device"]
            captures[0]["op_counts_by_rank"][7]["ag_fused_target_40l_mx4direct_kernel"] -= 1
            with self.assertRaisesRegex(ValueError, "per-rank"):
                check_device(captures, run)
            self.assertEqual(run["native"]["tokens"], 1024)
            self.assertEqual(run["native"]["hits"], 0)
            for row in run["samples"].values():
                self.assertTrue(row["eligible"])
                self.assertFalse(row["itl_estimated"])
                self.assertEqual(row["measured"], 5)
                self.assertAlmostEqual(row["tpot_ms"]*1023, row["itl_ms"]*row["rounds_per_request"])
        for size in (119,93):
            self.assertFalse(result["probe_comparison"][size]["exact"])

    def test_fixed_length_pipelined_replays(self):
        fake = NS(synchronize=Mock(), stream=lambda stream: nullcontext())
        cache = NS(tokens=range(6016), admit_chunks=Mock(return_value=[(6144, 6016, torch.tensor(35))]))
        for dual in (True, False):
            for pattern in ([6], [1], [1,2,3,4,5,6]):
                with self.subTest(dual=dual, pattern=pattern):
                    engine, slots = fake_engine(dual, pattern)
                    with patch.object(torch, "npu", fake, create=True), patch.object(replay, "agree") as agree:
                        words, result = stock.request(engine, cache, [0]*128, 1024)
                    agree.assert_called_once_with(words)
                    self.assertEqual(words, repeat_reference())
                    self.assertEqual(len(slots), result["decode_rounds"])
                    self.assertEqual(slots, [i%2 if dual else 0 for i in range(len(slots))])
                    self.assertEqual(len(slots), {(6,):171, (1,):1023, (1,2,3,4,5,6):293}[tuple(pattern)])
                    audit_packets(dict(result, length=6144), 1024)
