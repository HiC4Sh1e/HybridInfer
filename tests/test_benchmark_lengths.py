import os
from unittest import TestCase
from unittest.mock import patch

from benchmarks.ds41_four_way import metrics
from benchmarks.ds41_stock_1k import flags, packet_cursor
from benchmarks.ds41_stock_1k_report import audit_packets
from hybridinfer.experiments.benchmark_lengths import (MIN_OUTPUT, checked_batch, ds41_capacity, ds41_output, measured_length,
                                           output_length, prefix_hashes, rejection_schedule, repeat_reference)
from hybridinfer.models.ds41 import digest


class OutputLength(TestCase):
    def test_request_floor(self):
        for n in (1, 8, 16, 32, 64, 128, 256, 512, 1023, 1024, 1025, 32768):
            self.assertEqual(output_length(n), max(1024, n))
            with patch.dict(os.environ, DS41_OUTPUT=str(n)):
                self.assertEqual(ds41_output(), max(1024, n))
        for n in (0, -1, 32.5, False, "64"):
            with self.assertRaises(ValueError):
                output_length(n)

    def test_count_every_lane(self):
        rows = [[0]*1024, [1]*1024]
        self.assertIs(checked_batch({"token_ids":rows}, 2), rows)
        for invalid in (rows[:1], [[0]*1023, [1]*1025]):
            with self.assertRaises(RuntimeError):
                checked_batch({"token_ids":invalid}, 2)

    def test_archive_and_references(self):
        self.assertEqual(measured_length([{}]), 64)
        self.assertEqual(measured_length([dict(output_tokens=1024)]), 1024)
        for logs in ([], [{}, {"output_tokens":1024}], [{"output_tokens":32}]):
            with self.assertRaises(ValueError):
                measured_length(logs)
        ids = repeat_reference()
        self.assertEqual(len(ids), 1024)
        chain = prefix_hashes(ids)
        self.assertEqual(chain[63], "71b8eb68d8c521bf1c15b57edcef47513c791de889276959aaf9c7de7e55cfca")
        self.assertEqual(chain[-1], "e3578c0ff14a51cbbfc7dbaca3d9a6d0ffe48b9903a750ed82f1dd9c13fa3d6d")
        self.assertEqual(digest(ids), chain[-1])
        self.assertEqual(repeat_reference(32768)[:1024], ids)
        self.assertEqual(len(repeat_reference(32768)), 32768)

    def test_capacity_and_rollback(self):
        for size in (1, 2, 4, 8):
            for tokens in (1024, 32768):
                capacity = ds41_capacity(524288, tokens, size)
                self.assertEqual(capacity % 2048, 0)
                reserve = tokens+4 if size == 1 else 6*(tokens-1)
                self.assertGreaterEqual(capacity-8, 524288+1024+reserve)
        self.assertEqual(ds41_capacity(524288, 1024, 8), 532480)
        with self.assertRaises(ValueError):
            ds41_capacity(1 << 20, 1024, 1)
        for tokens in (64, 1024, 32768):
            accepted = rejection_schedule(tokens)
            self.assertEqual(1+sum(n+1 for n in accepted), tokens)
            self.assertEqual(set(accepted), set(range(6)))

    def test_ping_pong_and_stock_cursor(self):
        for count in range(1, 7):
            for dual in (False, True):
                field = 7168 if dual else 7168+count
                self.assertEqual(packet_cursor(7168, field, count, count-1, dual), 7168+count)
                with self.assertRaises(ValueError):
                    packet_cursor(7168, field, count, count-1, not dual)
                with self.assertRaises(ValueError):
                    packet_cursor(7168, field, count, count, dual)
        for profile, switch in (("four", "1"), ("five", "0")):
            settings = flags(profile)
            self.assertEqual(settings["TPOT41_FUSE_JE_DRAFT_CHAIN"], switch)
            self.assertEqual(settings["TPOT41_FUSE_TARGET_ROWS"], "0")

    def test_partial_final_delivery_and_warmup(self):
        tokens = MIN_OUTPUT
        keep = [6]*170 + [3]
        packets = [[21., 1]] + [[21.+3*i, k] for i,k in enumerate(keep, 1)]
        spec = dict(rounds=[[7168+6*i, 5, k] for i,k in enumerate(keep)],
                    accepted_tokens=855, draft_tokens=855, draft_acceptance_rate=1.)
        gold = digest(repeat_reference())
        data = dict(tokens=tokens, output_tokens=tokens, length=6144, elapsed_ms=535., ttft_ms=21.,
                    eos_count=0, backend="tp8", hits=6016, hit_rate=6016/6144, ok=True,
                    speculative_decoding=spec, output_digest=gold, packets=packets, delivery_count=172,
                    decode_rounds=171, itl_samples=1023, tpot_ms=513./1023, itl_ms=3., itl_p95_ms=3.)
        audit_packets(data, tokens)
        warm = dict(data, rep=0, phase="warmup", elapsed_ms=1500.)
        actual = dict(data, rep=1, phase="measure")
        stats = metrics([warm, actual], 1, 6144, gold)
        self.assertAlmostEqual(stats["tpot_ms"], 513./1023)
        self.assertAlmostEqual(stats["itl_ms"], 3.)
        self.assertAlmostEqual(stats["e2e_tps"], 1024000/535.)
        self.assertEqual(stats["rounds_per_request"], 171)
        for invalid in (dict(data, itl_ms=513./1023), dict(data, tokens=64), dict(data, hits=6144),
                        dict(data, packets=packets[:-1]+[[534., 2]])):
            with self.assertRaises(ValueError):
                audit_packets(invalid, tokens)
