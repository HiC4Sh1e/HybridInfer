"""Small CPU regressions. No network, external trace, or NPU is needed."""
from contextlib import redirect_stderr
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from hybridinfer import agentx, bench


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def _run(self, *extra):
        args = ["--lengths", "128", "256", "--batches", "2,4,8",
                "--decode-tokens", "4", "--warmup", "0", "--reps", "2"]
        return bench.run(bench.parse_args([*args, *extra]))

    def test_cache_reuse_and_token_accounting(self):
        result = self._run()
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["results"]), 6)
        self.assertEqual(result["tokens"], 2 * (2 + 4 + 8) * 1023 * 2)
        self.assertEqual(result["engine_stats"]["prime_tokens"], 246)
        for row in result["results"]:
            b = row["batch_size"]
            self.assertEqual(row["prefix_hits"], [123 * (row["length"] // 128)] * b)
            self.assertEqual(row["checked_tokens"], 1024 * 2 * b)
            self.assertAlmostEqual(row["throughput_tps"], 1000 * b / row["tpot_ms"])
            self.assertEqual(row["sample_count"], 2046)
            self.assertEqual(row["output_tokens"], 1024)
            self.assertGreater(row["p95_ms"], 0)
            self.assertGreater(row["ttft_ms"], 0)
            self.assertGreaterEqual(row["prefix_hit_rate"], 0.95)

    def test_cold_vs_primed_and_streaming_vs_block(self):
        warm = self._run()
        cold = self._run("--prefix-hit-rate", "0", "--prefill-chunk", "17")
        block = self._run("--decode-block", "4")
        self.assertEqual(cold["prefix_hit_rate"], 0)
        self.assertEqual(warm["output_digest"], cold["output_digest"])
        self.assertEqual(warm["output_digest"], block["output_digest"])
        self.assertEqual(block["sample_count"], 256 * 6 * 2)
        self.assertEqual(block["tokens"], warm["tokens"])
        self.assertNotEqual(warm["results"][0]["timing_scope"], block["results"][0]["timing_scope"])

    def test_detect_mismatch(self):
        reference = bench._reference

        def wrong(*args):
            rows = reference(*args)
            rows[0][0] = (rows[0][0] + 1) % 256
            return rows

        with patch.object(bench, "_reference", wrong):
            result = self._run()
        self.assertFalse(result["passed"])
        self.assertLess(result["accuracy"], 1)
        self.assertTrue(all(not row["passed"] for row in result["results"]))

    def test_matrix_and_cli(self):
        self.assertEqual(bench.parse_args([]).decode_tokens, 1023)
        self.assertEqual(bench.parse_args(["--decode-tokens", "32767"]).decode_tokens, 32767)
        self.assertEqual(tuple(bench.parse_args([]).lengths),
                         (6144, 16384, 65536, 131072, 262144, 524288))
        self.assertEqual(bench.parse_args(["--lengths", "6k,16K"]).lengths, [6144, 16384])
        prompts, hits, _ = bench._inputs(bench.parse_args(["--case", "chinese"]), 36)
        self.assertEqual(bytes(list(prompts[0])), bench.CHINESE)
        self.assertEqual(len({tuple(row) for row in prompts}), 8)
        self.assertEqual(hits, [35] * 8)
        for options in (["--graph"], ["--decode-block", "0"], ["--batches", "0"],
                        ["--case", "agentx"], ["--lengths", "6K,6144"],
                        ["--lengths", "1024K"], ["--prefix-hit-rate", "1"]):
            with self.subTest(args=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(options)


class TestAgentX(unittest.TestCase):
    @staticmethod
    def _session(blocks, nested=False):
        hashes = list(range(blocks))
        # A repeated hash after the first mismatch is not part of the prefix.
        requests = [dict(type="s", model="example", **{"in": blocks * 64, "out": 160},
                         hash_ids=hashes),
                    dict(type="s", model="example", **{"in": blocks * 64, "out": 144},
                         hash_ids=hashes[:-2] + [-1, hashes[-1]])]
        if nested:
            requests = [dict(type="subagent", requests=requests)]
        return dict(block_size=64, hash_id_scope="local", requests=requests)

    def test_pinned_source_and_ragged_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            trace, stats = Path(folder) / "trace.jsonl", Path(folder) / "stats.json"
            raw = "".join(json.dumps(self._session(n, nested)) + "\n"
                          for n, nested in [(40, False), (41, True)])
            trace.write_bytes(raw.encode())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                agentx.extract(trace, 2)
            with patch.object(agentx, "SHA256", sha256(raw.encode()).hexdigest()):
                data = agentx.extract(trace, 2)
                self.assertEqual([r["prefix_tokens"] for r in data["rows"]], [2432, 2496])
                self.assertNotIn("hash_ids", json.dumps(data))
                self.assertNotIn("example", json.dumps(data))
                stats.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    agentx.load(stats, 2, 144)
                with self.assertRaises(ValueError):
                    agentx.load(stats, 3, 2)
                args = bench.parse_args(["--case", "agentx", "--agentx", str(stats),
                                         "--batches", "2", "--decode-tokens", "2",
                                         "--reps", "1", "--warmup", "0"])
                threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    row = bench.run(args)["results"][0]
                finally:
                    torch.set_num_threads(threads)
                self.assertTrue(row["passed"])
                self.assertEqual(row["input_lengths"], [2560, 2624])
                self.assertEqual(row["prefix_hits"], [2432, 2496])
                self.assertEqual(row["trace_output_lengths"], [144, 144])
                self.assertEqual(row["output_tokens"], 1024)
                self.assertEqual(row["length"], 2624)


if __name__ == "__main__":
    unittest.main()
