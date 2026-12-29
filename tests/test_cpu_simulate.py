"""Offline TP8 cost model and virtual time. No accelerator imports."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from hybridinfer.backends.cpu.simulate import simulate, simulate_result


class Simulation(unittest.TestCase):
    def test_cli_uses_portable_calibration_and_external_trajectory(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "accepted.json"
            dest = Path(directory) / "results" / "timeline.json"
            source.write_text(json.dumps([[5] * 170 + [2]]), encoding="utf8")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    """
import sys
from hybridinfer.backends.cpu.simulate import main
assert not any(pkg in sys.modules for pkg in ('torch', 'torch_npu', 'engine', 'vllm'))
main()
""",
                    "--lengths",
                    "6K",
                    "--accepted-steps",
                    str(source),
                    "--trace",
                    "--output",
                    str(dest),
                ],
                check=True,
            )
            report = json.loads(dest.read_text(encoding="utf8"))
        self.assertEqual(report["acceptance_source"], "trajectory")
        self.assertEqual(report["trace"][-1]["accepted"], [2])
        self.assertEqual(report["trace"][-1]["delivered"], [3])
        self.assertAlmostEqual(report["trace"][-1]["delivery_us"], report["decode_ms"] * 1000)

    def test_boundary_and_packet_clipping(self):
        r = simulate(6144, trace=True, output_tokens=64)
        self.assertEqual(r["kind"], "simulation")
        self.assertNotIn("token_ids", r)
        self.assertEqual((r["output_tokens"], r["rounds"]), (1024, 171))
        self.assertEqual(r["trace"][-1]["delivered"], [3])
        self.assertEqual(r["trace"][-1]["accepted"], [5])
        self.assertAlmostEqual(r["itl_ms"] * 171, r["tpot_ms"] * 1023)
        self.assertAlmostEqual(r["acceptance"], 1.0)
        self.assertAlmostEqual(r["decode_tps"], 1000 / r["tpot_ms"])
        self.assertEqual([x["slot"] for x in r["trace"][:3]], [0, 1, 0])
        cross = simulate(131072 - 6, trace=True)
        self.assertEqual(cross["plan_rounds"], {"local": 1, "shared": 170})
        self.assertEqual(cross["trace"][1]["cursor"], [132096])

    def test_lookahead_and_waiting(self):
        a = simulate(6144, profile="four")
        b = simulate(6144, profile="four", lookahead=1, dispatch_us=100, copy_us=50, host_us=50)
        c = simulate(6144, profile="four", lookahead=2, dispatch_us=100, copy_us=50, host_us=50, trace=True)
        first, second, third = c["trace"][:3]
        self.assertLess(second["dispatch_end_us"], first["compute_end_us"])
        self.assertEqual(first["delivery_us"], third["dispatch_start_us"])
        self.assertEqual(first["copy_start_us"], second["compute_start_us"])
        self.assertAlmostEqual(b["itl_ms"] - a["itl_ms"], 0.2)
        self.assertAlmostEqual(c["itl_ms"] - a["itl_ms"], 0.2 / 171)
        self.assertLess(c["tpot_ms"], b["tpot_ms"])
        for row in (a, b, c):
            self.assertAlmostEqual(
                sum(row["operator_us"].values()) + row["exposed_us"], row["decode_ms"] * 1000
            )
        slower = simulate(6144, profile="four", accepted=2)
        self.assertEqual(slower["rounds"], 341)
        self.assertGreater(slower["tpot_ms"], a["tpot_ms"] * 1.98)

    def test_batch_slot_tail_and_cost_partition(self):
        base = simulate([6144, 524288], profile="batch", accepted=[5, 0], trace=True)
        self.assertEqual(base["rounds"], 1023)
        self.assertEqual([r["rounds"] for r in base["requests"]], [171, 1023])
        self.assertEqual(base["trace"][-1]["delivered"], [0, 1])
        self.assertEqual(base["requests"][0]["acceptance"], 1.0)
        self.assertAlmostEqual(base["decode_tps"] * base["decode_ms"], 2046000)
        self.assertEqual(base["shape"], "mixed")
        self.assertEqual(len(base["layers"]), 40)
        smaller = simulate([6144, 524288], profile="batch", accepted=[5, 0], factors={"L20.indexed": 0.5})
        self.assertAlmostEqual(
            base["decode_ms"] - smaller["decode_ms"], base["layers"][20]["indexed"] * 0.5 / 1000
        )
        self.assertEqual(base["operator_us"]["moe"], smaller["operator_us"]["moe"])
        no_poll = simulate([6144, 524288], profile="batch", accepted=[5, 0], factors={"moe.poll": 0})
        self.assertAlmostEqual(
            base["decode_ms"] - no_poll["decode_ms"], base["subsets_us"]["moe.poll"] / 1000
        )

    def test_tuned_ratio_and_measurement_boundaries(self):
        lens = [6144, 524288]
        base = simulate(lens, profile="batch", plan="stock")
        tuned = simulate(lens, profile="batch", plan="tuned")
        self.assertEqual(base["ttft_ms"], tuned["ttft_ms"])
        self.assertEqual(tuned["layers"], [])
        self.assertEqual(set(tuned["operator_us"]), {"round"})
        self.assertEqual(tuned["calibration"], "scale/tuned")
        self.assertLess(tuned["tpot_ms"], base["tpot_ms"])
        self.assertEqual(tuned["assumed_accepted"], [5, 5])
        with self.assertRaises(ValueError):
            simulate(lens, profile="batch", plan="tuned", factors={"moe": 0.5})
        with self.assertRaises(ValueError):
            simulate(6144, plan="tuned")
        with self.assertRaises(ValueError):
            simulate(lens, profile="batch", plan="group")

    def test_strict_trace_and_capacity(self):
        a = simulate(6144, accepted_steps=[[5] * 170 + [2]])
        self.assertEqual(a["rounds"], 171)
        self.assertAlmostEqual(a["acceptance"], 852 / 855)
        for opts in (
            dict(accepted_steps=[[5]]),
            dict(accepted_steps=[[5] * 172]),
            dict(accepted=6),
            dict(accepted=True),
            dict(lookahead=0),
            dict(factors={"unknown": 1}),
            dict(dispatch_us=float("nan")),
            dict(output_tokens=-1),
            dict(trace="yes"),
        ):
            with self.subTest(opts), self.assertRaises(ValueError):
                simulate(6144, **opts)
        for lengths, profile in (
            ([6144] * 2, "single"),
            (2048, "single"),
            (524288, "four"),
            ([16384] * 3, "batch"),
            (524289, "single"),
        ):
            with self.assertRaises(ValueError):
                simulate(lengths, profile=profile)
        for factors in ({"moe": 1, "moe.poll": 0.8}, {"moe": -1}, {"indexed": float("inf")}):
            with self.assertRaises(ValueError):
                simulate([6144, 6144], profile="batch", factors=factors)
        with self.assertRaises(ValueError):
            simulate(524288, output_tokens=32768)

    def test_observed_hit_boundary(self):
        result = dict(
            backend="cpu",
            cache_hits=[6016],
            stats=dict(source="cpu_wall", input_lengths=[6144], output_tokens=1024),
            token_ids=[7] * 1024,
        )
        hot = simulate_result(result)
        self.assertGreater(hot["ttft_ms"], 0)
        result["cache_hits"] = [0]
        cold = simulate_result(result)
        self.assertIsNone(cold["ttft_ms"])
        self.assertIsNone(cold["e2e_tps"])
        self.assertEqual(cold["tpot_ms"], hot["tpot_ms"])
        result["token_ids"].pop()
        with self.assertRaises(ValueError):
            simulate_result(result)
