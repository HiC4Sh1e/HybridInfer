from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest

from benchmarks.ds41_four_way import metrics, read
from benchmarks.ds41_vllm_stock import request_row
from benchmarks.ds41_stock_parity import audit, probe_set
from hybridinfer.core.timing import round_timing
from hybridinfer.models.ds41 import digest


class FourWay(unittest.TestCase):
    def test_diagnostic_taps_removed_and_record_only_digests(self):
        import torch
        from types import SimpleNamespace as NS
        from benchmarks.ds41_parity_trace import Trace

        class Layer(torch.nn.Module):
            def forward(self, positions, hidden):
                return hidden + 1, None

        layer = Layer()
        model = NS(model=NS(layers=[layer]))
        target = NS(round_forward=lambda anchor: ([1,2,3,4,5], []))
        original = target.round_forward
        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
            trace = Trace(model)
            trace.direct(target)
            layer(torch.arange(8), torch.zeros(8,4,2,dtype=torch.bfloat16))
            target.round_forward(42)
            result = trace.collect()
            self.assertIs(target.round_forward, original)
            self.assertEqual(len(layer._forward_hooks), 0)
            self.assertEqual(result["verify"], [digest([42,1,2,3,4,5])])
            self.assertEqual(result["prefill"][0]["count"], 8)
            self.assertEqual(len(result["prefill"][0]["layers"]["0"][0]), 64)

    def test_prefill_matrix_holds_query_and_decode_fixed(self):
        from benchmarks import ds41_boundaries
        import json

        with TemporaryDirectory() as tmp:
            worker = Mock()
            worker.target.compiled_prefill = True
            worker.pin.return_value = worker.pin_pages.return_value = "key"
            results = dict(token_ids=[7]*1024, cache_hits=[7040], stats={"speculative_decoding": None})
            worker.infer.return_value = results
            base = Path(tmp)
            with patch.object(ds41_boundaries, "alternate_suffixes", return_value=([2]*119, [3]*93)):
                ds41_boundaries.compare_prefills(worker, [1]*7168, base, base/"x.jsonl")
            rows = [json.loads(s) for s in (base/"x.prefills.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),8)
            self.assertEqual(len({r["input_digest"] for r in rows}), 2)
            self.assertEqual(len({(r["compiled"],r["full"]) for r in rows}), 4)
            self.assertIs(worker.target.compiled_prefill, True)
            self.assertEqual(worker.infer.call_count, 32)
            self.assertEqual((worker.pin.call_count,worker.pin_pages.call_count), (2,2))

    def test_original_engine_rechecks_start_with_a_fresh_cache(self):
        import json
        from types import SimpleNamespace as NS
        from benchmarks import ds41_vllm_stock as bench, ds41_parity_trace

        with TemporaryDirectory() as tmp:
            args = NS(model_dir=Path(tmp), tpot41=Path(tmp), lengths=[6144],
                      capacity=264192, chunk=2048, no_apc=False, trust_remote_code=False,
                      memory=.9, repeats=5, check_boundaries=False, trace_parity=False,
                      output=Path(tmp)/"x.jsonl", repeat_probes=3)
            worker = Mock(profile="test")
            worker.engine.vllm_config.cache_config.enable_prefix_caching = True
            worker.engine.collective_rpc.return_value = [dict(verify=[]),None]
            worker.infer.side_effect = lambda r:dict(token_ids=[7]*r["max_new_tokens"], cache_hits=[7040],
                                                     stats={"speculative_decoding":None})
            with patch.object(bench, "comparison_input", return_value=([1]*7168, digest([7]*1024))), \
                    patch.object(bench, "alternate_suffixes", return_value=([2]*119,[3]*93)), \
                    patch.object(ds41_parity_trace, "stock_worker", return_value=worker), patch("builtins.print"):
                bench.run(args)
            rows = [json.loads(s) for s in (Path(tmp)/"x.rechecks.jsonl").read_text().splitlines()]
            self.assertEqual([r["rep"] for r in rows], [0,0,1,1,2,2])
            self.assertEqual(sum(t["trace"] is not None for t in rows), 2)
            self.assertEqual(worker.infer.call_count, 32)
            self.assertEqual(worker.reset_prefix_cache.call_count, 3)
            self.assertEqual(worker.engine.collective_rpc.call_count, 4)
            worker.close.assert_called_once()

    def test_packet_count_is_not_verification_count(self):
        packets = [[2., 1], [7., 3], [12., 4]]
        spec = dict(acceptance_histogram=[1, 0, 2, 0, 0, 0])
        stats = round_timing(packets, spec, engine=True)
        self.assertEqual(stats["decode_rounds"], 3)
        self.assertAlmostEqual(stats["itl_ms"], 10/3)
        self.assertFalse(stats["itl_estimated"])
        self.assertEqual(round_timing(packets, engine=True)["itl_ms"], 5.)
        self.assertTrue(round_timing(packets, engine=True)["itl_estimated"])
        self.assertIsNone(round_timing([[1., 1]])["itl_ms"])
        self.assertIsNone(round_timing([[1., 4]], spec, engine=True)["itl_ms"])

    def test_stock_is_the_output_reference_even_if_tp8_differs(self):
        base = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        engine = base/"ds41-stock-vllm.jsonl.gz"
        earlier = audit(engine, base/"ds41-rowfix.jsonl.gz")
        self.assertFalse(earlier["passed"])
        self.assertEqual([x["first_difference"] for x in earlier["checks"]], [9, None])
        ref = [r for r in read(engine) if r["event"] == "prompt_probe"]
        native = [r for r in read(base/"ds41-four-stock.jsonl.gz") if r["event"] == "prompt_probe"]
        self.assertNotEqual(ref[0]["output_digest"], native[0]["output_digest"])
        trial = [dict(r, backend="direct", speculative_decoding={}) for r in ref]
        self.assertTrue(all(r["exact"] for r in probe_set(ref, trial).values()))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            probe_set(ref, trial[:1])
        with self.assertRaisesRegex(ValueError, "different"):
            probe_set(ref, [dict(trial[0], input_digest="f"*64), trial[1]])
        with self.assertRaisesRegex(ValueError, "7040"):
            probe_set(ref, [dict(trial[0], cached_tokens=6912), trial[1]])
        trial = deepcopy(trial)
        trial[0]["prefix_digests"][12] = "1"*64
        self.assertEqual(probe_set(ref,trial)[119]["first_difference"], 12)
        with self.assertRaisesRegex(ValueError, "invalid"):
            probe_set(ref, [dict(trial[0], output_digest="f"*64), trial[1]])

    def test_boundary_probe_uses_real_model_outputs_and_records_actual_hit_counts(self):
        from benchmarks import ds41_boundaries
        with TemporaryDirectory() as directory:
            variants = [[2]*119, [3]*93]
            stock, direct = Mock(), Mock()
            lengths = [7040, 6912, 6784, 6144, 0]

            def responses():
                hits = iter(n for n in lengths for _ in variants)

                def respond(req):
                    count = req["max_new_tokens"]
                    cached = next(hits) if req.get("suffix_ids", req.get("token_ids"))[-1] != 1 else 0
                    return dict(token_ids=[7]*count, cache_hits=[cached], stats={"speculative_decoding": None})

                return respond

            stock.infer.side_effect = responses()
            direct.infer.side_effect = responses()
            direct.pin.return_value = "key"
            base = Path(directory)
            with patch.object(ds41_boundaries, "alternate_suffixes", return_value=variants):
                for engine, use_direct in ((stock, False), (direct, True)):
                    name = "direct" if use_direct else "stock"
                    ds41_boundaries.probe_boundaries(engine, [1]*7168, base, base/(name+".jsonl"), direct=use_direct)
            result = audit(base/"stock.boundaries.jsonl", base/"direct.boundaries.jsonl", boundaries=True)
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["checks"]), 10)
            self.assertTrue(all(r["stock_cached"] == r["direct_cached"] == r["prefix"]
                                for r in result["checks"]))
            left, right = (read(base/(name+".boundaries.jsonl")) for name in ("stock", "direct"))
            for cached in (0, 6912, None):
                with self.subTest(cached=cached), self.assertRaisesRegex(ValueError, "cache boundary"):
                    probe_set(left, [dict(right[0], cached_tokens=cached), *right[1:]], boundaries=True)
            self.assertEqual([len(c.args[0]) for c in direct.pin.call_args_list], lengths[:-1])
            self.assertEqual(stock.reset_prefix_cache.call_count, 10)
            self.assertEqual(direct.infer.call_count, 10)
            self.assertEqual(stock.infer.call_count, 18)

    def test_recorded_full_engine_and_direct_are_not_interchangeable(self):
        import json
        from benchmarks.ds41_four_way import compare
        from benchmarks.ds41_stock_parity import trace_report

        base = Path(__file__).resolve().parents[1]/"benchmarks"/"data"

        def log(key):
            return base/("ds41-"+key+".jsonl.gz")

        table = json.loads((base/"ds41-four-way.json").read_text(encoding="utf8"))
        runs = dict(tp8=log("four-stock"), ascend950=log("four-optimized"),
                    vllm=log("stock-vllm"), direct=log("heads"))
        result = compare(runs, "dspark_inline_heads_graph")
        self.assertEqual(json.loads(json.dumps(result)), table)
        self.assertFalse(result["direct_matches_vllm_stock"])
        self.assertEqual([result["direct_vs_vllm_stock"][i]["first_difference"] for i in (119, 93)],
                         [20, 4])
        self.assertTrue(all(r["eligible"] and r["rounds_per_request"] == 11 for r in result["results"]))
        with self.assertRaisesRegex(ValueError, "different replay mode"):
            compare(runs, "dspark_heads_graph")
        checks = audit(log("stock-replay.boundaries"), log("heads.boundaries"), boundaries=True)
        self.assertFalse(checks["passed"])
        self.assertEqual(sum(t["exact"] for t in checks["checks"]), 2)
        self.assertTrue(all(t["stock_cached"] == t["direct_cached"] == t["prefix"] for t in checks["checks"]))
        traces = trace_report(log("stock-replay.trace"), log("heads.trace"))
        self.assertEqual([r["first_verify_input_difference"] for r in traces], [5, 1, 2, 1])
        self.assertTrue(all(r["first_prefill_difference"] == "no_layer_capture" for r in traces))

    def test_recorded_original_engine_is_stable_across_starts_but_not_cache_resets(self):
        from benchmarks.ds41_stock_parity import stock_rechecks
        base = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        ref = []
        for name in ("stock-vllm", "stock-replay", "stock-repeat"):
            rows = read(base/f"ds41-{name}.jsonl.gz")
            ref.append([(r["input_digest"], r["prefix_digests"]) for r in rows if r["event"] == "prompt_probe"])
        self.assertEqual(ref[0], ref[1])
        self.assertEqual(ref[1], ref[2])
        result = stock_rechecks(base/"ds41-stock-repeat.jsonl.gz")
        self.assertFalse(result["repeatable"])
        self.assertEqual([x["first_difference"] for x in result["checks"]], [11,None,20,None,11,None])
        digests = {x["suffix"]:x["suffix_digest"] for x in read(base/"ds41-heads.probes.jsonl.gz")}
        for row in read(base/"ds41-stock-repeat.rechecks.jsonl.gz")[-2:]:
            sample, = row["trace"]["samples"]
            self.assertEqual((sample["count"],sample["padded"],sample["start"]),
                             (row["suffix"], row["suffix"], 7040))
            self.assertEqual(sample["tokens"], digests[row["suffix"]])

    def test_compilation_and_full_prompt_are_independent_controls(self):
        base = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        samples = read(base/"ds41-compiled.prefills.jsonl.gz")
        self.assertEqual(len(samples), 8)
        self.assertTrue(all(x["cached_tokens"] == 7040 for x in samples))
        rows = {(x["compiled"], x["full"], x["suffix"]): x for x in samples}
        for full in (True, False):
            for suffix in (119,93):
                x, y = rows[True, full, suffix], rows[False, full, suffix]
                self.assertEqual(x["prefix_digests"], y["prefix_digests"])
                z = rows[True, not full, suffix]
                self.assertEqual(x["input_digest"], z["input_digest"])
                self.assertNotEqual(x["output_digest"], z["output_digest"])
        for kind in ("heads", "compiled"):
            import json
            report = json.loads((base/f"ds41-{kind}-screen.json").read_text(encoding="utf8"))
            self.assertEqual(report["repeat_screen_passed"], kind == "compiled")
            self.assertFalse(report["passed_with_stock"])
            self.assertFalse(report["eligible_with_boundaries"])
            self.assertEqual(report["stock_parity"], audit(base/"ds41-stock-replay.jsonl.gz",
                                                           base/f"ds41-{kind}.jsonl.gz"))

    def test_greedy_and_compressed_deliveries(self):
        packets = [[100., 1], [104., 1], [106., 1]]
        self.assertEqual(round_timing(packets)["itl_ms"], 3.)
        self.assertEqual(round_timing(packets)["tokens_per_round"], 1.)
        result = round_timing([[1., 1], [13., 7]], {"num_spec_steps": 3}, engine=True)
        self.assertEqual(result["itl_ms"], 4.)
        self.assertEqual(result["tokens_per_round"], 7/3)
        self.assertFalse(result["itl_estimated"])
        for invalid in ({"num_spec_steps": 1, "acceptance_histogram": [1, 1]},
                        {"acceptance_histogram": [-1, 2]}):
            with self.assertRaises(ValueError):
                round_timing(packets, invalid, engine=True)
        with self.assertRaises(ValueError):
            round_timing(packets[::-1])

    def test_user_prefix_excludes_system_anchor(self):
        result = dict(token_ids=list(range(1024)), cache_hits=[7040], stats={})
        row = request_row(result, 6144, digest(result["token_ids"]), 1)
        self.assertTrue(row["ok"])
        self.assertEqual(row["hits"], 6016)
        self.assertAlmostEqual(row["hit_rate"], 6016/6144)
        result["cache_hits"] = [None]
        self.assertIsNone(request_row(result, 6144, "-", 0)["hit_rate"])

    def test_stock_engine_uses_verified_rounds_not_token_gaps(self):
        rows = read(Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-stock-vllm.jsonl.gz")
        rows = [r for r in rows if r["event"] == "request" and r["length"] == 6144]
        r = metrics(rows, 5, 6144, rows[0]["output_digest"])
        self.assertAlmostEqual(r["itl_ms"], 4.12298, places=5)
        self.assertFalse(r["itl_estimated"])
        self.assertEqual(r["rounds_per_request"], 11)
        self.assertAlmostEqual(r["first_round_ms"] + r["later_round_ms"]*10, r["itl_ms"]*11)
        self.assertGreater(r["first_round_ms"], r["later_round_ms"])

    def test_verified_rounds_report_different_units(self):
        rows = read(Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-context.jsonl.gz")
        rows = [r for r in rows if r["event"] == "request" and r["length"] == 6144
                and r["mode"] == "dspark_context_graph"]
        digest0 = rows[0]["output_digest"]
        result = metrics(rows, 5, 6144, digest0)
        self.assertAlmostEqual(result["tpot_ms"], .9015, places=4)
        self.assertAlmostEqual(result["itl_ms"], 5.16317, places=5)
        self.assertAlmostEqual(result["tokens_per_round"], 63/11)
        for key in ("tpot_ms", "itl_ms", "hits", "itl_p95_ms"):
            bad = deepcopy(rows)
            bad[-1][key] = -1
            with self.assertRaises(ValueError):
                metrics(bad, 5, 6144, digest0)
        rows[-1].update(hits=5120, hit_rate=5120/6144)
        self.assertFalse(metrics(rows, 5, 6144, digest0)["eligible"])
