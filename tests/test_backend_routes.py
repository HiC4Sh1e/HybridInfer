"""Public backend selection and matching native libraries. No accelerator required."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from hybridinfer import available_backends, available_hardware, create
from hybridinfer.backends.tpot41 import sources
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import batch_defaults, index_modes, single_plan
from hybridinfer.backends.tpot41.ascend950.single import _index_controls
from benchmarks.ds41_stock_1k import baseline_env, flags


class Routes(TestCase):
    def test_public_names(self):
        targets = (("ds41", "tpot41"), ("ds41", "vllm-ascend"))
        self.assertEqual(available_backends(), (("local", "cpu"), *targets))
        for model, backend in targets:
            self.assertEqual(available_hardware(model, backend), ("ascend950",))
            for option in (dict(hardware="cpu"), dict(hardware=""), dict(mode="unsupported")):
                with self.subTest(backend=backend, option=option), self.assertRaises(ValueError):
                    create(dict(model=model, backend=backend, **option))
        with self.assertRaises(ValueError):
            create(dict(model="ds41", backend="tpot41", mode="single", max_slots=8))

    def test_worker_selection_and_legacy_routes(self):
        cases = [
            ("tpot41", {}, "tpot41.ascend950.single"),
            ("tpot41", dict(batch_sizes=(1, 2)), "tpot41.ascend950.ds41_runtime"),
            ("tpot41", dict(mode="batch"), "tpot41.ascend950.ds41_runtime"),
            ("vllm-ascend", {}, "vllm_ascend.ascend950.rank"),
            ("vllm-ascend", dict(mode="engine"), "vllm_ascend.ascend950.engine"),
            ("ascend950", {}, "tpot41.ascend950.ds41_runtime"),
            ("vllm_ascend_model", {}, "vllm_ascend.ascend950.rank"),
            ("vllm_ascend", {}, "vllm_ascend.ascend950.engine"),
        ]
        for backend, options, module in cases:
            original = dict(model="ds41", backend=backend, hardware="ascend950", **options)
            worker = Mock(spec=["health", "infer", "close"])
            with self.subTest(backend=backend), patch("hybridinfer.backends." + module + ".create",
                                                    return_value=worker) as factory:
                self.assertIs(create(original), worker)
                factory.assert_called_once_with({k: v for k,v in options.items() if k != "mode"})
                self.assertEqual(original.get("hardware"), "ascend950")
        with self.assertRaises(ValueError):
            create(dict(model="ds41", backend="vllm_ascend", mode="direct"))

    def test_isolate_source_and_reject_mismatched_python_module(self):
        with (TemporaryDirectory() as tmp, patch.object(sources, "_ROOT", Path(tmp)),
              patch.dict(os.environ, {"TPOT41_ROOT": ""})):
            with self.assertRaisesRegex(RuntimeError, "submodule"):
                sources.source_root("batch")
            for mode, name, file in (("single", "tpot41", "index_options.py"),
                                     ("batch", "tpot41-batch", "megamla.py")):
                engine = Path(tmp) / name / "engine"
                engine.mkdir(parents=True)
                (engine / "__init__.py").touch()
                (engine / file).touch()
                self.assertEqual(sources.source_root(mode), engine.parent.resolve())
            with patch.dict(sys.modules, {"engine": NS(__file__=str(engine / "__init__.py"), TPOTEngine=42)}):
                self.assertEqual(sources.engine_class("batch"), 42)
                with self.assertRaisesRegex(RuntimeError, "fresh ranks"):
                    sources.engine_class("single")
            with patch.dict(os.environ, {"TPOT41_ROOT": str(engine.parent)}):
                with self.assertRaisesRegex(RuntimeError, "incompatible"):
                    sources.source_root("single")

    def test_historical_baseline_and_opt_out(self):
        self.assertNotIn("TPOT41_INDEX_HISTORY", flags("four"))
        baseline = baseline_env("four")
        with patch.dict(os.environ, {"TPOT41_INDEX_KEYS": "shared", "TPOT41_INDEX_HISTORY": "all"}):
            with _index_controls(False):
                for k in ("TPOT41_INDEX_KEYS", "TPOT41_INDEX_HISTORY"):
                    self.assertEqual(os.environ[k], "off")
                    self.assertEqual(baseline[k], "off")
            self.assertEqual(os.environ["TPOT41_INDEX_KEYS"], "shared")
            with _index_controls(True):
                self.assertEqual(os.environ["TPOT41_INDEX_HISTORY"], "all")

    def test_public_single_lifecycle_and_stats(self):
        import torch.distributed as dist

        engine = Mock(world=8, start_pos=1024, stop_pos=526840)
        engine.tokenizer.get_vocab_size.return_value = 32
        engine.generate_stream.return_value = [
            ([1], False, None),
            ([2, 3], True, dict(rounds=1, round_ms=3.4, tpot_ms=1.7)),
        ]
        with (patch.object(dist, "is_initialized", return_value=True),
              patch.object(dist, "get_backend", return_value="hccl"),
              patch.object(dist, "get_world_size", return_value=8),
              patch.object(sources, "engine_class") as source):
            source.return_value.return_value = engine
            worker = create(dict(model="ds41", backend="tpot41", model_dir="fake"))
            source.assert_called_once_with("single")
            source.return_value.assert_called_once_with("fake", max_seq_len=526848)
            try:
                result = worker.infer(dict(token_ids=[1, 2], max_new_tokens=3))
                self.assertEqual((result["backend"], result["mode"]), ("tpot41", "single"))
                self.assertEqual(result["stats"]["itl_ms"], 3.4)
                self.assertEqual(result["stats"]["tpot_ms"], 1.7)
            finally:
                worker.close()
            engine.close.assert_called_once()

    def test_upstream_requires_separate_unmodified_tree(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "explicit TPOT41_ROOT"):
                sources.source_root("upstream")
            root = Path(tmp)
            os.environ["TPOT41_ROOT"] = tmp
            (root / "engine").mkdir()
            for file in ("__init__.py", "ops_fused.py"):
                (root / "engine" / file).touch()
            self.assertEqual(sources.source_root("upstream"), root.resolve())
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                sources.source_root("single")
            (root / "engine/index_options.py").touch()
            with self.assertRaisesRegex(RuntimeError, "optimized source"):
                sources.source_root("upstream")
            with self.assertRaisesRegex(ValueError, "only for single"):
                create(dict(model="ds41",backend="tpot41",mode="batch",tpot41_source="upstream"))

    def test_fixed_replay_requires_checked_prefix_and_capacity(self):
        from hybridinfer.backends.tpot41.ascend950.single import TPOT41Backend
        from hybridinfer.backends.tpot41.ascend950 import replay
        engine = NS(world=8, start_pos=1024, stop_pos=526840)
        worker = TPOT41Backend(engine)
        req = dict(token_ids=[1]*128, fixed_replay=True, max_new_tokens=1024)
        with self.assertRaisesRegex(ValueError, "installed prefix"):
            worker.infer(req)
        worker.prefix = NS(pos=526000)
        with self.assertRaisesRegex(ValueError, "exceed"):
            worker.infer(req)
        worker.prefix = NS(pos=525184)
        with patch.object(replay, "request", return_value=([2]*1024, {"itl_ms": 3.0})) as call:
            self.assertEqual(worker.infer(req)["stats"]["itl_ms"], 3.0)
            call.assert_called_once_with(engine,worker.prefix,req["token_ids"],1024)

    def test_batch_capability_and_length_gates(self):
        engine = NS(normal_attn=NS(lib=NS(ag_run_normal_overlap=True)),
                    target_moe=NS(lib=NS(project_ffn_tp8_dual=True)),
                    indexed_attn=NS(lib=NS(ds41_local_allow_rows=lambda: 2,
                                           ds41_index_select_workers=lambda: 30)))
        modes = ("v11", "v14", "v19")
        self.assertEqual(batch_defaults(engine, True, True), (modes, "flow_wire", "v19"))
        self.assertEqual(batch_defaults(engine, True, False), (modes, "stock", "v11"))
        self.assertEqual(batch_defaults(engine, False, True), ((), "stock", "v11"))
        for length, expected in ((6144,"v14"), (65535,"tp8"), (65536,"v19"),
                                 (524288,"v19"), (524289,"v11")):
            self.assertEqual(single_plan(length, modes), expected)
        self.assertEqual(index_modes([6144, 65536, 524288, 524289], "v19"),
                         ("v13", "v19", "v19", "v11"))
        engine.indexed_attn.lib.ds41_index_select_workers = lambda: 10
        del engine.normal_attn.lib.ag_run_normal_overlap
        self.assertEqual(batch_defaults(engine, True, True), (("v11","v14"), "stock", "v11"))
