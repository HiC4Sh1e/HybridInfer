"""Exercise the controller without any device, installed vLLM or real checkpoint."""
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmarks import prepare_vllm_ds41 as prepare
from hybridinfer import available_backends, create
from hybridinfer.backends.vllm_ascend.ascend950 import compat, engine


def packet(ids, *, rid="hybrid-0", reason=None, cache=None, spec=None):
    seq = NS(token_ids=ids, finish_reason=reason, spec_decode_metrics=spec)
    return [NS(request_id=rid, outputs=[seq], num_cached_tokens=cache, finished=reason is not None)]


def core():
    e = Mock()
    e.vllm_config = NS(device_config=NS(device_type="npu"), parallel_config=NS(tensor_parallel_size=8),
                       scheduler_config=NS(max_num_seqs=1),
                       engram_config=NS(cpu_offload=False),
                       compilation_config=NS(cudagraph_mode=NS(decode_mode=lambda: "FULL")),
                       additional_config=dict(decode_backend="latency_specialized"),
                       speculative_config=NS(method="dspark", num_speculative_tokens=5))
    e.has_unfinished_requests.return_value = True
    return e


class Controller(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.text = dict(vocab_size=129280, hidden_size=5120, num_hidden_layers=40,
                         candidate_source_layer_id=20, num_nextn_predict_layers=3,
                         max_position_embeddings=1048576)
        self.save()
        self.config = dict(model="ds41", backend="vllm-ascend", mode="engine", model_dir=temp.name)

    def save(self):
        data = dict(architectures=["DeepseekV41ForCausalLM"], text_config=self.text,
                    quantization_config=dict(quant_method="fp8"))
        (self.path / "config.json").write_text(json.dumps(data), encoding="utf-8")

    def launch(self, e, **kw):
        llm = Mock()
        llm.from_engine_args.return_value = e
        modules = {
            "vllm": NS(__version__="0.35.0+empty"),
            "vllm.config.compilation": NS(CUDAGraphMode=NS(FULL_DECODE_ONLY="decode", FULL="FULL"),
                                          CompilationConfig=NS),
            "vllm.engine.arg_utils": NS(EngineArgs=NS),
            "vllm.inputs": NS(tokens_input=lambda ids, **kw: dict(type="token", prompt_token_ids=ids, **kw)),
            "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta"), SamplingParams=NS),
            "vllm.v1.engine.llm_engine": NS(LLMEngine=llm),
        }
        with patch.dict(sys.modules, modules), patch.object(engine, "installed", return_value=dict(profile="track_f")), \
                patch.dict(os.environ, {}, clear=True), patch("torch.distributed.is_initialized", return_value=False):
            worker = create(dict(self.config, **kw))
        self.addCleanup(worker.close)
        self.args = llm.from_engine_args.call_args.args[0]
        self.assertTrue(llm.from_engine_args.call_args.kwargs["enable_multiprocessing"])
        return worker

    def test_isolated_cache_namespace_preserves_prompt_and_never_resets(self):
        e = core()
        w = self.launch(e, enable_prefix_caching=True)
        e.step.side_effect = [packet([4], reason="length"), packet([4], rid="hybrid-1", reason="length")]
        request = dict(token_ids=[5, 7], max_new_tokens=1)
        w.infer(request)
        w.infer(dict(request, cache_salt="distinct"))
        first, second = (call.args[1] for call in e.add_request.call_args_list)
        self.assertNotIn("cache_salt", first)
        self.assertEqual(second, dict(first, cache_salt="distinct"))
        e.reset_prefix_cache.assert_not_called()
        for bad in (False, "", 1):
            with self.assertRaisesRegex(ValueError, "cache_salt"):
                w.infer(dict(request, cache_salt=bad))
        with self.assertRaisesRegex(ValueError, "cache_salt"):
            self.launch(core()).infer(dict(request, cache_salt="disabled"))

    def test_profile_and_delivery(self):
        self.assertIn(("ds41", "vllm-ascend"), available_backends())
        e = core()
        w = self.launch(e, enable_prefix_caching=True, prefill_chunk=2048)
        self.assertEqual(self.args.tensor_parallel_size, 8)
        self.assertEqual(self.args.max_num_seqs, 1)
        self.assertEqual(self.args.max_num_batched_tokens, 2048)
        self.assertEqual(self.args.additional_config, dict(decode_backend="latency_specialized"))
        self.assertEqual(self.args.speculative_config, dict(method="dspark", num_speculative_tokens=5))
        self.assertFalse(self.args.trust_remote_code)
        self.assertEqual(self.args.engram_config, {"cpu_offload": False})
        self.assertEqual(self.args.compilation_config.decode_cudagraph_capture_request_sizes, [1])
        self.assertEqual(self.args.compilation_config.cudagraph_mode, "decode")
        spec = Mock()
        spec.to_dict.return_value = {"draft_acceptance_rate": .6}
        e.step.side_effect = [[], packet([4], cache=1), packet([5, 6, 7, 8], reason="length", spec=spec)]
        with patch.object(engine.time, "perf_counter_ns", side_effect=[0, 1000000, 7000000, 15000000]):
            r = w.infer(dict(token_ids=[2, 3], max_new_tokens=5, ignore_eos=True))
        self.assertEqual(r["token_ids"], [4, 5, 6, 7, 8])
        self.assertEqual(r["cache_hits"], [1])
        stats = r["stats"]
        self.assertEqual((stats["ttft_ms"], stats["tpot_ms"], stats["itl_samples"]), (7, 2, 4))
        self.assertEqual((stats["itl_p50_ms"], stats["itl_p95_ms"], stats["itl_p99_ms"]), (0, 8, 8))
        self.assertEqual(stats["speculative_decoding"]["draft_acceptance_rate"], .6)
        rid, prompt, sampling = e.add_request.call_args.args
        self.assertEqual((rid, prompt["prompt_token_ids"]), ("hybrid-0", [2, 3]))
        self.assertTrue(sampling.ignore_eos)
        self.assertEqual(sampling.output_kind, "delta")
        self.assertFalse(sampling.detokenize)
        self.assertFalse(hasattr(w, "export_state"))
        w.reset_prefix_cache()
        e.reset_prefix_cache.assert_called_once()
        w.close()
        w.close()
        e.engine_core.shutdown.assert_called_once()
        self.assertFalse(w.health())
        with self.assertRaises(RuntimeError):
            w.infer({"token_ids": [1]})

    def test_one_token_stop_and_unknown_measurements(self):
        e = core()
        w = self.launch(e)
        e.step.return_value = packet([0], reason="stop")
        r = w.infer(dict(token_ids=[[129279]], max_new_tokens=5))
        self.assertEqual(r["token_ids"], [[0]])
        self.assertEqual(r["cache_hits"], [None])
        for k in ("tpot_ms", "itl_p95_ms", "speculative_decoding"):
            self.assertIsNone(r["stats"][k])
        self.assertEqual(r["stats"]["itl_samples"], 0)

    def test_rejects_unsafe_or_invalid_inputs_before_queueing(self):
        e = core()
        w = self.launch(e, max_seq_len=128)
        for ids in (None, [], [True], [129280], [-1], [1, [2]], [[1], [2]], [[]], [2]*100):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                w.infer(dict(token_ids=ids))
        for cfg in (dict(prefix_ids=[]), dict(suffix_ids=[]), dict(max_new_tokens=0),
                    dict(max_new_tokens=True), dict(ignore_eos=1), dict(plan="tp8")):
            with self.assertRaises(ValueError):
                w.infer(dict(token_ids=[1], **cfg))
        with w._lock, self.assertRaisesRegex(RuntimeError, "active"):
            w.infer(dict(token_ids=[1]))
        e.add_request.assert_not_called()

    def test_bad_launch(self):
        offload = core()
        offload.vllm_config.engram_config.cpu_offload = True
        with self.assertRaisesRegex(RuntimeError, "retain"):
            self.launch(offload)
        offload.engine_core.shutdown.assert_called_once()
        e = core()
        e.vllm_config.speculative_config.num_speculative_tokens = 4
        with self.assertRaisesRegex(RuntimeError, "retain"):
            self.launch(e)
        e.engine_core.shutdown.assert_called_once()
        with patch.dict(os.environ, {"LOCAL_RANK": "0"}), self.assertRaisesRegex(RuntimeError, "controller"):
            create(self.config)
        for kw in (dict(max_slots=8), dict(max_seq_len=1048577), dict(prefill_chunk=123),
                   dict(enable_prefix_caching=1), dict(batch_prefill="parallel"),
                   dict(tensor_parallel_size=1), dict(gpu_memory_utilization=1.1)):
            with self.subTest(cfg=kw), self.assertRaises(ValueError):
                create(dict(self.config, **kw))
        self.text["candidate_source_layer_id"] = 13
        self.save()
        with self.assertRaisesRegex(ValueError, "FP8"):
            create(self.config)

    def test_abort_and_retry(self):
        e = core()
        w = self.launch(e)
        e.has_unfinished_requests.side_effect = [True, False, True]
        e.step.side_effect = [RuntimeError("device test"), packet([6], rid="hybrid-1", reason="stop")]
        with self.assertRaisesRegex(RuntimeError, "device test"):
            w.infer(dict(token_ids=[1]))
        e.abort_request.assert_called_once_with(["hybrid-0"])
        self.assertEqual(w.infer(dict(token_ids=[1]))["token_ids"], [6])

    def test_protocol_failure_and_failed_abort(self):
        for response in (packet([1], rid="other"), packet([1], reason="abort"),
                         packet([2], reason="length"), packet([1, 2, 3], reason="length")):
            e = core()
            e.step.return_value = response
            e.abort_request.side_effect = RuntimeError("abort failed")
            w = self.launch(e)
            with self.assertRaises(RuntimeError):
                w.infer(dict(token_ids=[2], max_new_tokens=2))
            self.assertFalse(w.health())

    def test_optional_stack_is_checked_lazily(self):
        with patch.object(compat, "find_spec", return_value=None), \
                self.assertRaisesRegex(RuntimeError, "missing vllm_ascend"):
            compat.installed()


class KernelContract(unittest.TestCase):
    def test_matching_abi_is_insufficient(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        low = root / "models/deepseek_v41/low_latency"
        low.mkdir(parents=True)
        for name in ("__init__", "attention", "engram", "executor", "fused_layer", "moe", "runtime", "spec_decode"):
            (low / (name + ".py")).touch()
        for name in ("distributed/ubmem_comm.py", "distributed/device_communicators/npu_communicator.py",
                     "worker/v2/decode_specialization.py"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).touch()
        (low / "fused_layer.py").write_text(
            "from dsv41_kernels.fused_layer import build_fused_group_descriptor, launch_fused_decode_group\n"
            "build_fused_group_descriptor([])\nlaunch_fused_decode_group(None, consumer_context=None)\n")
        (low / "attention.py").write_text(
            "from dsv41_kernels.attention.qli_cp8 import run_qli_cp8_for_layer\n")
        (root / "abi.py").write_text('ABI_VERSION = "1.0"\n')
        (root / "fused_layer").mkdir()
        (root / "fused_layer/__init__.py").write_text(
            '_EXPORTS={"build_fused_group_descriptor":"impl","launch_fused_decode_group":"impl"}\n')
        impl = root / "fused_layer/impl.py"
        impl.write_text("def build_fused_group_descriptor(x): pass\ndef launch_fused_decode_group(x): pass\n")
        report = compat.audit(root, root)
        self.assertFalse(report["compatible"])
        self.assertEqual(set(report["missing"]), {"dsv41_kernels.attention.qli_cp8.run_qli_cp8_for_layer",
                                                 "launch_fused_decode_group.consumer_context"})
        (root / "attention").mkdir()
        (root / "attention/qli_cp8.py").write_text("def run_qli_cp8_for_layer(): pass\n")
        impl.write_text(impl.read_text().replace("launch_fused_decode_group(x)",
                                                "launch_fused_decode_group(x, *, consumer_context)"))
        source = root / "attention/source_cache.py"
        source.write_text("reindex_specs = all_specs[3:]\n")
        (root / "_internal").mkdir()
        loader = root / "_internal/ascendc.py"
        loader.write_text('dtypes = {"ui32": torch.int32}\n')
        report = compat.audit(root, root)
        self.assertFalse(report["compatible"])
        self.assertIn("C2 reindex", report["missing"][0])
        self.assertIn("ui32", report["missing"][1])
        source.write_text("reindex_specs = all_specs[3:14]\n")
        self.assertEqual(compat.audit(root, root)["missing"], ["AscendC ui32 -> torch.uint32"])
        loader.write_text('dtypes = {"ui32": torch.uint32}\n')
        self.assertTrue(compat.audit(root, root)["compatible"])

    def test_resident_facade_is_not_the_worker_v2_adapter(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            low = root / "models/deepseek_v41/low_latency"
            low.mkdir(parents=True)
            (low / "ops.py").touch()
            (low / "resident.py").touch()
            (root / "abi.py").write_text('ABI_VERSION = "1.0"\n')
            report = compat.audit(root, root)
            self.assertEqual(report["profile"], "resident_bs1")
            self.assertFalse(report["compatible"])
            self.assertIn("Worker V2", report["missing"][0])

    def test_default_sources_and_legacy_cli(self):
        args = prepare.parse_args(["new-va", "--kernel-dest", "new-dk", "--direct-graphs"])
        self.assertEqual(args.profile, "pinned")
        self.assertEqual(args.plugin.name, "vllm-ascend")
        self.assertEqual(args.kernels.name, "ascend-dsv41-kernels")
        self.assertEqual(args.dest, Path("new-va"))
        self.assertTrue(args.direct_graphs)
        old = prepare.parse_args(["va", "dk", "out"])
        self.assertEqual((old.profile, old.plugin, old.kernels), ("track_f", Path("va"), Path("dk")))
        self.assertEqual(prepare.parse_args(["out", "--profile", "qli_cp8"]).profile, "qli_cp8")

    def test_reject_unpatched_legacy_cp8_and_mismatched_pin_before_worktree(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "kernel-dest"):
                prepare.prepare(base, base, base / "out", "qli_cp8")
            with patch.object(prepare, "git", return_value="outdated") as git, self.assertRaisesRegex(
                    ValueError, "submodule pins"):
                prepare.prepare(base, base, base.parent / (base.name + "-out"), "pinned")
            git.assert_called_once_with(base.resolve(), "rev-parse", "HEAD")

    def test_pinned_gitlinks_and_source_contract(self):
        args = prepare.parse_args(["out"])
        if not (prepare.ROOT / ".git").exists():
            self.skipTest("source archive without Git metadata")
        for repo, revision in ((args.plugin, prepare.PLUGIN), (args.kernels, prepare.KERNELS["pinned"])):
            path = repo.relative_to(prepare.ROOT).as_posix()
            self.assertEqual(prepare.git(prepare.ROOT, "rev-parse", ":" + path), revision)
        if not all((path / ".git").exists() for path in (args.plugin, args.kernels)):
            self.skipTest("optional vLLM-Ascend submodules are not initialized")
        report = compat.audit(args.plugin / "vllm_ascend", args.kernels / "src/dsv41_kernels")
        self.assertTrue(report["compatible"], report["missing"])
        self.assertEqual((report["profile"], report["imports"]), ("qli_cp8", 75))
