"""Exercise the public CPU route with no accelerator, model checkout or remote files."""

import json
import subprocess
import sys
import unittest

import torch

from hybridinfer import (
    ContinuousBatcher,
    Engine,
    EngineConfig,
    available_backends,
    available_hardware,
    create,
)
from hybridinfer.adapter import create as legacy


def cpu(**kw):
    return create(dict(model="local", backend="cpu", **kw))


class CpuBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_explicit_selection(self):
        self.assertIn(("local", "cpu"), available_backends())
        self.assertEqual(available_hardware("local", "cpu"), ("cpu",))
        for kwargs in (
            dict(hardware="ascend950"),
            dict(device="npu:0"),
            dict(device="cuda"),
            dict(mode="single"),
            dict(graph=True),
            dict(packed_decode=1),
        ):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                cpu(**kwargs)
        with self.assertRaises(ValueError):
            create(dict(model="ds41", backend="cpu"))
        with self.assertRaises(ValueError):
            create(dict(model="ds41", backend="tpot41", hardware="cpu"))

    def test_isolated_imports(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
import sys
import torch
torch.set_num_threads(1)
from hybridinfer import create
w=create(dict(model='local',backend='cpu',hardware='cpu'))
assert len(w.infer(dict(token_ids=[1],max_new_tokens=1024))['token_ids'])==1024
w.close()
assert not any(n in sys.modules for n in ('torch_npu','vllm','engine','hybridinfer.backends.tpot41.ascend950'))
""",
            ],
            check=True,
        )

    def test_batch_matches_old_engine_and_restarts(self):
        cfg = dict(seed=91, prefill_chunk=16, max_batch_size=4)
        engine = Engine(EngineConfig(**cfg))
        worker = cpu(**cfg, packed_decode=True)
        self.addCleanup(worker.close)
        self.addCleanup(engine.close)
        prompts = [[3] * 72 + [5] * (j + 1) for j in range(4)]
        worker.prime([3] * 72)
        reference = []
        for prompt in prompts:
            engine.prefill([prompt])
            reference.append(engine.decode(1024)[0])
        request = dict(token_ids=prompts, max_new_tokens=1024)
        result = worker.infer(request)
        self.assertEqual(result["cache_hits"], [72] * 4)
        self.assertEqual(result["token_ids"], reference)
        self.assertEqual(result["stats"]["source"], "cpu_wall")
        self.assertEqual(result["stats"]["decode_rounds"], 1023)
        self.assertGreater(result["stats"]["ttft_ms"], 0)
        self.assertEqual(result["stats"]["itl_ms"], result["stats"]["tpot_ms"])
        self.assertEqual(worker.active_ids, ())
        self.assertTrue(worker.health())
        snapshot = json.loads(json.dumps(worker.export_state()))
        previous = legacy(cfg)
        self.addCleanup(previous.close)
        previous.import_state(snapshot)
        response = previous.infer(dict(token_ids=prompts[2], max_new_tokens=1024))
        self.assertEqual(set(response), {"token_ids", "prefix_hits"})
        self.assertEqual(response["prefix_hits"], len(prompts[2]))
        self.assertEqual(response["token_ids"], reference[2])
        self.assertEqual(worker.infer(request)["cache_hits"], list(map(len, prompts)))

    def test_real_worker_supplies_shape_without_leaking_wall_time(self):
        from hybridinfer.backends.cpu.simulate import simulate, simulate_result

        worker = cpu(packed_decode=True)
        self.addCleanup(worker.close)
        prompts = [[1] * 6144, [2] * 16384]
        for prompt in prompts:
            worker.prime(prompt[:-128])
        answer = worker.infer({"token_ids": prompts, "max_new_tokens": 1024})
        self.assertEqual(answer["cache_hits"], [6016, 16256])
        expected = simulate([6144, 16384], profile="batch", plan="tuned")
        self.assertEqual(simulate_result(answer, plan="tuned"), expected)
        answer["stats"]["tpot_ms"] = 1e6
        self.assertEqual(simulate_result(answer, plan="tuned"), expected)
        self.assertEqual(expected["shape"], "unseen_mixed")
        self.assertIn("unvalidated_mix_mean_length", expected["notes"])
        self.assertEqual([e["slot"] for e in expected["prefill"]], [1, 0])

    def test_reject_before_writing_or_evicting(self):
        w = cpu(max_seq_len=1040, prefix_capacity=1)
        w.prime([1])
        before = w.export_state()
        for ids in ([], [True], [[1], [256]], [[1], [2] * 18], [[1], []], [[1], 2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                w.infer(dict(token_ids=ids, max_new_tokens=1024))
            self.assertEqual(before, w.export_state())
        answer = w.infer(dict(token_ids=[1, 2], max_new_tokens=1024))
        self.assertEqual(answer["prefix_hits"], 1)
        self.assertEqual(answer["cache_hits"], [1])
        w.admit([[1]], ["live"])
        with self.assertRaises(RuntimeError):
            w.infer(dict(token_ids=[2]))
        self.assertEqual(w.active_ids, ("live",))
        w.close()
        self.assertFalse(w.health())
        with self.assertRaises(RuntimeError):
            w.infer(dict(token_ids=[1]))

    def test_chunked_pending_cancel_and_hot_restart(self):
        a, b = cpu(prefill_chunk=8), cpu(prefill_chunk=8, packed_decode=True)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        q = ContinuousBatcher(a, chunked_prefill=True)
        q.submit("A", [3], 1024)
        q.submit("B", [5] * 24, 1024)
        q.submit("C", [8], 1024)
        self.assertEqual([e.request_id for e in q.tick()], ["A"])
        self.assertTrue(q.cancel("C"))
        state = json.loads(json.dumps(q.export_state()))
        restored = ContinuousBatcher(b, chunked_prefill=True)
        restored.import_state(state)
        while q.busy:
            self.assertEqual(q.tick(), restored.tick())
        self.assertFalse(restored.busy)
        self.assertTrue(a.health() and b.health())
