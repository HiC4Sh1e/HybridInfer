"""Lightweight adapter tests. The optional graph test needs an allocated NPU."""
import os
import unittest

import torch

from hybridinfer import Engine, EngineConfig
from hybridinfer.hardware.ascend950 import DecodeGraphs, enable_graph
from hybridinfer.backends.tpot41.ascend950.single import TPOT41Backend


class FakeRuntime:
    world = 8
    start_pos = 1024
    stop_pos = 1300
    closed = 0

    def generate_stream(self, ids, max_new_tokens):
        yield [ids[0]], False, None
        yield [1] * (max_new_tokens - 1), True, {"count": max_new_tokens}

    def close(self):
        self.closed += 1


class BackendTests(unittest.TestCase):
    def test_external_stream(self):
        runtime = FakeRuntime()
        backend = TPOT41Backend(runtime)
        reply = backend.infer({"token_ids": [0, 42], "max_new_tokens": 3})
        self.assertEqual([0, 1, 1], reply["token_ids"])
        self.assertEqual(3, reply["stats"]["count"])
        for ids in ([], [[1]], [False], [-1], [1] * 250):
            with self.assertRaises(ValueError):
                backend.infer({"token_ids": ids})
        backend.close()
        backend.close()
        self.assertEqual(1, runtime.closed)
        self.assertFalse(backend.health())
        with self.assertRaises(RuntimeError):
            backend.infer({"token_ids": [2]})
        runtime.world = 1
        with self.assertRaises(ValueError):
            TPOT41Backend(runtime)

    def test_graph_requires_ascend(self):
        with self.assertRaises(ValueError):
            DecodeGraphs(lambda: None, max_graphs=0)
        graph = DecodeGraphs(lambda: None)
        x = torch.tensor([1])
        with self.assertRaisesRegex(ValueError, "NPU"):
            graph(x, x, x)
        self.assertEqual((graph.captures, graph.replays), (0, 0))

    @unittest.skipUnless(os.getenv("HYBRIDINFER_TEST_NPU"), "requires an allocated NPU")
    def test_graph_output_and_snapshot(self):
        engine = Engine(EngineConfig(device=os.environ["HYBRIDINFER_TEST_NPU"]))
        self.addCleanup(engine.close)
        engine.prime([5, 4, 3])
        engine.prefill([[5, 4, 3], [5, 4, 3, 2]])
        before = engine.export_state()
        reference = engine.decode(20)
        engine.import_state(before)
        graph = enable_graph(engine)
        self.assertIs(enable_graph(engine), graph)
        self.assertEqual(reference, engine.decode(20))
        self.assertEqual((graph.captures, graph.replays), (2, 5))
        self.assertEqual(graph.eager_calls, 0)
        self.assertTrue(engine.health())
