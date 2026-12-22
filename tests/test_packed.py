import unittest

import torch

from hybridinfer import ContinuousBatcher, Engine, EngineConfig
from hybridinfer.adapter import create


class PackedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        cfg = EngineConfig(window=7, max_batch_size=3, prefix_capacity=2)
        self.base = Engine(cfg)
        self.fast = Engine(cfg, packed_decode=True)
        self.addCleanup(self.base.close)
        self.addCleanup(self.fast.close)

    def test_mixed_rows_and_reuse(self):
        base, fast = self.base, self.fast
        prompt = list(range(20))
        for engine in (base, fast):
            engine.prime(prompt)
            engine.admit([prompt, prompt], ["a", "b"])
        for count in [3, 1, 2, 8, 1]:
            self.assertEqual(base.decode(count), fast.decode(count))
        self.assertEqual(fast.stats()["packed_reuses"], 4)
        self.assertEqual(fast.stats()["packed_flushes"], 0)
        for engine in (base, fast):
            engine.admit([prompt + [41]], ["c"])
        # Advance just the old rows, then advance the merged batch.
        self.assertEqual(base.decode(4), fast.decode(4))
        self.assertEqual(fast.stats()["packed_flushes"], 1)
        for engine in (base, fast):
            engine.release("a")
            engine.prime([20, 21])
            engine.prime([22, 23])
            engine.admit([[20, 21]], ["a"])
        self.assertEqual(base.decode(19), fast.decode(19))
        self.assertEqual(base.export_state(), fast.export_state())
        self.assertTrue(fast.health())

    def test_restore_pending_and_active(self):
        base, fast = [ContinuousBatcher(e) for e in (self.base, self.fast)]
        for s in (base, fast):
            for i in range(11):
                s.submit(i, [i, 20, 30], max_new_tokens=i+6)
        for _ in range(4):
            self.assertEqual(base.tick(), fast.tick())
        saved = base.export_state()
        fast.tick()
        fast.import_state(saved)
        while base.busy:
            self.assertEqual(base.tick(), fast.tick())
        self.assertFalse(fast.busy)

    def test_cache_survives_reset(self):
        for e in (self.base, self.fast):
            e.admit([[1, 2, 3]], cache_prompts=True)
            e.decode(8)
            e.reset()
            self.assertEqual(e.prefill([[1, 2, 3]]), [3])
        self.assertEqual(self.base.decode(13), self.fast.decode(13))
        with self.assertRaises(ValueError):
            create({"graph": True})
        with self.assertRaises(ValueError):
            create({"packed_decode": "true"})
