"""Host tests for real-cache admission, packet gates and request boundaries."""
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hybridinfer.ds41 import BASE, CAPACITY, PrefixKV, validate
from hybridinfer.ds41_multi_bench import flags, prompts_for
from hybridinfer.ds41_runtime import DeepSeekBatch, controls, single_plan


def engine():
    def layer(i, ratio):
        return NS(attn=NS(layer=i, produce=True, r=ratio, keys=torch.zeros(1, 2048, 2),
                          kv=torch.zeros(1, 2048, 3), tail=None))
    model = NS(position=BASE, layers=[layer(2, 2), layer(20, 1)], shared={},
               hash=NS(history=torch.zeros(3), position=BASE))
    draft = NS(stages=[NS(ring=torch.zeros(8)) for i in range(3)], position=BASE)
    journal = NS(cap=2048, rings=torch.zeros(2, 8))

    def prefill(ids, *, start_pos):
        end = start_pos + ids.size(1)
        for l in model.layers:
            a = l.attn
            for key in (a.keys, a.kv):
                key[:, start_pos//a.r:end//a.r] = ids[0, -1]
        draft.position = model.position = model.hash.position = end
        draft.stages[1].ring.fill_(end)
        journal.rings.fill_(end)
        model.hash.history.fill_(end)
        return ids[:, -1:] + 1

    return NS(model=model, journal=journal, draft=draft, cfg=NS(vocab_size=128),
              _restore_base_1024=lambda: setattr(model, "position", BASE), device="cpu",
              rank=0, stop_pos=2040, _prefill_tokens=prefill)


class TestPrefix(unittest.TestCase):
    def test_single_plan(self):
        self.assertEqual([single_plan(k * 1024) for k in (6, 16, 64, 128, 256, 512)],
                         ["tp8", "tp8", "rows", "reindex", "rows", "rows"])

    def test_admission_and_suffix_rollback(self):
        e = engine()
        c = PrefixKV(e, "checkpoint")
        ids = [1, 2, 3, 4]
        with self.assertRaises(ValueError):
            c.extend(ids[:-1])
        self.assertEqual(0, c.extend(ids))
        ids[-1] = 32
        self.assertFalse(c.match(ids))
        anchor, hit = c.admit([1, 2, 3, 4, 5, 6])
        self.assertEqual((7, 4), (anchor.item(), hit))
        e.model.layers[0].attn.tail = torch.ones(2)
        anchor, hit = c.admit([1, 2, 3, 4])
        self.assertEqual((5, 4), (anchor.item(), hit))
        self.assertIsNone(e.model.layers[0].attn.tail)
        self.assertEqual(e.model.position, BASE+4)
        self.assertEqual(e.draft.stages[1].ring[0], BASE+4)
        self.assertEqual(c.extend([1, 2, 3, 4, 7, 8]), 4)
        self.assertEqual(c.admit([1, 2, 8, 8])[1], 0)
        self.assertFalse(c.tokens)

    @patch("hybridinfer.ds41.sync", lambda: None)
    def test_disk_identity_rank_and_occupied_rows(self):
        c = PrefixKV(engine(), "v1")
        ids = [9, 2, 4, 5]
        c.extend(ids)
        with TemporaryDirectory() as d:
            c.store(d)
            e = engine()
            test = PrefixKV(e, "v2")
            with self.assertRaises(ValueError):
                test.load(d, ids)
            test.identity = "v1"
            with self.assertRaises(ValueError):
                test.load(d, [9, 2, 4, 6])
            test.load(d, ids)
            self.assertEqual(test.admit(ids)[0].item(), 6)
            self.assertEqual(e.model.layers[0].attn.kv[0, 513, 0], 5)
            self.assertEqual(e.model.layers[0].attn.kv[0, 514, 0], 0)
            self.assertEqual(e.model.hash.history[0], BASE+4)

    def test_no_silent_truncation(self):
        ids = [0] * 524288
        validate(ids, 2, CAPACITY, 169*6)
        for bad, extra in ((ids, 170*6), ([False], 0), ([-1], 0), ([2], 0), ([], 0)):
            with self.assertRaises(ValueError):
                validate(bad, 2, CAPACITY, extra)

    def test_replacing_bank_invalidates_prepared_request(self):
        worker = DeepSeekBatch.__new__(DeepSeekBatch)
        worker.engine = e = engine()
        worker._check = lambda: None
        worker.lanes = [e]
        worker.starts = []
        worker.cache = PrefixKV(e, "checkpoint")
        worker.batch_mode = "tp8"
        worker.graphs = {(1, "tp8"): object()}
        worker.cache.extend([1, 2])
        self.assertEqual(worker.prepare([[1, 2, 3, 4]]), [2])
        worker.cache.extend([1, 2, 7, 8])
        with self.assertRaisesRegex(RuntimeError, "bank changed"):
            worker.reset()

    def test_pattern(self):
        tok = NS(encode=lambda s, **kw: NS(ids=list(map(ord, s.split()))))
        ids = [17] + list(map(ord, "ABCD")) * 1600 + [12, 13]
        prompts = prompts_for(NS(tokenizer=tok), ids, 8)
        self.assertEqual(len({tuple(x) for x in prompts}), 8)
        for p in prompts:
            self.assertEqual((len(p), p[:-128], p[-2:]), (len(ids), ids[:-128], [12, 13]))

    def test_packet_gate_and_ragged_eos(self):
        ref = np.zeros((2, 2, 10), dtype="<i8")
        c = ref.view("<i4")
        c[0, :, :3] = [[1030, 2, 1], [1029, 1, 0]]
        c[1, :, :3] = [[1032, 2, 1], [1031, 2, 1]]
        ref[0, :, 4:6] = [[10, 99], [11, 33]]
        ref[1, :, 4:6] = [[42, 13], [12, 13]]
        self.assertEqual(controls(ref)[0, 0, 0], 1030)
        self.assertFalse(flags(ref, ref, 1028).any())
        bad = ref.copy()
        bad[0, 1, 9] += 1
        self.assertEqual(flags(bad, ref, 1028).sum(), 1)
        self.assertTrue(flags(bad, bad, 1029).all())
        worker = DeepSeekBatch.__new__(DeepSeekBatch)
        worker.engine = engine()
        worker.engine.eos_id = 99
        worker.engine.reducer = NS(check=lambda: None)
        worker._check = lambda: None
        worker.prepare = lambda ids: [0, 0]
        worker.reset = lambda **kw: NS(enqueue=lambda j: None, read=lambda j: ref[j])
        worker.starts = [(1028, torch.tensor(i), None, None) for i in (5, 6)]
        response = worker.infer(dict(token_ids=[[1]*4, [2]*4], max_new_tokens=4))
        self.assertEqual(response["token_ids"], [[5, 10], [6, 11, 12, 13]])
        self.assertEqual(response["rounds"], 2)
