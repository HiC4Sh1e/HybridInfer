import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages
from hybridinfer.backends.vllm_ascend.ascend950.rank import RankTarget

ROUTE = dict(model="ds41", backend="vllm-ascend", mode="direct")


class Cache(TestCase):
    def setUp(self):
        self.zero = Mock()
        self.pages = Pages([Group(4, 6), Group(8, 3), Group(6, 1, True)], 10, 24, "cpu", self.zero)

    def test_cache_complete_warm_pages_excludes_tail_and_resets_ring(self):
        from hybridinfer.models.ds41 import digest
        from hybridinfer.models.ds41_single import DS41Single

        copy = Mock()
        pages = Pages([Group(128, 8), Group(64, 16, reach=128), Group(8,1,True)],
                      32, 1024, "cpu", self.zero, copy_block=copy, max_step=256)
        target = SimpleNamespace(pages=pages, backend="direct", lookback_depth=3, forward=Mock())
        worker = DS41Single(target, 256, ())
        for bad in (None, True, 127, 128, 255, 512):
            with self.assertRaises(ValueError):
                worker.pin_pages([1]*384, bad)
        prompt = [1]*256 + [2]*128
        self.assertEqual(worker.pin_pages(prompt, 256), digest(prompt[:256]))
        self.assertEqual(target.forward.call_count, 2)
        self.assertEqual(target.forward.call_args.args[1].tolist(), [2]*128)
        self.assertEqual(pages.prefix, 256)
        self.assertEqual(worker._prefix, [1]*256)
        first, second, ring = pages._snapshot
        self.assertEqual((len(first),len(second),len(ring)), (2,4,0))
        with pages.reserve(400, reuse=True):
            self.assertEqual(pages.tables[0][0,:2].tolist(), list(first))
            self.assertGreater(pages.tables[0][0,2].item(), pages.pinned)
            self.zero.assert_called_with([0,pages.tables[-1].item()])
        copy.assert_not_called()
        worker.unpin()
        self.assertEqual(pages.pinned, 0)

    def test_new_cache_is_published_only_after_successful_cold_request(self):
        from hybridinfer.models.ds41 import digest
        from hybridinfer.models.ds41_single import DS41Single

        pages = Pages([Group(128, 24), Group(128, 24, reach=128), Group(32, 1, True)],
                      64, 3072, "cpu", self.zero, max_step=256)
        fwd = Mock(return_value=[5])
        target = SimpleNamespace(pages=pages, backend="direct", lookback_depth=3, forward=fwd)
        worker = DS41Single(target, 256, ())
        prompt = [2]*1536+[3]*128
        cold = dict(token_ids=prompt, max_new_tokens=2)
        for cut in (True, 1360, 1408, 1664):
            with self.assertRaises(ValueError):
                worker.prime(cold, cut)
        with self.assertRaises(ValueError):
            worker.prime(dict(cold, max_new_tokens=129), 1536)
        self.assertEqual((pages.prefix, pages.pinned), (0,0))
        result, key = worker.prime(cold, 1536)
        self.assertEqual(key, digest([2]*1536))
        self.assertEqual((result["token_ids"], result["cache_hits"]), ([5,5], [0]))
        self.assertEqual(list(map(len, pages._snapshot)), [12,12,0])
        self.assertEqual(pages.prefix, 1536)
        seen = pages._snapshot
        with self.assertRaises(ValueError):
            worker.prime(cold, 1536)
        req = dict(prefix_ids=[key], suffix_ids=[7]*93, max_new_tokens=1)
        self.assertEqual(worker.infer(req)["cache_hits"], [1536])
        self.assertEqual(fwd.call_args.args[3].tolist(), [[2,2,2]])
        self.assertEqual(seen, pages._snapshot)
        worker.unpin()
        fwd.side_effect = RuntimeError("incomplete")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            worker.prime(cold, 1536)
        self.assertEqual((pages.prefix, pages.pinned, pages.live), (0,0,0))
        self.assertIsNone(worker._key)

    def test_metadata_joins_on_success_and_error(self):
        from hybridinfer.backends.vllm_ascend.ascend950.rank import _target_forward
        owner = Mock()
        with _target_forward(None):
            self.assertEqual(owner.mock_calls, [])
        with _target_forward(owner):
            owner.begin_forward.assert_called_once()
            owner.finish.assert_not_called()
        owner.finish.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "forward"), _target_forward(owner):
            raise RuntimeError("forward")
        owner.begin_forward.side_effect = ValueError("prepare")
        with self.assertRaisesRegex(ValueError, "prepare"), _target_forward(owner):
            self.fail("failed setup must not run the model")
        self.assertEqual(owner.finish.call_count, 3)
        for option in ("target_metadata", "full_decode_context"):
            with self.assertRaisesRegex(ValueError, "DSpark"):
                create(dict(ROUTE, **{option: True}))

    def test_group_offsets_and_ring_recycling(self):
        p = self.pages
        with p.reserve(10):
            self.zero.assert_called_once_with([0, 6])
            self.assertEqual([t.tolist()[0] for t in p.tables], [[1, 2, 3, 0, 0, 0], [4, 5, 0], [6]])
            slots = p.slots(torch.arange(3, 10), 3, 7)
            self.assertEqual(slots.stride(), (16, 1))
            self.assertEqual(slots.tolist(), [list(range(7, 14)), list(range(35, 42)), [-1]*7])
            self.assertEqual(p.stats()["free"], 3)
            with self.assertRaises(RuntimeError), p.reserve(1):
                pass
            with self.assertRaises(ValueError):
                p.slots(torch.arange(10, 11), 10, 1)
        self.assertTrue(all(not t.any() for t in p.tables))
        with p.reserve(3):
            self.zero.assert_called_with([0, 3])
        self.assertEqual(p.stats(), dict(reserved_null=1, total=10, active=0, free=9, peak=6))

    def test_admission_is_atomic(self):
        p = self.pages
        with self.assertRaises(MemoryError), p.reserve(24):
            pass
        with self.assertRaises(ValueError), p.reserve(25):
            pass
        self.zero.assert_not_called()
        self.zero.side_effect = RuntimeError("device")
        with self.assertRaises(RuntimeError), p.reserve(4):
            pass
        self.assertEqual(p.live, 0)
        self.assertTrue(all(not t.any() for t in p.tables))


class Target:
    backend = "vllm-ascend"

    def __init__(self):
        self.pages = Pages([Group(4, 12), Group(8, 1, True)], 14, 48, "cpu", Mock())
        self.lookback_depth = 4
        self.log = []
        self.close = Mock()

    def forward(self, phase, ids, positions, history, start, slots, logits):
        self.log.append((phase, ids.tolist(), positions.tolist(), history[0].tolist(), logits))
        assert slots[0].tolist() == [4 + i for i in positions.tolist()]
        assert positions[0] == start
        return (ids[-logits:] + 1).tolist() if logits else []


class Direct(TestCase):
    def setUp(self):
        self.target = Target()
        with patch("hybridinfer.backends.vllm_ascend.ascend950.rank.load_target", return_value=(self.target, 8, [18])):
            self.worker = create(dict(ROUTE, vllm_config=object(), kv_bytes=1024))
        self.addCleanup(self.worker.close)

    def test_chunk_tail_lookback_eos_and_release(self):
        result = self.worker.infer(dict(token_ids=[list(range(14))], max_new_tokens=9))
        self.assertEqual(result["token_ids"], [[14, 15, 16, 17, 18]])
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["stats"]["itl_samples"], 4)
        self.assertIsNone(result["stats"]["speculative_decoding"])
        self.assertEqual(self.target.log[0][3:], ([-1]*4, 0))
        self.assertEqual(self.target.log[1], ("prefill", list(range(8, 14)), list(range(8, 14)), [7, 6, 5, 4], 1))
        self.assertEqual(self.target.log[2], ("decode", [14], [14], [13, 12, 11, 10], 1))
        self.assertEqual(self.worker.kv_stats()["active"], 0)
        self.worker.infer(dict(token_ids=[8], max_new_tokens=1))
        self.assertEqual(self.target.log[-1][3], [-1]*4)

    def test_terminal_verification_and_rollback_boundary(self):
        for count in range(6):
            drafts = [4, 5, 6, 7, 8]
            if count < 5:
                drafts[count] = 0
            probe = self.worker.verify([1, 2], drafts)
            self.assertEqual(probe["first"], 3)
            self.assertEqual(probe["accepted"], count)
            self.assertEqual(probe["verified"], list(range(4, 5+count)))
            self.assertEqual(self.target.log[-1][0], "verify")
            self.assertEqual(self.target.log[-1][3], [2, 1, -1, -1])
            self.assertEqual(self.worker.kv_stats()["active"], 0)

    def test_cannot_load_an_engine_or_start_a_second_request(self):
        with self.assertRaises(ValueError):
            create(dict(ROUTE, model_dir="unused"))
        with patch("torch.distributed.is_initialized", return_value=False), self.assertRaisesRegex(RuntimeError, "HCCL"):
            create(dict(ROUTE, vllm_config=object(), kv_bytes=1024))
        self.assertNotIn("vllm.v1.engine.llm_engine", sys.modules)
        with self.worker._lock, self.assertRaises(RuntimeError):
            self.worker.infer(dict(token_ids=[0]))
        for ids in ([], None, [[1], [2]], [129280], [True]):
            with self.assertRaises(ValueError):
                self.worker.infer(dict(token_ids=ids))
        with self.assertRaises(ValueError):
            self.worker.infer(dict(token_ids=[1]*48, max_new_tokens=1))
        with self.assertRaises(ValueError):
            self.worker.verify([1], [2]*4)
        self.assertEqual(self.target.log, [])
        self.assertTrue(self.worker.health())

    def test_failed_forward_releases_pages_and_poisons_rank(self):
        self.target.forward = Mock(side_effect=RuntimeError("partial"))
        with self.assertRaisesRegex(RuntimeError, "partial"):
            self.worker.infer(dict(token_ids=[9], max_new_tokens=2))
        self.assertEqual(self.target.pages.live, 0)
        self.assertFalse(self.worker.health())
        self.worker.close()
        self.worker.close()
        self.target.close.assert_called_once()

    def test_missing_tp_logits_fails_collectively(self):
        tp = SimpleNamespace(rank_in_group=0, broadcast=Mock(side_effect=lambda ids, src: ids))
        with patch.dict(sys.modules, {"vllm.distributed": SimpleNamespace(get_tp_group=lambda: tp)}):
            with self.assertRaisesRegex(RuntimeError, "logits"):
                RankTarget._greedy(None, 6, "cpu")
        tp.broadcast.assert_called_once()
