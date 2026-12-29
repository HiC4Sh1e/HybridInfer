from contextlib import nullcontext
from types import SimpleNamespace as Namespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hybridinfer.hardware.ascend950 import TensorGraphs
from hybridinfer.backends.vllm_ascend.ascend950.dspark import Draft
from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages
from hybridinfer.backends.vllm_ascend.ascend950.rank import _copy_block
from hybridinfer.models.ds41_single import DS41Single


class SyntheticTarget:
    """Write deliberately incorrect speculative tails and check every visible history."""

    backend, lookback_depth, draft = "cpu", 3, True

    def __init__(self):
        self.kv = torch.full((48, 4), -1)
        self.pages = Pages([Group(4, 32), Group(4, 1, True)], 48, 128, "cpu", Mock(),
                           copy_block=self.clone, max_step=8)
        self.commits = []
        self.accept = iter(())
        self.close = Mock()

    def clone(self, group, source, dest):
        self.kv[dest].copy_(self.kv[source])

    def propose(self, token, pos):
        assert self.pages.committed == pos == token
        keep = next(self.accept)
        return [pos + i + 1 if i < keep else 1000 for i in range(5)]

    def commit_context(self, count):
        self.commits.append((self.pages.committed, count))

    def forward(self, phase, ids, positions, history, start, slots, logits):
        table = self.pages.tables[0][0]
        assert self.kv[table[:(start + 3)//4].long()].flatten()[:start].tolist() == list(range(start))
        assert history.tolist() == [[max(-1, start-k) for k in (1, 2, 3)]]
        self.kv.view(-1)[slots[0]] = ids.long()
        return (ids[-logits:] + 1).tolist() if logits else []


class Speculation(TestCase):
    def setUp(self):
        self.target = SyntheticTarget()
        self.worker = DS41Single(self.target, 8, [20])
        self.addCleanup(self.worker.close)

    def test_reject_each_position_then_full_accept_and_repeat(self):
        w, target = self.worker, self.target
        key = w.pin(list(range(11)))
        self.assertEqual(w.pin(list(range(11))), key)
        pinned = w.kv_stats()["pinned"]
        prefix = target.kv[:pinned+1].clone()
        request = dict(prefix_ids=[key], suffix_ids=[11, 12], max_new_tokens=22, ignore_eos=True)
        for _ in range(2):
            target.accept = iter(range(6))
            target.commits.clear()
            speculative = w.infer(dict(request, dspark=True))
            greedy = w.infer(request)
            self.assertEqual(speculative["token_ids"], greedy["token_ids"])
            self.assertEqual(greedy["token_ids"], list(range(13, 35)))
            self.assertEqual(target.commits, [(14, 1), (16, 2), (19, 3), (23, 4), (28, 5), (34, 6)])
            self.assertTrue(torch.equal(target.kv[:pinned+1], prefix))
            self.assertEqual(speculative["cache_hits"], [11])
            stats = speculative["stats"]
            self.assertEqual((stats["delivery_count"], stats["itl_samples"]), (7, 21))
            spec = stats["speculative_decoding"]
            self.assertEqual((spec["draft_tokens"], spec["accepted_tokens"], spec["corrections"]), (30, 15, 5))
            self.assertEqual(w.kv_stats()["active"], 0)
        w.unpin()
        self.assertNotIn("pinned", w.kv_stats())
        with self.assertRaisesRegex(ValueError, "stale"):
            w.infer(request)
        self.assertTrue(w.health())

    def test_eos_and_budget_clip_the_last_commit(self):
        for limit, ignore, expected in [(10, False, 3), (3, True, 2), (1, True, 0)]:
            self.target.accept = iter([5])
            self.target.commits.clear()
            result = self.worker.infer(dict(token_ids=list(range(17)), max_new_tokens=limit,
                                            dspark=True, ignore_eos=ignore))
            self.assertEqual(result["token_ids"], list(range(17, 18+expected)))
            self.assertEqual(self.target.commits, [(17+expected, expected)] if expected else [])
            self.assertEqual(result["finish_reason"], "length" if ignore else "stop")

    def test_controlled_rejections_are_not_included_in_normal_draft_counts(self):
        from benchmarks.ds41_compare import check_rollback
        key = self.worker.pin(list(range(11)))
        self.target.accept = iter([5]*18)
        request = dict(prefix_ids=[key], suffix_ids=[11, 12], ignore_eos=True, max_new_tokens=64)
        greedy = self.worker.infer(request)["token_ids"]
        result = check_rollback(self.worker, request, greedy)
        self.assertEqual([r[1] for r in result["rounds"]], list(range(6))*3)
        self.target.accept = iter([5]*11)
        natural = self.worker.infer(dict(request, dspark=True))
        self.assertEqual(natural["token_ids"], greedy)
        self.assertEqual(natural["stats"]["speculative_decoding"]["draft_acceptance_rate"], 1.0)

    def test_short_pinned_prefix_and_exception(self):
        w = self.worker
        key = w.pin([0])
        with self.assertRaises(ValueError):
            w.pin([0, 1])
        self.target.propose = Mock(side_effect=RuntimeError("draft failure"))
        with self.assertRaisesRegex(RuntimeError, "draft failure"):
            w.infer(dict(prefix_ids=[key], suffix_ids=[1], max_new_tokens=2, dspark=True))
        self.assertEqual(self.target.pages.live, 0)
        self.assertFalse(w.health())


class BlockTables(TestCase):
    def test_window_wrap_and_pinned_tail(self):
        copies = Mock()
        p = Pages([Group(8, 128, reach=16), Group(8, 1, True)], 17, 1024, "cpu", Mock(),
                  copy_block=copies, max_step=8)
        with p.reserve(701, pin=True):
            self.assertLessEqual(p.live, 6)
            for start in range(0, 701, 8):
                end = min(701, start+8)
                slots = p.slots(torch.arange(start, end), start, end-start)
                self.assertTrue(slots[1].eq(-1).all())
                self.assertEqual(slots[0].tolist(), [int(p.tables[0][0, i//8])*8+i%8 for i in range(start, end)])
                p.commit(start, end-start)
            previous = p.tables[0].clone()
        with p.reserve(1024, reuse=True):
            self.assertEqual(p.committed, 701)
            self.assertEqual(copies.call_count, 2)
            table = p.tables[0][0]
            self.assertTrue(torch.equal(previous[0, :87], table[:87]))
            self.assertNotEqual(previous[0, 87], table[87])
            for i in range(701, 1019):
                window = table[(i-16)//8:(i+5)//8+1]
                self.assertEqual(window.unique().numel(), window.numel())
            with self.assertRaises(ValueError):
                p.commit(702, 1)
        p.unpin()
        self.assertEqual(p.stats()["free"], 16)

    def test_grouped_component_copy_and_budget(self):
        cache = Namespace(kv_cache_groups=[Namespace(layer_names=["a"])], num_blocks=4)
        x, y = torch.arange(24).reshape(8, 3), torch.arange(4)
        _copy_block(dict(a=(x, None, y)), cache, 0, 1, 3)
        self.assertTrue(torch.equal(x[2:4], x[6:]))
        self.assertEqual(y[3], 1)
        p = Pages([Group(4, 4)], 4, 16, "cpu", Mock(), copy_block=Mock())
        with p.reserve(9, pin=True):
            p.commit(0, 9)
        with self.assertRaises(MemoryError), p.reserve(10, reuse=True):
            pass
        self.assertEqual(p.prefix, 9)
        p.unpin()
        with self.assertRaisesRegex(RuntimeError, "incomplete"), p.reserve(3, pin=True):
            pass
        self.assertEqual(p.prefix, 0)


class DraftContext(TestCase):
    def test_maps_only_committed_auxiliary_rows_and_chains_markov_tokens(self):
        store = Mock()
        net = Namespace(combine_hidden_states=lambda h: h, precompute_and_store_context_kv=store,
                        compute_draft_logits=lambda h: h, markov_embed=lambda t: t,
                        markov_bias=lambda t: torch.nn.functional.one_hot(t.long()+1, 8).float())
        d = Draft(net, 7, set(), [])
        d.rows = [1, 0, 1]
        ids = torch.arange(6)
        d.stage((None, [ids[:, None]+i for i in range(3)]), ids, torch.stack((ids+10, ids+20)))
        d.commit(2)
        states, positions, slots = store.call_args.args
        self.assertEqual(states.tolist(), [[0, 1, 2], [1, 2, 3]])
        self.assertEqual(positions.tolist(), [0, 1])
        self.assertEqual([t.tolist() for t in slots], [[20, 21], [10, 11], [20, 21]])
        self.assertIsNone(d.pending)
        tokens, = d.chain(torch.zeros(5, 8), torch.tensor([1]), lambda x, n, device: x.argmax(-1))
        self.assertEqual(tokens.tolist(), [2, 3, 4, 5, 6])


class Replay(TestCase):
    def test_shape_buckets_and_private_results(self):
        # Only graph ownership is simulated. Real NPU replays must pass the
        # output digest test in ds41_compare before recording any speedup.
        class Tensor:
            device = type("Device", (), {"type": "npu"})()
            dtype = torch.float32

            def __init__(self, rows, value):
                self.shape, self.value = (rows, 8), value

            def contiguous(self):
                return self

            def clone(self):
                return Tensor(self.shape[0], self.value)

            def copy_(self, other):
                self.value = other.value

        stream = Mock(npu_stream=1)
        npu = Namespace(current_stream=lambda device: stream, Stream=lambda device: stream,
                        stream=lambda stream: nullcontext(), NPUGraph=Mock, graph=lambda *a, **kw: nullcontext())
        head = TensorGraphs(lambda x: (x,), 2)
        chain = TensorGraphs(lambda x, anchor: (anchor,), 1)
        with patch.object(torch, "npu", npu, create=True):
            calls = []
            def run(inputs):
                calls.append(inputs.value)
                return ()
            context = TensorGraphs(run, 1, warm_on_caller=True)
            context(Tensor(6, 2))
            context(Tensor(6, 3))
            # One eager caller invocation, three warmups, one capture,
            # no Python calls during either replay.
            self.assertEqual((calls, context.captures, context.replays), ([2]*5, 1, 2))
            first, = head(Tensor(1, 1))
            for i in range(3):
                head(Tensor(6, i))
                tokens, = chain(Tensor(5, i), Tensor(1, i))
                self.assertEqual(tokens.value, i)
            second, = head(Tensor(1, 4))
            self.assertEqual((first.value, second.value), (1, 4))
            self.assertEqual((head.captures, head.replays, chain.captures, chain.replays), (2, 5, 1, 3))
            stream.npu_stream = 2
            head(Tensor(6, 8))
            self.assertEqual(head.eager_calls, 1)
