"""CPU checks for request boundaries and TPOT41's six-row prefill ABI."""
import ctypes
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, PrefixKV
from hybridinfer.backends.tpot41.ascend950.ds41_prefill import (
    _PrefillMoE, _attention, _pad, _selected, can_prefill, prefill_batch,
)


def native(dim=8):
    buffers = dict(res=torch.empty(6, 1, 4, dim, dtype=torch.bfloat16),
                   out=torch.empty(6, dim), next_pre=torch.empty(6, 1, 4),
                   next_post=torch.empty(6, 1, 4), next_comb=torch.empty(6, 1, 4, 4))
    keys = [None] * 39
    keys[24:29] = ("h", "attn", "post", "comb", "pre")
    slots = (33, 23, 36, 37, 38)
    table = (ctypes.c_void_p * 39)()
    for i, (name, tensor) in zip(slots, buffers.items()):
        keys[i], table[i] = name, tensor.data_ptr()
    moe = NS(spec_keys=keys, layers=[(buffers, table, ())] * 40, stream=0, rank=0, calls=0)

    def launch(ptrs, rows, rank, stream):
        if rows != 6 or rank != 0:
            return -1
        for dst, src, tensor in zip(slots, (24, 25, 28, 26, 27), buffers.values()):
            ctypes.memmove(ptrs[dst], ptrs[src], tensor.nbytes)
        moe.calls += 1
        return 0

    moe.fn = launch
    return moe


class History:
    def __init__(self):
        self.history = torch.zeros(1, 3, dtype=torch.long)

    def compute_prefill(self, ids, pos):
        self.history.copy_(ids[:, -3:])
        return ids


class Draft:
    def __init__(self):
        self.stages = [NS(ring=torch.zeros(1, 128, 8)) for _ in range(3)]

    def seed_prefill(self, hidden, pos):
        for stage, part in zip(self.stages, hidden.chunk(3, -1)):
            stage.ring.copy_(part)


def make_batch(batch):
    moe, head, reducer = native(), object(), object()
    hc = NS(finish_ref=lambda h, *pending: h,
            prepare_ref=lambda h, pre: (h[:, :, 0], pre, pre, pre[..., None].expand(-1, -1, 4, 4)),
            head_input_ref=lambda h, *rest: h[:, -1, 0].float())
    ops = NS(vocab_top1=lambda hidden, *rest: hidden[:, :2].contiguous(),
             vocab_pick=lambda pairs: pairs[:batch, 0].long())
    prefix = [7, 2, 5, 1]
    lanes, prompts = [], []
    for j in range(batch):
        journal = NS(cap=2048, bank=torch.zeros(1), rings=torch.zeros(40, 1, 128, 8))
        layers = []
        for i, ring in enumerate(journal.rings):
            a = NS(layer=i, produce=i == 2, r=2, ring=ring, rank_indices=i == 2,
                   kv=torch.full((1, 1024, 1), j), keys=torch.full((1, 1024, 1), j))
            layers.append(NS(attn=a, a=hc, f=hc, engram=None))
        model = NS(hash=History(), position=BASE + len(prefix), layers=layers, head=head,
                   vocab_start=0, onehot=torch.ones(4), norm=None, shared={}, engrams=[],
                   embed_prefill=lambda ids: ids[..., None].expand(-1, -1, 8).bfloat16())
        lanes.append(NS(device="cpu", stop_pos=2040, cfg=NS(vocab_size=128), world=8,
                        draft=Draft(), model=model, stream=0, journal=journal,
                        spec_ops=ops, reducer=reducer, target_moe=moe))
        prompts.append(prefix + [j + 1] * 128)
    cache = PrefixKV(lanes[0], "test")
    cache.pin(prefix)
    return lanes, cache, prompts


class TestPrefill(unittest.TestCase):
    def test_single_request_variable_native_tiles(self):
        for width in (32, 64, 128):
            runner = native()
            invoke = _PrefillMoE(runner, 1, tokens=width)
            t = torch.arange(width).reshape(1, width, 1).float()
            attention, pre = t.expand(-1, -1, 8), t.expand(-1, -1, 4)
            post, comb = pre + 1, pre[..., None].expand(-1, -1, 4, 4)
            h = attention[:, :, None].expand(-1, -1, 4, 8).bfloat16()
            first = width - width % 6
            self.assertTrue((_pad(t)[:, width:] == first).all())
            got = invoke(2, h, attention, post, comb, pre)
            self.assertEqual(runner.calls, (width + 5) // 6)
            for out, expected in zip(got, (h, attention, pre, post, comb)):
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "tile shape"):
            _PrefillMoE(native(), 2, tokens=32)

    def test_grouped_entry_is_disabled_before_any_state_change(self):
        for b in (2, 4, 8):
            lanes, cache, prompts = make_batch(b)
            self.assertFalse(can_prefill(lanes, cache, prompts))
            for mode in ({}, {"strict": False}, {"paired": True}):
                with self.assertRaisesRegex(ValueError, "serial prefill"):
                    prefill_batch(lanes, cache, prompts, **mode)
            self.assertEqual(cache.generation, 1)
            self.assertEqual(cache.engine.model.position, cache.pos)

    # Exercise the retired layout in CPU fixtures only.
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_prefill._MAX_PREFILL_BATCH", 8)
    def test_admission_before_mutation(self):
        lanes, cache, prompts = make_batch(2)
        self.assertTrue(can_prefill(lanes, cache, prompts))
        for bad in (prompts[1][:-1], [8] + prompts[1][1:]):
            self.assertFalse(can_prefill(lanes, cache, [prompts[0], bad]))
        with self.assertRaisesRegex(ValueError, "valid token"):
            prefill_batch(lanes, cache, [prompts[0], prompts[1][:-1] + [-1]])
        with self.assertRaisesRegex(ValueError, "independent"):
            prefill_batch([lanes[0]] * 2, cache, prompts)
        self.assertEqual(cache.generation, 1)

    def test_native_tiles(self):
        for b in (2, 4, 8):
            runner = native()
            table = runner.layers[0][1]
            snapshot = list(table)
            invoke = _PrefillMoE(runner, b)
            t = torch.arange(b * 128).reshape(b, 128, 1).float()
            attention, pre = t.expand(-1, -1, 8), t.expand(-1, -1, 4)
            post, comb = pre + 1, pre[..., None].expand(-1, -1, 4, 4)
            h = attention[:, :, None].expand(-1, -1, 4, 8).bfloat16()
            self.assertTrue(torch.equal(_pad(t)[:, 128:], t[:, 126:127].expand(-1, 4, -1)))
            got = invoke(0, h, attention, post, comb, pre)
            self.assertEqual(runner.calls, 22 * b)
            self.assertEqual(snapshot, list(table))
            for out, expected in zip(got, (h, attention, pre, post, comb)):
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "layout"):
                invoke(0, h.float(), attention, post, comb, pre)
            self.assertEqual(runner.calls, 22 * b)
            runner.spec_keys[36] = "wrong"
            with self.assertRaisesRegex(ValueError, "incompatible"):
                _PrefillMoE(runner, b)

    def test_selected_rows_are_lane_local(self):
        picks = torch.tensor([[[2, -1], [1, 2]]])
        x = torch.tensor([[[10], [11], [12]], [[20], [21], [22]]])
        a = NS(_compressed=lambda bank, q, pos: (bank, picks))
        rows, invalid = _selected([a, a], x, x, 1028)
        self.assertEqual(rows.flatten().tolist(), [12, 10, 11, 12, 22, 20, 21, 22])
        self.assertTrue(torch.equal(invalid, (picks < 0).expand(2, -1, -1)))

    @patch("hybridinfer.backends.tpot41.ascend950.ds41_prefill.dist.all_reduce", lambda x: None)
    def test_attention_gathers_once_and_updates_private_windows(self):
        eye = torch.eye(8)
        picks = torch.tensor([[[0, -1], [0, 1]]])
        calls = []

        def compressed(x, query, pos):
            calls.append(pos)
            return x, picks

        def window(a, kv, pos):
            a.ring.copy_(kv)
            return kv.unsqueeze(2), None

        def attend(q, bank, mask, sink):
            self.assertEqual(tuple(bank.shape), (2, 2, 3, 8))
            self.assertEqual(mask[0].tolist(), [[False, False, True], [False] * 3])
            return bank[:, :, :1] + bank[:, :, 1:2]

        class Attention(NS):
            _window = window

        def group(source):
            return [Attention(c=NS(q_lora_rank=8, head_dim=8, window_size=1,
                                   index_topk=2, norm_eps=1e-6), rank_indices=source,
                              w={"q_norm.weight": None, "kv_norm.weight": None,
                                 "indexer.wq_b.weight": eye, "attn_sink": None,
                                 "wq_b.weight": eye, "wo_b.weight": eye},
                              table=torch.zeros(1030), h=1, g=1, r=2,
                              qkv=eye.repeat(2, 1), joint_q=eye.repeat(2, 1),
                              wo=eye[None], ring=torch.zeros(1, 2, 8), _compressed=compressed)
                    for _ in range(2)]

        module = NS(_attend=attend, _quant=lambda x: x, _rmsnorm=lambda x, *args: x,
                    _rotate=lambda x, table, **kwargs: x)
        x = torch.arange(32).reshape(2, 2, 8).float()
        src, nxt = group(True), group(False)
        with patch.dict(sys.modules, {"engine.backbone": module}):
            _, selected = _attention(src, x, 1028, None)
            out, reused = _attention(nxt, x + 2, 1028, selected)
        self.assertIs(reused, selected)
        self.assertEqual(calls, [1028, 1028])
        self.assertTrue(torch.equal(out, x + 2 + x[:, :1]))
        for j, (first, second) in enumerate(zip(src, nxt)):
            self.assertTrue(torch.equal(first.ring, x[j:j+1]))
            self.assertTrue(torch.equal(second.ring, x[j:j+1] + 2))
            self.assertEqual((second.next_pos, second.batch), (1030, 1))

    @patch("hybridinfer.backends.tpot41.ascend950.ds41_prefill._MAX_PREFILL_BATCH", 8)
    @patch.dict(sys.modules, {"engine.backbone": NS(lookup_engrams_prefill=lambda *args: [])})
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_prefill.dist.all_gather_into_tensor",
           lambda dst, src: dst.copy_(src.repeat(8, 1)))
    def test_slot_boundaries_and_reuse(self):
        lanes, cache, prompts = make_batch(4)

        def attention(attns, x, pos, selected):
            self.assertEqual(tuple(x.shape), (4, 128, 8))
            for a, part in zip(attns, x.split(1)):
                a.ring.copy_(part)
                if a.produce:
                    a.kv[:, pos//2:pos//2+64].copy_(part[:, ::2, :1])
            return x, selected

        for resident in (False, True):
            with patch("hybridinfer.backends.tpot41.ascend950.ds41_prefill._attention", side_effect=attention) as calls:
                anchors, hits = prefill_batch(lanes, cache, prompts, prefix_resident=resident, strict=False)
            self.assertEqual(calls.call_count, 40)
            self.assertEqual(hits, [4] * 4)
            self.assertEqual(len({a.untyped_storage().data_ptr() for a in anchors}), 4)
            for lane, anchor, prompt in zip(lanes, anchors, prompts):
                tag = prompt[-1]
                self.assertEqual(anchor.tolist(), [[tag]])
                self.assertEqual(lane.model.position, cache.pos + 128)
                self.assertEqual(lane.draft.position, lane.model.hash.position)
                self.assertEqual(lane.model.hash.history.tolist(), [[tag] * 3])
                self.assertTrue(lane.journal.rings.eq(tag).all())
                self.assertTrue(all(s.ring.eq(tag).all() for s in lane.draft.stages))
                kv = lane.model.layers[2].attn.kv
                self.assertTrue(kv[:, :cache.pos//2].eq(0).all())
                self.assertTrue(kv[:, cache.pos//2:cache.pos//2+64].eq(tag).all())
            prompts.reverse()
        self.assertEqual(cache.generation, 3)
        self.assertFalse(cache.state["rings"].any())
