"""CPU contract tests for TPOT41's packed cache and graph aliases."""
import unittest
from types import SimpleNamespace as NS

import torch

from hybridinfer.backends.tpot41.ascend950.ds41_slots import copy_prefix, fork_lane


def _buffers(fields):
    return {k: torch.ones(2) for k in fields.split()}


def _engine(pos=7):
    # Small tensor dimensions, same layer indices, bank order and packet ABI.
    cap = 16
    bank = torch.arange(1, 1 + (3 * (cap // 2) + cap) * 5, dtype=torch.float32)
    rings = torch.arange(40 * 4 * 3).view(40, 1, 4, 3)
    journal = NS(bank=bank, cap=cap, rings=rings, **_buffers("history log"))
    history = NS(history=torch.arange(3), pad=-1, position=pos)
    model = NS(head=object(), hash=history, shared={}, layers=[], position=pos)
    allowed, offset = torch.ones(2), 0
    for i, ring in enumerate(rings.unbind()):
        r = {2: 2, 8: 2, 14: 2, 20: 1}.get(i, 0)
        a = NS(ring=ring, layer=i, produce=bool(r), r=r, next_pos=pos, batch=1,
               shared=model.shared, tail=None, _mx8=object(), _out_f32=torch.zeros(2),
               _hc_state=_buffers("res next_pre"),
               _state=dict(allowed=allowed, picked=torch.ones(3), score=(allowed,)))
        if r:
            n = cap // r
            a.kv = bank[offset:offset + n * 3].view(1, n, 3)
            a.keys = bank[offset + n * 3:offset + n * 5].view(1, n, 2)
            offset += n * 5
            if pos % r:
                a.tail = torch.full((1, 1, 3), i)
        layer = NS(attn=a, a=NS(), engram=None)
        if i in (1, 14):
            layer.engram = object()
            layer.a._engram_bufs = NS(**_buffers("res y nxt post comb"))
        model.layers.append(layer)
    stages = [NS(ring=torch.ones(1, 4, 3), qkv=object()) for _ in range(3)]
    scratch = ("a_x sa_x both_f32 a_qr sa_qr q_f32 new_kv tmp_attn a_mix sa_mix "
               "down_f32 a_down sa_down res_out out_f32 next_pre next_post next_comb tmp_hc")
    states = [NS(stage=s, b_in=object(), **_buffers(scratch)) for s in stages]
    return NS(
        model=model, journal=journal, reducer=object(), stream=object(),
        draft=NS(model=model, stages=stages, position=pos), draft_attn=NS(stage_states=states),
        target_moe=object(), draft_moe=object(), spec_ops=NS(prev_cursor=torch.ones(1)),
        input_engram=NS(hash_state=history, **_buffers("hist_scratch out_assembled h_out pre_out")),
        hc_boundary=NS(tmp=torch.zeros(2)), normal_attn=NS(ws=torch.ones(3)), indexed_attn=NS(),
        npu_graph=object(), g_draft_ids=torch.ones(1, 5, dtype=torch.long),
        g_words=torch.ones(1, cap, dtype=torch.long), g_out_pkt=torch.ones(10, dtype=torch.long),
        g_pkt_ready=[object()], g_pkt_copied=[object()],
        **_buffers("_recv_pairs_1 g_draft_h g_draft_pre g_tails g_window g_proposed "
                   "g_block g_tap g_pkt_ring g_pkt_cpu"),
    )


class LaneTests(unittest.TestCase):
    @torch.inference_mode()
    def test_eight_slots(self):
        owner = _engine()
        lanes = [owner] + [fork_lane(owner) for _ in range(7)]

        def mutable_tensors(lane):
            layer = lane.model.layers[14]
            state = lane.draft_attn.stage_states[0]
            return (lane.journal.bank, lane.journal.rings, lane.journal.history,
                    lane.journal.log, lane.model.hash.history, layer.attn.tail,
                    layer.attn._state["picked"], layer.attn._state["allowed"],
                    layer.attn._hc_state["res"], layer.attn._out_f32,
                    layer.a._engram_bufs.post, lane.input_engram.h_out,
                    state.stage.ring, state.res_out, state.next_pre, state.out_f32,
                    lane.spec_ops.prev_cursor, lane.g_tap)

        for i, lane in enumerate(lanes):
            self.assertIs(lane.reducer, owner.reducer)
            self.assertIs(lane.target_moe, owner.target_moe)
            self.assertIs(lane.draft_moe, owner.draft_moe)
            self.assertIs(lane.model.head, owner.model.head)
            self.assertIs(lane.input_engram.hash_state, lane.model.hash)
            self.assertIs(lane.draft.model, lane.model)
            layer = lane.model.layers[14]
            self.assertIs(layer.attn._mx8, owner.model.layers[14].attn._mx8)
            self.assertIs(layer.attn.shared, lane.model.shared)
            self.assertIs(layer.attn._state["allowed"], lane.model.layers[2].attn._state["score"][0])
            state = lane.draft_attn.stage_states[0]
            self.assertIs(state.stage, lane.draft.stages[0])
            self.assertIs(state.b_in, owner.draft_attn.stage_states[0].b_in)
            for tensor in mutable_tensors(lane):
                tensor.fill_(i)
        for i, lane in enumerate(lanes):
            layer = lane.model.layers[14]
            for tensor in (*mutable_tensors(lane), layer.attn.kv, layer.attn.keys, layer.attn.ring):
                self.assertTrue(torch.all(tensor == i))

    @torch.inference_mode()
    def test_packet_aliases(self):
        owner = _engine()
        owner._ds41_workspace = {2: object()}
        lane = fork_lane(owner)
        self.assertIsNone(lane.npu_graph)
        self.assertEqual(lane._ds41_workspace, {})
        self.assertIsNot(lane.g_pkt_ready[0], owner.g_pkt_ready[0])
        lane.g_token.fill_(100)
        lane.g_dummy.fill_(50)
        lane.g_cursor.fill_(12345)
        lane.g_keep.fill_(3)
        lane.g_accepted.fill_(2)
        lane.g_target.fill_(9)
        self.assertEqual(lane.g_draft_ids.tolist(), [[100, 1, 1, 1, 1]])
        self.assertEqual(lane.g_words[0, :6].tolist(), [50] * 6)
        self.assertEqual(lane.g_out_pkt.view(torch.int32)[:3].tolist(), [12345, 3, 2])
        self.assertEqual(lane.g_out_pkt[4:].tolist(), [9] * 6)
        self.assertEqual(owner.g_out_pkt.tolist(), [1] * 10)
        with self.assertRaises(RuntimeError):
            lane.close()

    @torch.inference_mode()
    def test_prefill_copy_and_reuse(self):
        owner = _engine()
        lane = fork_lane(owner, copy_state=False)
        self.assertEqual(lane.model.position, 0)
        ptr = lane.journal.bank.data_ptr()
        lane.model.shared["picks"] = object()
        for pos in (7, 8, 16):
            owner.model.position = owner.model.hash.position = owner.draft.position = pos
            lane.journal.bank.fill_(-1)
            copy_prefix(owner, lane, pos)
            self.assertNotIn("picks", lane.model.shared)
            self.assertEqual(lane.journal.bank.data_ptr(), ptr)
            self.assertEqual(lane.model.shared["keys"].data_ptr(), lane.model.layers[20].attn.keys.data_ptr())
            self.assertEqual((lane.model.position, lane.model.hash.position, lane.draft.position), (pos,) * 3)
            self.assertTrue(torch.equal(lane.model.hash.history, owner.model.hash.history))
            for s, t in zip(owner.draft.stages, lane.draft.stages):
                self.assertTrue(torch.equal(s.ring, t.ring))
            for x, y in zip(owner.model.layers, lane.model.layers):
                a, b = x.attn, y.attn
                self.assertTrue(torch.equal(a.ring, b.ring))
                self.assertEqual((b.batch, b.next_pos), (1, pos))
                if a.produce:
                    if pos % a.r:
                        self.assertTrue(torch.equal(a.tail, b.tail))
                    else:
                        self.assertIsNone(b.tail)
                    n = pos // a.r
                    for old, new in ((a.keys, b.keys), (a.kv, b.kv)):
                        self.assertTrue(torch.equal(old[:, :n], new[:, :n]))
                        self.assertTrue(torch.all(new[:, n:] == -1))

    def test_reject_unsafe_copy(self):
        owner = _engine()
        lane = fork_lane(owner)
        for target, pos in ((owner, 7), (lane, 6), (lane, 8), (_engine(), 7)):
            with self.assertRaises(ValueError):
                copy_prefix(owner, target, pos)
        owner.model.layers[2].attn.tail = None
        with self.assertRaisesRegex(ValueError, "tail"):
            copy_prefix(owner, lane, 7)
        owner.model.layers[2].attn.keys = owner.model.layers[2].attn.keys.clone()
        with self.assertRaisesRegex(ValueError, "layout"):
            fork_lane(owner)
