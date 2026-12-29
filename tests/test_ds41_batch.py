"""CPU contract tests for the fixed-shape TPOT41 native operators."""
import ctypes
from types import SimpleNamespace
import unittest

import torch

from hybridinfer.backends.tpot41.ascend950.ds41_batch import _DraftEmbedding, batch_step, prepare_batch


D = 16


def _fields(tags):
    """Every field encodes both the source request and the token position."""
    def field(offset, *dims):
        return (tags.float() + offset).view(-1, *([1] * len(dims))).expand(-1, *dims).clone()

    return dict(res=field(0, 1, 4, D).bfloat16(), out=field(100, D),
                next_pre=field(200, 1, 4), next_post=field(300, 1, 4),
                next_comb=field(400, 1, 4, 4))


def _check_state(h, pre, pending, tags):
    expected = _fields(tags)
    torch.testing.assert_close(h, expected["res"])
    torch.testing.assert_close(pre, expected["next_pre"])
    if pending is not None:
        x, post, comb = pending
        torch.testing.assert_close(x, expected["out"].view(-1, 1, D))
        torch.testing.assert_close(post, expected["next_post"])
        torch.testing.assert_close(comb, expected["next_comb"])


class _MoE:
    """Write into the same output slots and views as the native FFN."""
    spec_keys = ["unused"] * 39
    spec_keys[23], spec_keys[33] = "out", "res"
    spec_keys[36:] = ["next_pre", "next_post", "next_comb"]

    def __init__(self, rows):
        self.table = "layers" if rows == 6 else "stages"
        self.rows = rows
        self.calls = []
        entries = []
        for _ in range(40 if rows == 6 else 3):
            fields = _fields(torch.full((rows,), -1))
            ptrs = (ctypes.c_void_p * 39)()
            for key, buf in fields.items():
                ptrs[self.spec_keys.index(key)] = buf.data_ptr()
            entries.append((fields, ptrs, ()))
        setattr(self, self.table, entries)

    def __call__(self, index, h, attn, post, comb, pre):
        fields, ptrs, _ = getattr(self, self.table)[index]
        tags = h[:, 0, 0, 0].float()
        self.calls.append((index, tags.tolist()))
        _check_state(h, pre, (attn, post, comb), tags)
        for buf in (h, attn, post, comb, pre):
            if not buf.is_contiguous() or buf.data_ptr() % 32:
                raise AssertionError("native input must be contiguous and aligned")
        for key, buf in _fields(tags + 1).items():
            if ptrs[self.spec_keys.index(key)] != fields[key].data_ptr():
                raise AssertionError("native output pointer diverged from returned tensor")
            fields[key].copy_(buf)
        return (fields["res"], fields["out"].view(self.rows, 1, D),
                fields["next_pre"], fields["next_post"], fields["next_comb"])


class _Attention:
    def __init__(self, token):
        self.token = token

    def sharded_embed(self, ids, weight, *, repeat, out):
        return out.copy_(_fields(ids)["res"])

    def forward_hc(self, stage, h, pre, window, *, pending):
        tags = self.token + torch.arange(5) + stage
        _check_state(h, pre, pending, tags)
        f = _fields(tags)
        return h, f["out"].view(5, 1, D), pre, f["next_post"], f["next_comb"]

    def input_engram(self, block):
        f = _fields(block)
        return (block + 1, block + 14), f["res"], f["next_pre"]

    def run_fused_hc(self, i, a, h, pre, pending, pos, cursor, tail=None, *, tap=None, tap_index=0):
        tags = self.token + torch.arange(6) + i
        _check_state(h, pre, pending, tags)
        f = _fields(tags)
        attn = f["out"].view(1, 6, D)
        if a.rank_indices:
            return h, attn, attn, pre, f["next_post"], f["next_comb"]
        if tap is not None:
            tap[:, tap_index].copy_(attn[0])
        return h, attn, pre, f["next_post"], f["next_comb"]

    def prepare_after_engram(self, i, h, pending, pre, engram, kv):
        _check_state(h, pre, pending, self.token + torch.arange(6) + i)
        f = _fields(kv)
        return h, f["out"], pre, f["next_post"], f["next_comb"]

    def run_standalone(self, a, y, pos, cursor, tail=None):
        return y


class _Spec:
    def __init__(self):
        self.prev_cursor = torch.zeros(1)

    def graph_journal_backup(self, *args, **kwargs):
        pass

    def draft_tail(self, draft, h, x, post, comb, pre, token, proposed, block):
        _check_state(h, pre, (x, post, comb), token + torch.arange(5) + 3)
        block.copy_(token + torch.arange(6))

    def verifier_epilogue(self, model, journal, h, x, post, comb, pre, block, target,
                          cursor, keep, accepted, token, words, history, pairs, tails, **kwargs):
        _check_state(h, pre, (x, post, comb), block + 40)
        for pair, index in zip(pairs, (2, 8, 14)):
            torch.testing.assert_close(pair, _fields(block + index)["out"].view(1, 6, D))
        accepted.copy_(h[:, 0, 0, 0])
        return self.prev_cursor.copy_(token)

    def seed_dynamic(self, draft, hidden, previous, keep, **kwargs):
        torch.testing.assert_close(previous, draft.token.float())
        torch.testing.assert_close(hidden.view(6, 3, D)[:, :, 0],
                                   (draft.token + torch.arange(6)[:, None] + torch.arange(137, 140)).float())


def _lanes(batch):
    target, draft, spec = _MoE(6), _MoE(5), _Spec()
    lanes = []
    for j in range(batch):
        ids = torch.arange(5) + 10 * j
        token = ids[:1]
        ops = _Attention(token)
        layers = [SimpleNamespace(attn=SimpleNamespace(rank_indices=i in (2, 8, 11, 14)),
                                  a=i, engram=i if i in (1, 14) else None) for i in range(40)]
        packet = torch.zeros(6, dtype=torch.int64)
        lanes.append(SimpleNamespace(
            rank=0, stream=1, start_pos=j, stop_pos=512,
            model=SimpleNamespace(layers=layers, hash=SimpleNamespace(history=None), embed=None),
            draft=SimpleNamespace(stages=range(3), table=None, token=token),
            journal=SimpleNamespace(bank=torch.zeros(1)), spec_ops=spec, comm_ops=ops,
            input_engram=ops.input_engram, hc_boundary=ops, normal_attn=ops, indexed_attn=ops,
            draft_attn=ops, target_moe=target, draft_moe=draft,
            g_draft_ids=ids, g_token=token, g_draft_h=torch.empty(5, 1, 4, D, dtype=torch.bfloat16),
            g_draft_pre=_fields(ids)["next_pre"], g_tails=torch.zeros(3), g_tap=torch.zeros(6, 3, D),
            g_block=torch.zeros(6, dtype=torch.int64), g_out_pkt=packet, g_accepted=packet,
            g_dummy=None, g_cursor=None, g_keep=None, g_window=None, g_proposed=None,
            g_target=None, g_words=None))
    return lanes


class DS41BatchTests(unittest.TestCase):
    def test_batch_draft_lookup(self):
        for b in (2, 4, 8):
            embed, lanes = torch.empty(20, D), _lanes(b)
            for i, lane in enumerate(lanes):
                lane.draft.c = SimpleNamespace(dspark_noise_token_id=8)
                lane.g_draft_ids = torch.tensor([[i, 8, 8, 8, 8]])
                lane.g_token = lane.g_draft_ids[:, :1]
                lane.model.embed = embed
            op = _DraftEmbedding(lanes)
            for j in range(2):
                lanes[0].g_token.fill_(j+10)
                out = op(lanes[0])
                self.assertEqual(op.ids.numel(), b+1)
                self.assertEqual(op.storage.nbytes % 32, 0)
                for i, lane in enumerate(lanes):
                    self.assertEqual(out[i][:, 0, 0, 0].tolist(), lane.g_draft_ids[0].tolist())

    def test_layer_major_native_tiles(self):
        for batch in (2, 4, 8):
            with self.subTest(batch=batch):
                lanes = _lanes(batch)
                workspace = prepare_batch(lanes)
                batch_step(lanes)
                self.assertIs(workspace, prepare_batch(lanes))
                draft = lanes[0].draft_moe
                self.assertEqual(draft.calls, [
                    (i, (10 * j + i + torch.arange(5)).tolist())
                    for i in range(3) for j in range(batch)])
                target = lanes[0].target_moe
                tags = 10 * torch.arange(batch) + torch.arange(6)[:, None]
                self.assertEqual(target.calls, [
                    (i, row.tolist()) for i in range(40) for row in (tags + i).T])
                for j, lane in enumerate(lanes):
                    torch.testing.assert_close(lane.g_out_pkt, tags[:, j] + 40)
                # No rebinding or writes to the original B1 output tables.
                for fields, ptrs, _ in target.layers + draft.stages:
                    self.assertTrue((fields["res"] == -1).all())
                    self.assertEqual(ptrs[33], fields["res"].data_ptr())

    def test_reuse_with_new_request(self):
        lanes = _lanes(2)
        batch_step(lanes)
        first = lanes[0].g_out_pkt.clone()
        lanes[1].g_draft_ids.add_(50)
        lanes[1].g_draft_pre.add_(50)
        batch_step(lanes)
        torch.testing.assert_close(lanes[0].g_out_pkt, first)
        torch.testing.assert_close(lanes[1].g_out_pkt, first + 60)

    def test_incompatible_pointer_table(self):
        lanes = _lanes(2)
        ops = lanes[0].target_moe
        ops.spec_keys = list(reversed(ops.spec_keys))
        with self.assertRaisesRegex(ValueError, "output ABI"):
            prepare_batch(lanes)

    def test_single_and_invalid_batches(self):
        calls = []
        batch_step([SimpleNamespace(_graph_step_body=lambda: calls.append("native"))])
        self.assertEqual(calls, ["native"])
        with self.assertRaises(ValueError):
            prepare_batch([])
        lanes = _lanes(2)
        lanes[1].journal.bank = lanes[0].journal.bank
        with self.assertRaisesRegex(ValueError, "compressed KV"):
            prepare_batch(lanes)
        lanes = _lanes(3)
        prepare_batch(lanes)
        with self.assertRaisesRegex(ValueError, "same ordered"):
            prepare_batch([lanes[0], lanes[2], lanes[1]])
