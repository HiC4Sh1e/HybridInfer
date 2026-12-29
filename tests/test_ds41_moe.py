"""CPU contract tests for the native target MoE launch table."""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from hybridinfer.backends.tpot41.ascend950.ds41_moe import NativeTiles


_ABI = """
x gate bias shup shdown a b sa sb da db dsa dsb table ids coeff up down
logits xq shared_up mid shared out h attn post comb pre fn base scale norm
res raw tmp next_pre next_post next_comb
""".split()
_SCALARS = (1.5, 2.0, 1.e-5, 1.e-6)
_OUTPUT_SLOTS = (33, 23, 36, 37, 38)


def _runner():
    layers = []
    for i in range(2):
        def new(*dims, dtype=torch.float32):
            return torch.empty(dims, dtype=dtype)

        bf, u8 = torch.bfloat16, torch.uint8
        fields = dict(
            x=new(6, 5120, dtype=bf), a=new(1, 20, 4096, dtype=u8), sa=new(1, 20, 128, dtype=u8),
            da=new(36, 9, 4096, dtype=u8), dsa=new(36, 9, 128, dtype=u8),
            ids=new(12, 8, dtype=torch.int32), coeff=new(6, 8), logits=new(6, 384),
            xq=new(6, 5120, dtype=bf), shared_up=new(6, 576), mid=new(6, 288, dtype=bf),
            shared=new(6, 5120), res=new(6, 1, 4, 5120, dtype=bf), out=new(6, 5120),
            next_pre=new(6, 1, 4), next_post=new(6, 1, 4), next_comb=new(6, 1, 4, 4),
        )
        ptrs = (ctypes.c_void_p * 39)(*([64 * (i + 1)] * 39))
        for name, tensor in fields.items():
            ptrs[_ABI.index(name)] = tensor.data_ptr()
        layers.append((fields, ptrs, _SCALARS))
    return SimpleNamespace(layers=layers, rank=5, stream=123, spec_keys=tuple(_ABI),
                           lib=SimpleNamespace(project_ffn_tp8_batch_bf16=Mock(return_value=0)))


def _inputs(batch):
    return [
        (torch.empty((6, 1, 4, 5120), dtype=torch.bfloat16), torch.empty((1, 6, 5120)),
         torch.empty((6, 1, 4)), torch.empty((6, 1, 4)), torch.empty((6, 1, 4, 4)))
        for _ in range(batch)
    ]


class NativeMoETest(unittest.TestCase):
    def test_paired_prefill_tiles_cover_padded_rows(self):
        from hybridinfer.backends.tpot41.ascend950.ds41_prefill import _PrefillMoE
        b = 4
        runner = _runner()
        grouped = _PrefillMoE(runner, b, paired=True)
        tags = torch.arange(b*128).view(b, 128, 1).float()
        pre = tags.expand(-1, -1, 4)
        attention = tags.expand(-1, -1, 5120)
        h = attention[:, :, None].expand(-1, -1, 4, -1).bfloat16()
        src = []
        def record(ptrs, batch, *args):
            self.assertEqual(batch, b)
            src.append([ptrs[o] for o in grouped.native.offsets])
            for slot, out in zip(_OUTPUT_SLOTS, grouped.outputs):
                self.assertEqual(ptrs[slot], out.data_ptr() +
                                 (len(src)-1)*6*b*out.stride(1)*out.element_size())
            return 0
        grouped.native.fn.side_effect = record
        grouped(0, h, attention, pre, pre[..., None].expand(-1, -1, 4, 4), pre)
        self.assertEqual(len(src), 22)
        self.assertEqual([a-src[0][0] for row in src for a in row],
                         [i*6*4*5120*2 for i in range(b*22)])

    def test_paired_wire_abi(self):
        runner = _runner()
        for bad in (True, -1, 2, 3):
            with self.assertRaises(ValueError):
                NativeTiles(runner, 2, variant=bad)
        with self.assertRaises(RuntimeError):
            NativeTiles(runner, 2, variant=1)
        runner.lib.project_ffn_tp8_dual = fn = Mock(return_value=0)
        for variant in (1,):
            op = NativeTiles(runner, 4, variant=variant)
            op(0, _inputs(4))
            args = fn.call_args.args
            self.assertEqual(args[1:7], (4, 5, *_SCALARS))
            self.assertEqual((args[7].value, args[8]), (123,variant))
            self.assertEqual(fn.argtypes[-1], ctypes.c_uint)
        runner.lib.project_ffn_tp8_batch_bf16.assert_not_called()

    def test_one_call_per_layer_and_stable_pointers(self):
        for batch in (2, 4, 8):
            with self.subTest(batch=batch):
                runner = _runner()
                original = [list(table) for _, table, _ in runner.layers]
                op = NativeTiles(runner, batch)
                fn = runner.lib.project_ffn_tp8_batch_bf16
                scratch = {}
                for i in (0, 1):
                    rows = _inputs(batch)
                    result = op(i, rows)
                    self.assertEqual(len(result), batch)
                    self.assertEqual(fn.call_count, i + 1)
                    table, b, rank, *rest = fn.call_args.args
                    self.assertEqual((b, rank, rest[:-1], rest[-1].value),
                                     (batch, 5, list(_SCALARS), 123))
                    self.assertEqual(len(table), 39 + 5 * (batch - 1))
                    self.assertEqual(table[1], original[i][1])
                    self.assertEqual(table[14], original[i][14])
                    for j, (h, attn, pre, post, comb) in enumerate(rows):
                        offset = 24 if not j else 39 + (j - 1) * 5
                        self.assertEqual(table[offset:offset + 5],
                                         [x.data_ptr() for x in (h, attn, post, comb, pre)])
                        for slot, buf in zip(_OUTPUT_SLOTS, result[j], strict=True):
                            self.assertEqual(buf.data_ptr(), table[slot] + j * buf.numel() * buf.element_size())
                            self.assertEqual(buf.data_ptr() % 32, 0)
                            self.assertNotEqual(buf.data_ptr(), original[i][slot])
                        self.assertEqual(result[j][1].shape, (6, 1, 5120))
                    for slot in (0, 5, 7, 9, 11, 15, 18, 19, 20, 21, 22):
                        name = _ABI[slot]
                        self.assertEqual(table[slot], scratch.setdefault(slot, table[slot]))
                        self.assertEqual(op.storage[name].numel(), 2 * runner.layers[i][0][name].numel())
                    self.assertEqual(original[i], list(runner.layers[i][1]))
                for name, value in (("a", 0), ("da", 0), ("sa", 127), ("dsa", 127)):
                    self.assertTrue((op.storage[name] == value).all())

    def test_bad_inputs_do_not_launch(self):
        runner = _runner()
        op = NativeTiles(runner, 2)
        with self.assertRaises(ValueError):
            op(0, _inputs(1))
        with self.assertRaises(ValueError):
            op(0, _inputs(3))
        for invalid in (torch.empty((1, 6, 5120), dtype=torch.bfloat16),
                        torch.empty(6 * 5120 - 1), torch.empty(6 * 5120 + 1)[1:],
                        torch.empty(6, 5120).transpose(0, 1)):
            rows = _inputs(2)
            rows[1] = (rows[1][0], invalid, *rows[1][2:])
            with self.assertRaisesRegex(ValueError, "attn"):
                op(0, rows)
        runner.lib.project_ffn_tp8_batch_bf16.assert_not_called()

    def test_abi_and_launch_errors(self):
        runner = _runner()
        for batch in (0, 1, 3, 6, 9):
            with self.assertRaises(ValueError):
                NativeTiles(runner, batch)
        runner.lib.project_ffn_tp8_batch_bf16.return_value = -9
        with self.assertRaisesRegex(RuntimeError, "layer 1, batch 2 .*rc=-9"):
            NativeTiles(runner, 2)(1, _inputs(2))
        runner.layers[1][0]["ids"] = runner.layers[1][0]["ids"][:6]
        with self.assertRaisesRegex(ValueError, "ID storage"):
            NativeTiles(runner, 2)
        del runner.lib.project_ffn_tp8_batch_bf16
        with self.assertRaisesRegex(RuntimeError, "libmoe.so"):
            NativeTiles(runner, 2)
        runner.spec_keys = tuple(reversed(runner.spec_keys))
        with self.assertRaisesRegex(ValueError, "ABI"):
            NativeTiles(runner, 2)
