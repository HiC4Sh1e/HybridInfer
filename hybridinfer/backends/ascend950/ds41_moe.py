"""Opt-in TP8 BF16-wire MoE for paired six-row verifier requests.

The Ascend kernel takes the stock target table, followed by five addresses
for each additional request. All addresses are captured by value. No
on-device pointer table or concatenation is needed on each replay.
"""
from __future__ import annotations

import ctypes

import torch


_FIELDS = tuple("""
x gate bias shup shdown a b sa sb da db dsa dsb table ids coeff up down
logits xq shared_up mid shared out h attn post comb pre fn base scale norm
res raw tmp next_pre next_post next_comb
""".split())
_OUTPUTS = ("res", "out", "next_pre", "next_post", "next_comb")
_PAIR = ("x", "a", "sa", "da", "dsa", "coeff", "logits", "xq", "shared_up", "mid", "shared")
_ROWS, _D = 6, 5120
_BF, _FP, _U8 = torch.bfloat16, torch.float32, torch.uint8
_INPUTS = (
    (_BF, _ROWS * 4 * _D), (_FP, _ROWS * _D),
    (_FP, _ROWS * 4), (_FP, _ROWS * 16), (_FP, _ROWS * 4),
)
_LAYOUT = {
    "x": (_BF, (6, 5120)), "a": (_U8, (1, 20, 4096)), "sa": (_U8, (1, 20, 128)),
    "da": (_U8, (36, 9, 4096)), "dsa": (_U8, (36, 9, 128)),
    "coeff": (_FP, (6, 8)), "logits": (_FP, (6, 384)), "xq": (_BF, (6, 5120)),
    "shared_up": (_FP, (6, 576)), "mid": (_BF, (6, 288)), "shared": (_FP, (6, 5120)),
    "res": (_BF, (6, 1, 4, 5120)), "out": (_FP, (6, 5120)),
    "next_pre": (_FP, (6, 1, 4)), "next_post": (_FP, (6, 1, 4)), "next_comb": (_FP, (6, 1, 4, 4)),
}


class NativeTiles:
    """Launch one target layer for B=2/4/8 on the runner's single stream.

    Keep this object and the caller's input tensors alive through graph
    replay. Returned rows share persistent storage reused at the next layer.
    """

    def __init__(self, runner, batch, *, variant=0):
        if batch not in (2, 4, 8):
            raise ValueError("native MoE expects batch 2, 4 or 8")
        if tuple(runner.spec_keys) != _FIELDS or not runner.layers:
            raise ValueError("incompatible TPOT41 target MoE ABI")
        if type(variant) is not int or variant not in (0, 1):
            raise ValueError("invalid paired MoE variant")
        self.args = (variant,) if variant else ()
        try:
            self.fn = (runner.lib.project_ffn_tp8_dual if variant
                       else runner.lib.project_ffn_tp8_batch_bf16)
        except AttributeError as exc:
            raise RuntimeError("rebuild TPOT41 libmoe.so for the selected paired MoE kernel") from exc
        self.fn.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        if variant:
            self.fn.argtypes += [ctypes.c_uint]
        self.fn.restype = ctypes.c_int
        self.runner = runner
        self.batch = batch
        self.device = runner.layers[0][0]["out"].device
        self.stream = ctypes.c_void_p(runner.stream)
        self.storage = {}
        for name, (dtype, shape) in _LAYOUT.items():
            count = 2 if name in _PAIR else batch
            buf = torch.empty((count, *shape), dtype=dtype, device=self.device)
            if name in ("a", "da"):
                buf.zero_()
            elif name in ("sa", "dsa"):
                buf.fill_(127)
            self.storage[name] = buf
        self.outputs = [self.storage[name] for name in _OUTPUTS]
        self.rows = [
            (res, out.view(_ROWS, 1, _D), pre, post, comb)
            for res, out, pre, post, comb in zip(*self.outputs, strict=True)
        ]
        self.offsets = (24, *range(39, 39 + 5 * (batch - 1), 5))
        table_type = ctypes.c_void_p * (39 + 5 * (batch - 1))
        self.layers = []
        for buffers, ptrs, scalars in runner.layers:
            # The stock IDs allocation is already padded to twelve rows.
            ids = buffers["ids"]
            if (len(ptrs) != 39 or ids.shape != (12, 8) or ids.dtype != torch.int32
                    or ids.device != self.device or not ids.is_contiguous()
                    or ids.data_ptr() != ptrs[14] or ids.data_ptr() % 64):
                raise ValueError("incompatible target MoE ID storage")
            table = table_type(*ptrs)
            for name, buf in self.storage.items():
                ref = buffers[name]
                if (ref.shape != buf.shape[1:] or ref.dtype != buf.dtype
                        or ref.device != self.device or buf.data_ptr() % 32):
                    raise ValueError(f"incompatible native MoE buffer {name}")
                table[_FIELDS.index(name)] = buf.data_ptr()
            self.layers.append((table, scalars))

    def __call__(self, index, attention_rows):
        table, scalars = self.layers[index]
        for start, (h, attn, pre, post, comb) in zip(self.offsets, attention_rows, strict=True):
            for slot, (value, (dtype, size)) in enumerate(zip((h, attn, post, comb, pre), _INPUTS)):
                if (value.dtype != dtype or value.device != self.device or value.numel() != size
                        or not value.is_contiguous() or value.data_ptr() % 32):
                    raise ValueError(f"invalid native MoE input {_FIELDS[24 + slot]}")
                table[start + slot] = value.data_ptr()
        rc = self.fn(table, self.batch, self.runner.rank, *scalars, self.stream, *self.args)
        if rc:
            raise RuntimeError(f"native MoE failed at layer {index}, batch {self.batch} (rc={rc})")
        return self.rows
