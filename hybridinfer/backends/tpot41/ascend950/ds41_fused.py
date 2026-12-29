"""Group normal HC attention calls into one device launch per layer."""
from copy import copy
import ctypes

import torch


class NormalBatch:
    def __init__(self, lanes, *, overlap=False):
        self.count = len(lanes)
        if self.count not in (2, 4, 8):
            raise ValueError("expected 2, 4 or 8 lanes")
        self.device = lanes[0].device
        self.overlap = overlap
        lib = lanes[0].normal_attn.lib
        self.fn = lib.ag_run_normal_overlap if overlap else lib.ag_run_normal_tiles
        p, u, f = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float
        self.fn.argtypes = [p, u, u, u, u, u, f, u, f, f, u, u, ctypes.POINTER(p), p]
        self.fn.restype = ctypes.c_int
        self.proxies = [copy(lane.normal_attn) for lane in lanes]
        self.tables = {}
        self.rows = []
        for proxy in self.proxies:
            proxy.fn_hc_comm = self.bind

    def bind(self, arr, cursor, pos, ncp, stride, tokens, merge, eps, fp32,
             hc_eps, rms, rounds, stop, rank, windows, stream):
        if len(arr) != 31 or arr[26] or tokens != 6 or stop != 9 or not cursor:
            raise ValueError("incompatible normal HC descriptor")
        args = pos, ncp, stride, merge, eps, fp32, hc_eps, rms, rounds, rank
        if self.rows and args != self.args:
            raise ValueError("inconsistent attention parameters")
        self.args = args
        self.rows.append(tuple(x or 0 for x in arr) + (cursor,))
        if len(self.rows) < self.count:
            return 0
        key = tuple(self.rows)
        self.rows.clear()
        if key not in self.tables:
            if len({r[31] for r in key}) != self.count:
                raise ValueError("shared cursor")
            if self.overlap:
                # Writes from different lanes may now overlap. Aliases within
                # the same lane (e.g. in-place HC) remain legal.
                owned = set()
                for row in key:
                    current = {row[j] for j in (10, 14, 15, 25, 27, 28, 29, 30, 31) if row[j]}
                    if current & owned:
                        raise ValueError("overlap requires private attention buffers")
                    owned.update(current)
            # Created during warmup. The same graph pointers must be used
            # during capture, including the preceding MoE output buffers.
            self.tables[key] = torch.tensor(key, dtype=torch.int64, device=self.device)
        return self.fn(self.tables[key].data_ptr(), self.count, *args, windows, stream)
