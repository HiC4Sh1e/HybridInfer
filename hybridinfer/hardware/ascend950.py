"""Capture the pure decode operation, leaving page ownership outside the graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch


@dataclass
class _Capture:
    graph: object
    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    stream: object


class TensorGraphs:
    """One entry per batch/layout and execution stream. Use from one scheduler."""

    def __init__(self, operation: Callable, max_graphs: int = 16, *, warm_on_caller: bool = False):
        if max_graphs < 1:
            raise ValueError("max_graphs must be positive")
        self.operation = operation
        self.warm_on_caller = warm_on_caller
        self.max_graphs = max_graphs
        self.entries = {}
        self.captures = self.replays = self.eager_calls = 0

    @torch.inference_mode()
    def __call__(self, *args):
        return self._execute(self.operation, args, None)

    @staticmethod
    def _key(tag, device, current, args):
        return (tag, device, current.npu_stream, tuple((tuple(x.shape), x.dtype) for x in args))

    def _execute(self, run, args, tag):
        ids = args[0]
        if ids.device.type != "npu" or any(x.device != ids.device for x in args):
            raise ValueError("a graph needs all tensors on the same Ascend NPU")
        npu = torch.npu
        current = npu.current_stream(ids.device)
        key = self._key(tag, ids.device, current, args)
        entry = self.entries.get(key)
        if entry is None:
            if len(self.entries) >= self.max_graphs:
                self.eager_calls += 1
                return run(*args)
            inputs = tuple(x.contiguous().clone() for x in args)
            if self.warm_on_caller:
                # Some TP collectives have a default-stream eager path which
                # is also selected during capture, but not on a warmup stream.
                run(*inputs)
            capture_stream = npu.Stream(device=ids.device)
            capture_stream.wait_stream(current)
            with npu.stream(capture_stream):
                for _ in range(3):
                    run(*inputs)
                capture_stream.synchronize()
                graph = npu.NPUGraph()
                with npu.graph(graph, stream=capture_stream):
                    outputs = run(*inputs)
            current.wait_stream(capture_stream)
            entry = _Capture(graph, inputs, outputs, capture_stream)
            self.entries[key] = entry
            self.captures += 1
        else:
            for dst,src in zip(entry.inputs,args):
                dst.copy_(src)
        entry.graph.replay()
        self.replays += 1
        # Scheduler owns its tokens and KV. Subsequent graph replays must
        # not overwrite data held by other requests or the prefix cache.
        return tuple(t.clone() for t in entry.outputs)

class DecodeGraphs(TensorGraphs):
    def __init__(self, decode: Callable, max_graphs: int = 16):
        super().__init__(decode, max_graphs)
        self.decode = decode

    @torch.inference_mode()
    def _block(self, ids, history, valid, steps):
        def run(x, cache, lengths):
            generated = []
            for _ in range(steps):
                x, cache, lengths = self.decode(x, cache, lengths)
                generated.append(x)
            return torch.stack(generated, dim=1), cache, lengths
        return self._execute(run, (ids, history, valid), steps)

    def __call__(self, ids, history, valid):
        tokens, history, valid = self._block(ids, history, valid, 1)
        return tokens[:,0], history, valid

    @torch.inference_mode()
    def decode_many(self, ids, history, valid, count):
        # One graph submission per eight causal steps for fixed-length
        # generation. The single-step graph covers the tail and streaming.
        if count<=0:
            raise ValueError("count must be positive")
        chunks = []
        while count:
            width = 8 if count>=8 else 1
            part, history, valid = self._block(ids, history, valid, width)
            ids = part[:,-1]
            chunks.append(part)
            count -= width
        return (torch.cat(chunks,dim=1) if len(chunks)>1 else chunks[0]),history,valid


def enable_graph(engine, max_graphs: int = 16) -> DecodeGraphs:
    if not isinstance(engine.decode_fn, DecodeGraphs):
        engine.decode_fn = DecodeGraphs(engine.decode_fn, max_graphs)
    return engine.decode_fn
