"""B1 segmented NPUGraph prefill. Each graph owns one layer's fixed-shape work."""
import time

import torch
import torch.distributed as dist

from .ds41_prefill import _PrefillMoE, _layer


WIDTHS = (32, 64, 128)


class PrefillGraphs:
    """One capture stream, one active request. Dynamic KV addresses stay outside."""
    def __init__(self, engine):
        self.owner = engine
        self.buffers = {}
        self.graphs = {}
        self.capture_ms = {}

    def _run(self, i, values):
        width = values[0].size(1)
        if width not in self.buffers:
            self.buffers[width] = (
                _PrefillMoE(self.owner.target_moe, 1, tokens=width),
                tuple(torch.empty_like(v, memory_format=torch.contiguous_format) for v in values))
        moe, inputs = self.buffers[width]
        for dest, src in zip(inputs, values, strict=True):
            if dest.shape != src.shape or dest.dtype != src.dtype:
                raise ValueError("prefill graph input changed")
            dest.copy_(src)
        key = width, i
        if key not in self.graphs:
            layers = self.owner.model.layers
            def body():
                h, out, pre, post, comb = moe(i, *inputs)
                # Fold the next residual, Sinkhorn and normalization into the graph
                # unless that boundary injects dynamic Engram values.
                if i + 1 < len(layers) and layers[i+1].engram is None:
                    return _layer(layers[i+1], h, pre, (out, post, comb), None)
                return h, out, pre, post, comb

            start = time.perf_counter()
            body()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self.owner.stream):
                outputs = body()
            self.graphs[key] = graph, outputs
            self.capture_ms[key] = (time.perf_counter() - start) * 1000
        graph, outputs = self.graphs[key]
        graph.replay()
        return outputs

    def __call__(self, e, ids, pos, final):
        from engine.backbone import lookup_engrams_prefill

        t = len(ids)
        if (t not in WIDTHS or e.model.position != pos or pos + t > e.stop_pos
                or e.target_moe is not self.owner.target_moe
                or torch.npu.current_stream(e.device) != self.owner.stream):
            raise ValueError("invalid B1 graph, position or stream")
        model = e.model
        tokens = torch.tensor([ids], device=e.device, dtype=torch.long)
        hashes = model.hash.compute_prefill(tokens, pos)
        embeds = iter(lookup_engrams_prefill(model.engrams, hashes))
        h = model.embed_prefill(tokens).unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        pre = model.onehot.expand(1, t, 4).contiguous()
        taps = []
        for i, layer in enumerate(model.layers):
            if not i or layer.engram is not None:
                pending = None if not i else (out, post, comb)
                embedding = next(embeds) if layer.engram is not None else None
                h, x, pre, post, comb = _layer(layer, h, pre, pending, embedding)
            else:
                x = out
            if i >= 37:
                taps.append(h.float().mean(dim=2).to(torch.bfloat16))
            attention = layer.attn.forward_prefill(x, pos)
            h, out, pre, post, comb = self._run(i, (h, attention, post, comb, pre))
        e.draft.seed_prefill(torch.cat(taps, dim=-1), pos)
        model.position = pos + t
        if not final:
            return None
        last = model.layers[-1].f.head_input_ref(h, out, post, comb, pre, model.norm)
        pair = e.spec_ops.vocab_top1(last.contiguous(), model.head, model.vocab_start)
        dist.all_gather_into_tensor(e._recv_pairs_1, pair)
        return e.spec_ops.vocab_pick(e._recv_pairs_1).view(1, 1)
