"""TP8 B1 replay of T=5 and T=6. The scheduler commits pages after verification."""
import torch

from hybridinfer.hardware.ascend950 import TensorGraphs


def finish_tail(network, output):
    # The specialized decoder may return placeholders only while capturing.
    # Materialize all three aux rows as well as the normalized target before
    # sampling. No ModelRunner is present to resolve this deferred work.
    model = getattr(network, "language_model", network).model
    hidden, aux = output
    pending = getattr(model, "_deferred_tail_lmhead_by_ptr", {}).pop(hidden.data_ptr(), None)
    if pending is None:
        return hidden, aux
    from dsv41_kernels.spec_decode import collapse_with_aux
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
    x, residual, post, comb, pre, inputs, placeholders = pending
    result = collapse_with_aux(x, residual, post, comb, pre, inputs, vector_cores=get_vectorcore_num())
    if result is None or len(result[1]) != 3 or len(placeholders) != 3:
        raise RuntimeError("DS41 graph could not resolve deferred target outputs")
    return model.norm(result[0]), result[1]


class TokenExchange(TensorGraphs):
    """Synchronous B1 replay. Only Python ints escape the pinned host buffers."""

    def __init__(self, operation):
        super().__init__(operation, 1, warm_on_caller=True)
        self.host = None

    def exchange(self, values, device):
        if self.host is None:
            src = torch.empty(len(values), device="cpu", pin_memory=True, dtype=torch.int32)
            dst = torch.empty(11, device="cpu", pin_memory=True, dtype=torch.int32)
            self.host = (src, src.numpy(), dst)
        src, view, dst = self.host
        view[:] = values
        stream = torch.npu.current_stream(device)
        entry = self.entries.get(self._key(None, device, stream, (src,)))
        if entry is None:
            # Use the ordinary warmup/capture path when the stream changes.
            tokens, = self(src.to(device))
            return tokens.tolist()
        output, = entry.outputs
        if output.shape != dst.shape or output.dtype != dst.dtype:
            raise RuntimeError("expected five proposals and six target predictions")
        entry.inputs[0].copy_(src, non_blocking=True)
        entry.graph.replay()
        dst.copy_(output, non_blocking=True)
        stream.synchronize()
        self.replays += 1
        return dst.tolist()


class StepGraphs:
    """One immutable rank layout, dynamic positions, history, lengths and page contents."""

    def __init__(self, rank):
        self.rank = rank
        self.queries = {n: torch.tensor([0, n], dtype=torch.int32, device=rank.pages.device)
                        for n in (5, 6)}
        self.stable_inputs = None
        self.offsets = torch.arange(6, dtype=torch.int64, device=rank.pages.device)
        self.noise = torch.full((4,), rank.draft.noise, dtype=torch.int32, device=rank.pages.device)
        self.graphs = {phase: TensorGraphs(op, 1, warm_on_caller=True)
                       for phase, op in (("draft_step", self._draft), ("verify_step", self._verify),
                                        ("round", self._round), ("round_heads", self._round),
                                        ("context", self._context))}
        self.graphs.update(inline=TokenExchange(self._round), inline_heads=TokenExchange(self._round))

    def bind_metadata_inputs(self):
        """Keep the producer cache key stable through warmup and graph capture."""
        if (self.stable_inputs is not None or self.rank.pages.live
                or any(g.entries for g in self.graphs.values())):
            raise RuntimeError("bind metadata buffers once before graph capture")
        pages = self.rank.pages
        self.stable_inputs = (torch.empty(6, device=pages.device, dtype=torch.int64),
                              pages._aligned(6), torch.empty(1, device=pages.device, dtype=torch.int32))

    def _context(self, positions, slots, *aux):
        # Repeated writes during capture touch only six already-committed
        # private rows. Keep the same alignment as the eager row descriptors.
        aligned = torch.nn.functional.pad(slots, (0, 10))[:, :6]
        return self.rank.draft.store(positions, aligned, *aux)

    def _run(self, phase, ids, positions, slots, history=None):
        # TensorGraphs makes its own compact inputs. Restore a 16-wide row
        # stride so the plugin sees the same aligned slot rows as in eager.
        n = ids.numel()
        aligned = torch.nn.functional.pad(slots, (0, 16-n))[:, :n]
        return self.rank._execute(phase, ids, positions, history, self.rank.pages.capacity,
                                  aligned, n, graph_query=self.queries[n])

    def _draft(self, ids, positions, slots):
        return self._run("draft", ids, positions, slots)

    def _verify(self, ids, positions, slots, history):
        return self._run("verify", ids, positions, slots, history)

    def _round(self, packed):
        # A single host update drives both models. Only tensors derived from
        # this input or from stable, rank-owned tables may change on replay.
        depth = self.rank.lookback_depth
        verify_kwargs = {}
        if self.stable_inputs is not None:
            if not (self.rank.inline_context and self.rank.sharded_heads and self.rank.fused_round_io
                    and self.rank.target_metadata is not None):
                raise RuntimeError("stable inputs require the fused target metadata graph")
            verify_kwargs["graph_seq"] = self.stable_inputs[2]
        if self.rank.inline_context and self.rank.sharded_heads and self.rank.fused_round_io:
            from .triton_round import prepare
            positions, slots, inputs, history = prepare(
                packed, self.rank.pages, self.rank.draft.noise, stable=self.stable_inputs)
            anchor = inputs[:1]
        else:
            positions = self.offsets + packed[:1].long()
            anchor = packed[1:2].contiguous().clone()
            history = packed[2:2+depth].clone().view(1, depth)
            slots = self.rank.pages.indexed_slots(positions)
            inputs = torch.cat((anchor, self.noise))
        overrides = packed[-5:]
        proposals, = self.rank._execute("draft", inputs, positions[:5], None, self.rank.pages.capacity,
                                        slots[:, :5], 5, graph_query=self.queries[5])
        # Allow the terminal validation probe to force a rejection without
        # changing the graph's shape. Ordinary requests always pass -1.
        proposals = torch.where(overrides >= 0, overrides, proposals)
        verification = torch.cat((anchor, proposals))
        predicted, *aux = self.rank._execute("verify", verification, positions, history, self.rank.pages.capacity,
                                             slots, 6, graph_query=self.queries[6], **verify_kwargs)
        tokens = torch.cat((proposals, predicted))
        if self.rank.inline_context:
            self.rank.store_candidates(positions, slots, *aux)
            return (tokens,)
        return tokens, positions, slots, *aux

    def round(self, anchor, start, history, *, overrides=None):
        pages = self.rank.pages
        if (start != pages.committed or start < 512 or start+6 > pages.end
                or len(history) != self.rank.lookback_depth or pages.max_step < 6):
            raise ValueError("invalid DSpark round frontier or history")
        overrides = [-1]*5 if overrides is None else overrides
        if len(overrides) != 5 or any(type(t) is not int or not -1 <= t < 129280 for t in overrides):
            raise ValueError("expected five optional verification candidates")
        inputs = [start, anchor, *history, *overrides]
        key = "inline" if self.rank.inline_context else "round"
        if self.rank.sharded_heads:
            key += "_heads"
        if self.rank.inline_context and self.rank.pinned_round:
            values = self.graphs[key].exchange(inputs, pages.device)
            if min(values) < 0 or max(values) >= 129280:
                raise RuntimeError("invalid DS41 round output")
        else:
            packed = torch.tensor(inputs, dtype=torch.int32, device=pages.device)
            tokens, *state = self.graphs[key](packed)
            if not self.rank.inline_context:
                positions, slots, *aux = state
                self.rank.draft.stage((None, aux), positions, slots)
            values = self.rank._read(tokens)
        if self.rank.inline_context:
            self.rank.inline_start = start
        return values[:5], values[5:]

    def run(self, phase, ids, positions, history, slots, logits):
        if phase == "draft" and logits == ids.numel() == 5:
            tokens, = self.graphs["draft_step"](ids, positions, slots)
        elif phase == "verify" and logits == ids.numel() == 6 and history is not None:
            tokens, *aux = self.graphs["verify_step"](ids, positions, slots, history)
            self.rank.draft.stage((None, aux), positions, slots)
        else:
            raise ValueError("step graphs require five draft or six verification rows")
        return self.rank._read(tokens)
