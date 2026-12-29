"""Greedy TP8 vocab sharding for one DS41 verification round, no sampler state."""
import torch


def _window(owner, hidden):
    from vllm_ascend.models.deepseek_v41.low_latency.spec_decode import _lmhead_ok, tp8_window

    ctx = tp8_window(hidden)
    if ctx is None or not _lmhead_ok(owner.logits_processor, owner.lm_head):
        raise RuntimeError("sharded_heads needs DS41 TP8 UB memory and a plain BF16 vocabulary head")
    return ctx


def _project(owner, hidden, *, greedy):
    from dsv41_kernels.spec_decode import try_tp8_lmhead_projection

    out = try_tp8_lmhead_projection(hidden.contiguous(), owner.lm_head.weight,
                                    greedy=greedy, cache_owner=owner.lm_head)
    if out is None:
        raise RuntimeError("DS41 TP8 projection is unsupported or was not warmed before capture")
    return out


def _mix(owner, parts, *, greedy, inputs=None, outputs=None):
    from dsv41_kernels.spec_decode import try_tp8_mix_lmhead_projection

    norm = owner.model.norm
    result = try_tp8_mix_lmhead_projection(
        *parts, norm.weight, float(norm.variance_epsilon), owner.lm_head.weight,
        aux_inputs=inputs, aux_outputs=outputs, greedy=greedy, cache_owner=owner.lm_head)
    if result is None:
        raise RuntimeError("DS41 MIX tail requires a warmed specialization and contiguous TP8 weights")
    return result


def draft_forward(owner, ids, positions):
    model = owner.model
    previous = getattr(model, "_defer_tail_lmhead", False)
    model._defer_tail_lmhead = True
    try:
        hidden = owner(input_ids=ids, positions=positions, inputs_embeds=None)
        return draft(owner, hidden, ids[:1], positions)
    finally:
        model._defer_tail_lmhead = previous
        model._pending_tail_lmhead = None


def draft(owner, hidden, anchor, positions):
    from dsv41_kernels.spec_decode import prepare_markov_weights_cached, run_tp8_dspark_markov_chain

    ctx = _window(owner, hidden)
    head = owner.model.markov_head
    weights = prepare_markov_weights_cached(head.markov_w1.weight, head.markov_w2.weight, ctx.rank,
                                            hidden.device, cache_owner=head)
    if weights is None:
        raise RuntimeError("DS41 Markov weights could not be prepared")
    pending = getattr(owner.model, "_pending_tail_lmhead", None)
    if pending is not None:
        local, _, _ = _mix(owner, pending[:5], greedy=False)
    else:
        local, _ = _project(owner, owner.model.norm(hidden), greedy=False)
    # Greedy B1 has one slot, no persistent logits cache, no RNG or temperatures.
    mapping = anchor.new_zeros(5, dtype=torch.int32)
    tokens = anchor.new_empty(5, dtype=torch.int32)
    run_tp8_dspark_markov_chain(local, *weights, mapping, positions, anchor, tokens, ctx)
    return (tokens,)


def winners(peers):
    """FP32 score and shard-local ID for eight tiles per row, rank-major.

    The first maximum wins, in increasing rank then tile order. Keep all six
    predictions so acceptance, stop handling and KV commits stay in HybridInfer.
    """
    pairs = peers.reshape(8, 6, 8, 2).transpose(0, 1).reshape(6, 64, 2)
    index = pairs[:, :, 0].contiguous().argmax(-1, keepdim=True)
    local = pairs[:, :, 1].contiguous().gather(1, index)
    return (local.int() + (index.int() // 8) * 16160).reshape(6)


def verify(network, output, *, fused=False):
    owner = getattr(network, "language_model", network)
    hidden, aux = output
    ctx = _window(owner, hidden)
    pending = getattr(owner.model, "_deferred_tail_lmhead_by_ptr", {}).pop(hidden.data_ptr(), None)
    if pending is not None:
        _, pairs, aux = _mix(owner, pending[:5], greedy=True, inputs=pending[5], outputs=pending[6])
    else:
        # The target hands off raw MHC states only while capturing. Prime
        # the shape with scratch data on the actual warmup stream first.
        if not torch.npu.is_current_stream_capturing():
            residual = hidden.new_zeros((6, 4, 5120))
            post = hidden.new_zeros((6, 4), dtype=torch.float32)
            comb = hidden.new_zeros((6, 4, 4), dtype=torch.float32)
            _mix(owner, (hidden.contiguous(), residual, post, comb, post), greedy=True,
                 inputs=(residual,)*3, outputs=[hidden.new_empty((6, 5120)) for _ in range(3)])
        _, pairs = _project(owner, hidden, greedy=True)
    if len(aux) != 3:
        raise RuntimeError("missing DS41 auxiliary states")
    peers = ctx.all_gather_dim(pairs, dim=0)
    if fused:
        from .triton_round import select
        return select(peers), *aux
    return winners(peers), *aux
