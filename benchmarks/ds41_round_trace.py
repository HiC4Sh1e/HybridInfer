"""Out-of-band TP8 stage timing. Events include stream idle time and host dispatch gaps."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from contextlib import ExitStack
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch

import torch
import torch.distributed as dist

from hybridinfer.models.ds41 import digest


def sample(worker, request, expected):
    """Instrument a warmed-up request without adding a sync at stage boundaries."""
    marks = []
    target = worker.target
    joint = target.round_forward is not None
    # Allocate and initialize timing events outside the measurement.
    events = [torch.npu.Event(enable_timing=True) for _ in range(2*(request["max_new_tokens"]-1)*3)]
    for event in events:
        event.record()
    torch.npu.synchronize()

    def bind(stack, obj, method, stage):
        operation = getattr(obj, method)

        @wraps(operation)
        def wrapped(*args, **kwargs):
            if method == "_forward" and args[0] != "verify":
                return operation(*args, **kwargs)
            begin, end = events[len(marks)*2:len(marks)*2+2]
            begin.record()
            t = perf_counter_ns()
            value = operation(*args, **kwargs)
            elapsed = (perf_counter_ns()-t)/1e6
            end.record()
            marks.append((stage, elapsed, begin, end))
            return value

        stack.enter_context(patch.object(obj, method, wrapped))

    with ExitStack() as stack:
        if joint:
            bind(stack, target, "round_forward", "draft_and_verify")
        else:
            bind(stack, target, "propose", "draft")
            bind(stack, worker, "_forward", "verify")
        bind(stack, target, "commit_context", "commit")
        result = worker.infer(request)
    torch.npu.synchronize()
    rows = result["stats"]["speculative_decoding"]["rounds"]
    count = 2 if joint else 3
    good = digest(result["token_ids"]) == expected and len(marks) == count*len(rows)
    flag = torch.tensor(int(good), device="npu", dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item():
        raise RuntimeError("instrumented round disagrees with reference")
    trace = []
    for i, (stage, wall, start, end) in enumerate(marks):
        trace.append(dict(step=i//count, stage=stage, host_ms=wall, stream_ms=start.elapsed_time(end)))
    return dict(rank=dist.get_rank(), rounds=rows, stages=trace, output_digest=expected)


def alternate_prompts(worker, request, model_dir, *, joint, context=False, heads=False, inline=False, isolate=False):
    """Stress real rejections on two non-repeating suffixes. No token strings in logs."""
    if __package__:
        from .vllm_ds41 import alternate_suffixes
    else:
        from vllm_ds41 import alternate_suffixes
    for suffix in alternate_suffixes(model_dir, request["suffix_ids"]):
        size = len(suffix)
        query = dict(request, suffix_ids=suffix, max_new_tokens=MIN_OUTPUT)
        outputs = []
        for key in ("greedy", "control", "candidate"):
            enabled = key == "candidate"
            worker.target.set_step_graphs(enabled and not joint, joint=enabled and joint,
                                          context=enabled and context, heads=enabled and heads,
                                          inline=enabled and inline)
            result = worker.infer(dict(query, dspark=key != "greedy"))
            outputs.append((result["token_ids"], result["stats"]["speculative_decoding"]))
        gold, control, trial = [x[0] for x in outputs]
        pair = control == trial and len(control) == len(trial) == MIN_OUTPUT
        ref = gold == trial and len(gold) == MIN_OUTPUT
        rounds = outputs[1][1]["rounds"] == outputs[2][1]["rounds"]
        flags = torch.tensor([pair, ref, rounds], dtype=torch.int32, device="npu")
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
        diagnostic = {}
        if not flags[1].item() and flags[0].item():
            split = torch.tensor(int(trial != gold), dtype=torch.int32, device="npu")
            dist.all_reduce(split, op=dist.ReduceOp.MIN)
            if not split.item():
                raise RuntimeError("TP ranks disagree on the alternate probe")
            diagnostic = diagnose_difference(worker, query, gold, control, outputs[1][1]["rounds"], isolate=isolate)
        # Keep testing the original English split once the regression is fixed.
        # Supply the next five greedy tokens and a perturbed future at the
        # identical anchor. Recreate the prefix through T1 on every replay.
        if isolate and size == 119 and flags[1].item():
            worker.target.set_step_graphs(False)
            with patch.object(worker.target, "graphs", {}):
                diagnostic = dict(first_index=None, checked_index=11, greedy_choice=digest(gold[11:12]),
                                  fresh=isolate_target(worker, query, gold[:11], gold[11:16]))
        reference = {}
        if isolate:
            # Test the full answer, not just the one boundary reconstructed
            # by isolate_target. No row-wise override escapes this scope.
            target = worker.target
            network = getattr(target.model, "language_model", target.model).model
            target.set_step_graphs(False)
            with ExitStack() as stack:
                stack.enter_context(patch.object(network, "_specialized_decoder", None))
                stack.enter_context(patch.object(target, "graphs", {}))
                _probe_moe(stack, network.layers[1], None, serial=True)
                check = worker.infer(dict(query, dspark=True))
            answer = check["token_ids"]
            verdict = torch.tensor(int(answer == gold), device="npu", dtype=torch.int32)
            dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
            reference = dict(digest=digest(answer), greedy_equal=bool(verdict.item()),
                             first_difference=next((i for i, (a,b) in enumerate(zip(gold, answer, strict=True))
                                                    if a != b), None),
                             speculation=check["stats"]["speculative_decoding"])
        yield dict(diagnostic=diagnostic, row_reference=reference, suffix=size, suffix_digest=digest(suffix), output_digests=[digest(x[0]) for x in outputs],
                   control_equal=bool(flags[0]), greedy_equal=bool(flags[1]), rounds_equal=bool(flags[2]),
                   control=outputs[1][1], candidate=outputs[2][1])


def diagnose_difference(worker, query, greedy, control, rounds, *, isolate=False):
    """Compare target logits at the first shared-history split, outside timed calls."""
    target = worker.target
    first = next(i for i, (a, b) in enumerate(zip(greedy, control, strict=True)) if a != b)
    decision = dict(first_index=first)
    if first == 0:
        return dict(decision, prefill_split=True)
    delivered = 1
    for step, (start, _, count) in enumerate(rounds):
        if delivered+count > first:
            break
        delivered += count
    row = first-delivered
    decision.update(verification_step=step, row=row)
    propose = target.propose

    original = []

    def altered(anchor, cursor):
        old = propose(anchor, cursor)
        if cursor == start:
            original.append(old)
            return old[:row] + [(t+17) % 129280 for t in old[row:]]
        return old

    # Disable all replay and compare candidates at the same history. Retain
    # only score gaps and token equality, never vocabulary logits.
    target.set_step_graphs(False)
    for variant in ("t1", "t6", "t6_changed_future"):
        obs = []
        chosen = []
        wanted = first if variant == "t1" else step+1
        index = 0 if variant == "t1" else row

        def head(hidden):
            scores = target.model.compute_logits(hidden)
            picked = target._pick(scores, hidden.shape[0], hidden.device)
            if len(chosen) == wanted and dist.get_rank() == 0:
                values = scores[index].float().cpu()
                top2 = values.topk(2).values
                obs.append(dict(top_gap=float(top2[0]-top2[1]),
                                greedy_minus_control=float(values[greedy[first]]-values[control[first]]),
                                score_dtype=str(scores.dtype)))
            chosen.append(picked)
            return (picked,)

        with patch.object(target, "graphs", {}), patch.object(target, "_head", head), \
                patch.object(target, "propose", altered if variant.endswith("future") else propose):
            actual = worker.infer(dict(query, dspark=variant != "t1"))["token_ids"]
        if dist.get_rank() == 0:
            winner = int(chosen[wanted][index])
            decision[variant] = dict(**obs[0], same_history=actual[:first] == greedy[:first],
                                     selects_greedy=winner == greedy[first],
                                     selects_control=winner == control[first],
                                     same_output=actual == (greedy if variant == "t1" else control))
    if isolate and row < 5:
        if len(original) != 1:
            raise RuntimeError("missing verification candidates at split")
        decision["fresh"] = isolate_target(worker, query, greedy[:delivered], original[0], row=row)
        decision["greedy_choice"] = digest(greedy[first:first+1])
        decision["control_choice"] = digest(control[first:first+1])
    return decision


@torch.inference_mode()
def check_local_rows(worker):
    """T1 vs T2..T6 on a real target shard, including five and six shared hits."""
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    network = getattr(worker.target.model, "language_model", worker.target.model).model
    planes = list(moe._routed_planes(network.layers[1].mlp))
    device = planes[0].device
    generator = torch.Generator().manual_seed(4106)
    x = torch.randn((6, 5120), generator=generator).bfloat16().to(device)
    prob = torch.rand((6, 6), generator=generator).softmax(-1).to(device)
    base = torch.tensor([127, 3, 66, 15, 30, 101])
    test_cases = {"interleaved": base + torch.arange(6)[:, None],
                  "same_six": base.repeat(6, 1),
                  "with_zero": torch.stack([(base.roll(i) + i) * torch.tensor([1]*5+[0])
                                            for i in range(6)])}
    stats = {}
    for name, ids in test_cases.items():
        ids = ids.contiguous().to(device)

        def run(start, stop):
            return moe.tp8_fp4_local_moe(x[start:stop], ids[start:stop], prob[start:stop],
                                        planes, False).clone()

        single = torch.cat([run(i, i+1) for i in range(6)])
        for n in range(2, 7):
            diff = (run(0, n).float() - single[:n].float()).abs()
            row_max = diff.amax(-1)
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX)
            stats[f"{name}_{n}"] = row_max.tolist()
    return stats


def _probe_moe(stack, layer, record, *, serial):
    """Benchmark-only attribution. Never replace operator bindings in the serving path."""
    import vllm.distributed as parallel
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    original = moe.forward_tp8_packed_moe
    if serial:
        def independent(module, x, ids):
            if x.shape[0] != 6 or getattr(module, "is_draft_layer", False):
                return original(module, x, ids)
            return torch.cat([original(module, x[i:i+1].clone(),
                                       ids[i:i+1].clone() if ids is not None else None)
                              for i in range(x.shape[0])])
        stack.enter_context(patch.object(moe, "forward_tp8_packed_moe", independent))
        return

    def inspect(module, x, ids):
        if module is not layer.mlp:
            return original(module, x, ids)
        with ExitStack() as inner:
            def wrap(owner, name, key):
                op = getattr(owner, name)

                def observed(*args, **kwargs):
                    if key == "reduce":
                        record("1.reduce.in", args[0])
                    out = op(*args, **kwargs)
                    record("1."+key, out)
                    return out
                inner.enter_context(patch.object(owner, name, observed))

            wrap(module.experts, "_compute_router_logits", "logits")
            wrap(module.experts.routed_experts, "_select_experts", "selection")
            wrap(moe, "tp8_fp4_local_moe", "routed")
            wrap(module.shared_experts, "forward", "shared")
            wrap(parallel, "tensor_model_parallel_all_reduce", "reduce")
            return original(module, x, ids)

    stack.enter_context(patch.object(moe, "forward_tp8_packed_moe", inspect))


@torch.inference_mode()
def isolate_target(worker, query, prefix, future, *, row=0):
    """Rebuild the anchor via T1. Preserve the inputs through the observed row."""
    if not 0 <= row <= 4 or len(future) != 5:
        raise ValueError("expected a verification row with at least one future token")
    from vllm_ascend.models.deepseek_v41.low_latency import executor

    target, pages = worker.target, worker.target.pages
    network = getattr(target.model, "language_model", target.model).model
    layer, group = executor._run_single_layer, executor.try_forward_target_group
    traces = {}
    details = {}
    result = {}
    variants = (("same", future), ("repeat", future),
                ("other", future[:row] + [(t+17) % 129280 for t in future[row:]]))
    for mode in ("specialized", "ordinary", "row_moe"):
        specialized = mode == "specialized"
        for label, candidates in variants:
            ids = worker._prefix + query["suffix_ids"]
            n = len(ids)
            states, components = {}, {}
            key = f"{mode}_{label}"

            def single(*args, **kwargs):
                value = layer(*args, **kwargs)
                states[args[1].layer_idx] = value[0][row].detach().clone()
                return value

            def grouped(*args, **kwargs):
                value = group(*args, **kwargs)
                if value is not None:
                    states[args[2]+value[0]-1] = value[1][row].detach().clone()
                return value

            def record(name, value):
                if isinstance(value, (tuple, list)):
                    for i, tensor in enumerate(value):
                        record(f"{name}.{i}", tensor)
                elif isinstance(value, torch.Tensor) and value.ndim >= 2 and value.shape[0] >= 6:
                    components[name] = value[row].detach().clone()

            def attach(stack, module, name, index=0):
                if module is None:
                    return

                def before(_, args):
                    record(name+".in", args[index])
                    if name.endswith("engram"):
                        record(name+".lookup", args[1])

                def after(_, args, out):
                    record(name+".out", out)

                stack.callback(module.register_forward_pre_hook(before).remove)
                stack.callback(module.register_forward_hook(after).remove)

            def observe(module, inputs, outputs):
                hidden = outputs[0] if isinstance(outputs, tuple) else outputs
                states[module.layer_idx] = hidden[row].detach().clone()

            with worker._exclusive(), worker._lease(n+len(prefix)+5, reuse=True):
                lead = worker._prefill(ids, len(worker._prefix))
                ids.append(lead)
                for _ in range(len(prefix)-1):
                    start = len(ids)-1
                    nxt, = worker._forward("decode", ids, start, start+1, 1)
                    pages.commit(start, 1)
                    ids.append(nxt)
                if ids[n:] != prefix:
                    raise RuntimeError("T1 history reconstruction diverged")
                start = len(ids)-1
                with ExitStack() as stack:
                    if specialized:
                        stack.enter_context(patch.object(executor, "_run_single_layer", single))
                        stack.enter_context(patch.object(executor, "try_forward_target_group", grouped))
                    else:
                        stack.enter_context(patch.object(network, "_specialized_decoder", None))
                        _probe_moe(stack, network.layers[1], record, serial=mode == "row_moe")
                        for item in network.layers:
                            stack.callback(item.register_forward_hook(observe).remove)
                            if item.layer_idx <= 2:
                                attach(stack, item.engram, f"{item.layer_idx}.engram")
                                attach(stack, item.self_attn, f"{item.layer_idx}.attention", 1)
                                attach(stack, item.mlp, f"{item.layer_idx}.mlp")
                    predictions = worker._forward("verify", ids+candidates, start, start+6, 6)
                traces[key] = {i: t.float().cpu() for i, t in states.items()}
                details[key] = {i: t.float().cpu() for i, t in components.items()}
                result[key] = dict(row=row, row_digest=digest(predictions[row:row+1]), checkpoints=sorted(states))
            base = traces[mode+"_same"]
            if label != "same":
                if set(base) != set(states) or not base:
                    raise RuntimeError("incomplete layer checkpoints")
                gaps = {i: float((base[i]-traces[key][i]).abs().max()) for i in sorted(base)}
                refs = details[mode+"_same"]
                if set(refs) != set(components):
                    raise RuntimeError("incomplete component checkpoints")
                result[key]["component_max_abs"] = {i: float((refs[i]-details[key][i]).abs().max())
                                                     for i in refs}
                delta = result[key]["component_max_abs"]
                if delta:
                    maxima = torch.tensor([delta[i] for i in sorted(delta)], dtype=torch.float32, device="npu")
                    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
                    result[key]["worst_rank_max_abs"] = dict(zip(sorted(delta), maxima.tolist()))
                result[key].update(first_change=next((i for i in gaps if gaps[i]), None),
                                   max_abs=gaps, stable_token=result[key]["row_digest"] == result[mode+"_same"]["row_digest"])
    return result
