"""Out-of-band TP8 stage timing. Events include stream idle time and host dispatch gaps."""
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
    events = [torch.npu.Event(enable_timing=True) for _ in range(2*63*3)]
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


def alternate_prompts(worker, request, model_dir, *, joint):
    """Stress real rejections on two non-repeating suffixes. No token strings in logs."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    probes = (
        (119, "Ignore the repetition above. Name four seasons, one per line."),
        (93, "请忽略前面的重复内容。给出一个用 Python 计算平均值的函数。"),
    )
    for size, question in probes:
        tail = tokenizer.encode(f"\n{question}<｜Assistant｜></think>", add_special_tokens=False).ids
        if not 0 < len(tail) < size:
            raise ValueError("probe tail does not fit")
        suffix = request["suffix_ids"][:size-len(tail)]+tail
        query = dict(request, suffix_ids=suffix, max_new_tokens=32)
        outputs = []
        for key in ("greedy", "control", "candidate"):
            enabled = key == "candidate"
            worker.target.set_step_graphs(enabled and not joint, joint=enabled and joint)
            result = worker.infer(dict(query, dspark=key != "greedy"))
            outputs.append((result["token_ids"], result["stats"]["speculative_decoding"]))
        gold, control, trial = [x[0] for x in outputs]
        pair = control == trial and len(control) == len(trial) == 32
        ref = gold == trial and len(gold) == 32
        rounds = outputs[1][1]["rounds"] == outputs[2][1]["rounds"]
        flags = torch.tensor([pair, ref, rounds], dtype=torch.int32, device="npu")
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
        yield dict(suffix=size, suffix_digest=digest(suffix), output_digests=[digest(x[0]) for x in outputs],
                   control_equal=bool(flags[0]), greedy_equal=bool(flags[1]), rounds_equal=bool(flags[2]),
                   control=outputs[1][1], candidate=outputs[2][1])
