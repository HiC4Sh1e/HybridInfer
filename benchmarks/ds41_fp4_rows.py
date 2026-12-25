"""TP8 independent local expert check with synthetic weights, run via torchrun."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from dsv41_kernels.moe.tp8_fp4_runner import TARGET_EXPERTS, N_UP, H, KP, TP8FP4MoERunner, FP4MoEWeights


def main(directory):
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8:
        raise RuntimeError("expected eight local ranks")
    torch.npu.set_device(rank)
    gen = torch.Generator().manual_seed(4106+rank)

    def plane(n):
        return torch.randint(0, 256, (n,), generator=gen, dtype=torch.uint8).to("npu")

    def scale(n):
        return torch.full((n,), 119, dtype=torch.uint8, device="npu")

    n = TARGET_EXPERTS*H
    weights = FP4MoEWeights(plane(n*N_UP//2), scale(n*N_UP//32), plane(n*KP//2), scale(n*KP//32))
    runner = TP8FP4MoERunner()
    x = torch.randn((6, 5120), generator=gen).bfloat16().to("npu")
    prob = torch.rand((6, 6), generator=gen).softmax(-1).to("npu")
    base = torch.tensor([127, 3, 66, 15, 30, 101])
    directory.mkdir(exist_ok=True, parents=True)
    with (directory/f"row{rank}.jsonl").open("x", encoding="utf8") as log:
        for name, ids in (("interleaved", base+torch.arange(6)[:, None]), ("shared", base.repeat(6, 1)),
                          ("period4", base+torch.arange(6)[:, None] % 4)):
            ids = ids.contiguous().to("npu")

            def run(i, j):
                return runner.run_local(x[i:j], ids[i:j], prob[i:j], weights)

            ref = torch.cat([run(i, i+1).clone() for i in range(6)])
            errors = [(run(0, j).float()-ref[:j].float()).abs().max().item() for j in range(2, 7)]
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            for _ in range(3):
                run(0, 6)
            begin.record()
            for _ in range(40):
                run(0, 6)
            end.record()
            torch.npu.synchronize()
            out = dict(case=name, rank=rank, max_abs=errors, t6_us=begin.elapsed_time(end)*25,
                       ref_norm=ref.float().norm().item())
            print(json.dumps(out), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
