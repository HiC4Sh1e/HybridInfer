"""Synthetic B2 stress test. Check the paired MoE path separately from token parity."""
import numpy as np
import torch
import torch.distributed as dist

from hybridinfer.backends.tpot41.ascend950.ds41 import sync
from hybridinfer.backends.tpot41.ascend950.ds41_moe import NativeTiles


def inputs(seed, rows):
    rng = torch.Generator().manual_seed(seed)
    for _ in range(2):
        def sample(d):
            return torch.randn(rows,1,d,generator=rng).repeat(6//rows,1,1)
        h = (sample(4*5120)*.1).reshape(6,1,4,5120).bfloat16()
        attn = (sample(5120)*.03).reshape(1,6,5120)
        pre = torch.full((6,1,4),.25)
        post = torch.full((6,1,4),.5)
        comb = torch.eye(4).expand(6,1,4,4).contiguous()
        yield h,attn,pre,post,comb


def errors(ref, result):
    a,b = ref.astype(np.float64),result.astype(np.float64)
    diff = np.abs(a-b)
    denom = max(float(np.square(a).sum()),1e-24)
    return [float(np.count_nonzero(diff)/diff.size), float(diff.max()),
            float(np.sqrt(np.square(diff).sum()/denom))]


@torch.inference_mode()
def probe(worker,bench):
    e = worker.engine
    sync()
    runners = [NativeTiles(e.target_moe,2,variant=k) for k in range(2)]
    for case,rows in (("same",6),("overlap",2),("independent",6)):
        results = []
        for i in range(40):
            args = [tuple(t.to(e.device) for t in row) for row in inputs(4100+i,rows)]
            if case=="same":
                args[1] = args[0]
            ids = e.target_moe.layers[i][0]["ids"]
            snapshots = []
            for op in runners:
                op(i,args)
                # Read before the next call can reuse IDs and scratch.
                snapshots.append((ids.cpu().numpy().copy()[:,:6],
                                  op.storage["out"].cpu().numpy().copy()))
            ref,base = snapshots[0]
            row = [int(np.unique(ref).size)]
            for route,out in snapshots[1:]:
                row.extend([int(not np.array_equal(ref,route)),*errors(base,out)])
            results.append(row)
        bench.healthy(e)
        local = torch.tensor(results,device=e.device,dtype=torch.float32)
        dist.all_reduce(local,op=dist.ReduceOp.MAX)
        bench.record("scale_numerics",case=case,
                     columns=["experts","wire_route_changed","wire_different_fraction",
                              "wire_max_abs","wire_relative_l2"],
                     layers=local.cpu().tolist())
