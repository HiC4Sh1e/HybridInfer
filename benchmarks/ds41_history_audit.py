"""Compare a CPU TP8 history partition against one captured, full native T6.

No raw model weights or token IDs are exported. All ranks check their own
full-precision score planes and compare digests of visible input state.
"""
import hashlib
import numpy as np
import torch
import torch.distributed as dist

from bench.history_partition import verify


def same_rank_digest(values):
    vals = []
    for value in values:
        vals.append(list(hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).digest()))
    local = torch.tensor(vals, dtype=torch.int32, device="npu")
    high = torch.cat([local, -local])
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    a,b = high.cpu().numpy().reshape(2,len(vals),32)
    return np.all(a == -b, axis=1).tolist()


def audit(w, n, emit, samples=(0,1), native=False):
    """Use the diagnostic local graph only, never a compressed score plane."""
    state = w.key_targets["p_local"]
    if state.lib.tp41_candidate_abi() not in (202, 212):
        raise ValueError("six-row history reference only. Use ds41_main29.py --audit-keys for native TP8")
    graph = w.reset(1,"p_local")
    ws = state.key_ws
    passed = True
    for j in range(max(samples)+1):
        graph.enqueue(j)
        packet=graph.read(j)
        keep=int(packet[0,:2].view(np.int32)[1])
        if j not in samples:
            continue
        clock = ws[28*2**20:28*2**20+32768].view(torch.int64).cpu().numpy().reshape(8,64,8)
        order = (20,2,8,14)
        l2_ok = False
        for l in order:
            i=(2,8,14,20).index(l)
            pos = int(clock[i,0,4])
            if not ((clock[i,:,4:6]==pos).all() and (clock[i,:,6]==l).all()):
                raise ValueError("invalid native T6 cursor or layer")
            src = state._indexed.layer_states[l]
            ratio = 2 if l<20 else 1
            width = (pos+6)//ratio
            off = 29*2**20+i*6*527360*4
            x = ws[off:off+6*src.pad*4].view(torch.int32).reshape(6,src.pad)[:,:width].cpu().numpy()
            for r in range(6):
                x[r,(pos+r+1)//ratio:]=-1
            expected = src.picks.reshape(6,512).cpu().numpy()
            mask = src.allowed[:,:(pos+13)//8].cpu().numpy() if l==20 else None
            st = src.attn._state
            iq = st["iq_bf16"].view(torch.int16).cpu().numpy()
            gain = st["gain_f32"][:6].cpu().numpy()
            keys = src.keys[0,:width].view(torch.int16).cpu().numpy()
            local = verify(x,pos,ratio,expected,mask)
            names = ["query","gain","keys","codes","picks"]
            args = [iq,gain,keys,x,expected]
            if l==20:
                names.append("allowed")
                args.append(mask)
            equal = dict(zip(names,same_rank_digest(args)))
            diffs = torch.tensor(local["token_differences"]+local["block_symmetric_difference"],
                                 device="npu",dtype=torch.int32)
            dist.all_reduce(diffs,op=dist.ReduceOp.MAX)
            ds = diffs.cpu().tolist()
            ok = all(equal.values()) and not any(ds)
            passed &= ok
            emit("history",length=n,step=j,pos=pos,layer=l,ranks=8,kept=keep,record_width=width,
                 rank_consensus=equal,max_different_ids=ds[:6],block_symmetric_difference=ds[6:],ok=ok)
            if native and j==0 and ok and (l in (2,20) or l2_ok):
                from bench.history_device import trial
                result=trial(src,pos,ratio,x,expected,mask)
                emit("history_native",length=n,step=j,pos=pos,layer=l,ranks=8,kept=keep,**result)
                if l==2:
                    l2_ok=result["ok"]
                passed &= result["ok"]
    w.engine.reducer.check()
    return passed
