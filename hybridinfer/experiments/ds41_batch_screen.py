"""Ablation study of TP8 multibatch communication and expert tiles."""
from .benchmark_lengths import MIN_OUTPUT, checked_batch
import os
from pathlib import Path

import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import digest, sync
from hybridinfer.backends.tpot41.ascend950.ds41_batch import KERNELS
from .ds41_multi_bench import _agree, prompts_for
from .ds41_page_bench import packet_identity
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls, create, index_modes
from .ds41_timeline import workloads


def index_state(w,b,packets):
    """Read only owned L20 rows plus all eight layers' final exchanged picks."""
    from hashlib import sha256
    h = sha256()
    start = 2*min(w.engine.rank%4,2)
    for lane,(cursor,keep,_) in zip(w.lanes[:b],controls(packets)[-1]):
        st = lane.model.layers[20].attn._state
        width = st["pad"]//8
        pos = int(cursor)-int(keep)
        count = min(width,((pos+69)//64*8+63) & ~63)
        mask = st["allowed"].view(-1)[:6*width].view(6,width)
        h.update(mask[start:start+2,:count].cpu().numpy().tobytes())
        for layer in (2,8,14,20,24,28,32,36):
            h.update(lane.model.layers[layer].attn._state["picks"].cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def run(model_dir, bench):
    mixed = list(workloads(bench.LENGTHS))[-1][1]
    root = Path(os.environ["DS41_CACHE"])
    options = os.environ.get("DS41_OPTIONS", "full")
    variants = tuple(KERNELS)[1:] if options == "full" else tuple(options.split(","))
    select = options in ("select", "rows")
    if options == "rows":
        variants = ("v17", "v18", "v19")
    if (not select and not set(variants) <= KERNELS.keys()) or len(set(mixed)) != 6:
        raise ValueError("invalid ablation or lengths")
    batches = (2, 4, 8)
    cases = [("6K", [6144]*8), ("512K", [524288]*8), ("mixed", mixed)]
    if select:
        cases = [(str(n),[n]*8) for n in bench.LENGTHS if n >= 65536] + [("mixed",mixed)]
        if options == "rows":
            cases.insert(0, ("6K",[6144]*8))
    w = create(dict(model_dir=model_dir, prefill_graph=True,
                    batch_kernel="stock", batch_long_index="v11", variants=("v11", "v14"),
                    mixed_profiles=[mixed[:b] for b in batches]))
    e = w.engine
    try:
        ids = {n: prompts_for(e, bench.make_pattern(e,n), 8) for n in set(mixed)}
        bench.record("screen_ready", variants=variants, reps=bench.REPS, steps=bench.STEPS)
        plans = {}
        for name in variants:
            for b in batches:
                for case, sizes in cases:
                    modes = index_modes(sizes[:b])
                    if select and name not in KERNELS:
                        new = "v17" if name == "select" else name
                        modes = tuple(new if m == "v11" else m for m in modes)
                    plans[case,b,name] = w.capture_index_plan(modes, fusion=name if name in KERNELS else "both")
                sync()
                bench.record("screen_capture", kernel=name, batch=b, free_gib=torch.npu.mem_get_info()[0]/2**30)
        w.unpin()
        for case, sizes in cases:
            prompts = [ids[n][i] for i,n in enumerate(sizes)]
            handles = w.load_prefixes([(root/str(n-128),p[:-128]) for n,p in zip(sizes,prompts)])
            req = dict(prefix_ids=handles,suffix_ids=[p[-128:] for p in prompts],max_new_tokens=MIN_OUTPUT)
            result = w.infer(req,ignore_eos=True)
            ref = list(map(digest,checked_batch(result, len(prompts))))
            bench.record("screen_prompt", output_tokens=MIN_OUTPUT, case=case, inputs=list(map(digest,prompts)),
                         outputs=ref, hits=result["cache_hits"])
            for b in batches:
                order = ["auto", *variants]
                expected = None
                reference = None
                for rep in range(bench.REPS+1):
                    for name in order:
                        inspect = options == "rows" and not rep
                        if inspect:
                            # Poison unowned rows to detect stale L20 mask dependencies.
                            for lane in w.lanes[:b]:
                                lane.model.layers[20].attn._state["allowed"].fill_(-1)
                        pk,ms,_ = w.replay(b,bench.STEPS,plans.get((case,b,name),"auto"))
                        identity,tokens = packet_identity(pk)
                        if inspect:
                            state = index_state(w,b,pk)
                            if reference is None:
                                reference = state
                            mismatches = _agree(e,state != reference)
                            bench.record("screen_index",case=case,batch=b,kernel=name,bad_ranks=mismatches,
                                         digest=state)
                        if expected is None:
                            expected = identity
                        bad = _agree(e,identity != expected)
                        bench.record("screen_decode", case=case,batch=b,kernel=name,rep=rep,ms=ms,
                                     digest=identity,tokens=tokens,bad_ranks=bad)
                    order.reverse()
            for name in variants:
                result = w.infer(dict(req,plan=plans[case,8,name]),ignore_eos=True)
                outputs = list(map(digest,checked_batch(result, len(prompts))))
                bench.record("screen_output", case=case, kernel=name, outputs=outputs,
                             bad_ranks=_agree(e,outputs != ref))
        if select:
            from .ds41_scale_probe import probe
            probe(w,bench)
        bench.record("screen_complete")
    finally:
        w.close()
