"""Single-mode HybridInfer TP8 paired replay, fa1531f or its release integration."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import torch
import torch.distributed as dist

from hybridinfer.core.factory import create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, prefix_hashes, repeat_reference
from hybridinfer.models.ds41 import BASE, digest, validate
from hybridinfer.backends.tpot41.ascend950.ds41 import sync
if __package__:
    from .ds41_inputs import alternate_suffixes, stock_input as comparison_input
    from .ds41_stock_1k import flags
else:
    from ds41_inputs import alternate_suffixes, stock_input as comparison_input
    from ds41_stock_1k import flags

SIZES = (6144, 16384, 65536, 131072, 262144, 524288)


def infer(worker, suffix, limit):
    result = worker.infer(dict(token_ids=suffix, max_new_tokens=limit, fixed_replay=True))
    return result["token_ids"], result["stats"]


@torch.inference_mode()
def run(args):
    def emit(event, **fields):
        if dist.get_rank() == 0:
            row = dict(event=event, mode=args.mode, **fields)
            with args.output.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, separators=(",", ":"))+"\n")
            print(event, args.mode, fields.get("length"), fields.get("rep"),
                  fields.get("ok"), fields.get("tpot_ms"), flush=True)

    start = clock()
    upstream = args.mode in ("stock", "capacity")
    capacity = 524288 if args.mode == "stock" else 526848
    worker = create(dict(model="ds41", backend="tpot41", hardware="ascend950", mode="single",
                         optimized=not upstream and args.mode != "local", model_dir=str(args.model_dir),
                         tpot41_source="upstream" if upstream else "single", max_seq_len=capacity))
    try:
        sync()
        e = worker.runtime
        features = [e._fuse_target_40l, e._fuse_je_draft_chain, e._fuse_verifier_seed,
                    e._fuse_draft_tail_input, e._use_draft_l0_lut, e._use_target_l0_lut,
                    e.target_moe.use_fp32_fn, not e.target_moe.use_bf16_wire,
                    e.target_moe.use_mx8_shared, e.target_moe.use_mx4_direct,
                    e.draft_moe.use_mx4_direct, len(e.npu_graphs) == 2]
        if not all(features):
            raise RuntimeError(f"wrong graph {features}")
        workspace = getattr(e.fused_target_40l, "key_ws", None)
        emit("loaded", workspace_bytes=0 if workspace is None else workspace.numel(),
             audit_keys=args.audit_keys, probes=args.probes, startup_s=(clock()-start)/1e9, ranks=8, graphs=len(e.npu_graphs),
             options=str(getattr(e, "index_options", None)),
             flags={k: v for k,v in os.environ.items() if k.startswith("TPOT41_") and k != "TPOT41_ROOT"},
             output_tokens=args.tokens, repeats=args.repeats, capacity=capacity, lengths=args.lengths)
        session = None
        if args.compare:
            if __package__:
                from .ds41_four_keys import Session
            else:
                from ds41_four_keys import Session
            session = Session(e, args.model_dir)
            session.install("shared", 65536)
            session.install("group", 65536, history="all", history_threshold=132096)
            emit("captured", keys=65536, group=132096)
        if args.audit_keys:
            if __package__:
                from . import ds41_key_audit as keys
            else:
                import ds41_key_audit as keys
            diagnostics = keys.install(e, args.model_dir)
        expected = repeat_reference(args.tokens)
        for length in args.lengths:
            full, archived = comparison_input(args.model_dir, args.tpot41, length)
            ids = full[BASE:]
            if digest(expected[:64]) != archived:
                raise ValueError("repeat pattern differs from archived input control")
            validate(ids, e.cfg.vocab_size, e.journal.cap, extra=args.tokens+16)
            prefix, suffix = ids[:-128], ids[-128:]
            sync()
            t0 = clock()
            worker.load_prefix(args.cache / str(len(prefix)), prefix)
            sync()
            emit("prefix", length=length, install_s=(clock()-t0)/1e9, prompt=digest(full),
                 prefix=digest(prefix), expected=digest(expected))
            variants = ["local", "shared", "group"] if session else [args.mode]
            if args.audit_keys:
                diagnostics.cache = worker.prefix
                if length >= 65536:
                    if not keys.audit_prefill(diagnostics, length, suffix, emit):
                        raise ValueError("sparse prefill picks differ")
                    variants.append("sparse")
            for rep in range(args.repeats+1):
                # Forward/reverse produces a balanced pair order for every contrast.
                for order, name in enumerate(variants if rep % 2 else reversed(variants)):
                    if session:
                        session.use(name)
                    if args.audit_keys:
                        keys.set_sparse(e, name == "sparse")
                    sync()
                    words, data = infer(worker, suffix, args.tokens)
                    ok = words == expected and data["hits"] == length-128
                    emit("request", variant=name, order=order, rep=rep, phase="measure" if rep else "warmup", length=length,
                         hit_rate=data["hits"]/length, ok=ok,
                         first_difference=next((i for i, (a,b) in enumerate(zip(words,expected),1) if a!=b),None),
                         **data)
                    if not ok:
                        raise ValueError("repeated sequence or prefix failed the reference")
            if args.audit_keys:
                keys.set_sparse(e, False)
                keys.audit_decode(diagnostics, length, suffix, emit)
                if length + BASE == e.index_options.position:
                    keys.audit_decode(diagnostics, length, suffix, emit, crossing=True)
                if args.probes and length >= 65536:
                    for tail in alternate_suffixes(args.model_dir, suffix):
                        keys.check_question(diagnostics, worker, suffix, tail, args.tokens, emit)
            if length == 6144 and args.probes:
                for tail in alternate_suffixes(args.model_dir, suffix):
                    sync()
                    words, data = infer(worker, tail, args.tokens)
                    emit("probe", length=length, suffix=len(tail), prompt=digest(full[:-128]+tail),
                         prefix_digests=prefix_hashes(words), first_eos=words.index(e.eos_id) if e.eos_id in words else None, **data)
        emit("completed", ok=True)
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    for field in ("tpot41", "cache", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--mode", choices=("stock", "capacity", "local", "optimized"), required=True)
    p.add_argument("--lengths", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tokens", type=int, choices=(1024,), default=MIN_OUTPUT)
    p.add_argument("--probes", action="store_true")
    p.add_argument("--compare", action="store_true", help="local, shared, group in alternating order")
    p.add_argument("--audit-keys", action="store_true",
                   help="check TP8 diagnostic libraries and pair dense/sparse 128-token prefill")
    args = p.parse_args()
    if args.audit_keys and (args.mode != "optimized" or args.repeats < 3):
        p.error("candidate key audit requires optimized mode and >=3 pairs")
    if args.compare and (args.mode != "local" or args.repeats < 3 or args.probes):
        p.error("resident comparison requires local mode, >=3 pairs and no probes")
    if (args.output.exists() or len(set(args.lengths)) != len(args.lengths)
            or args.tokens < MIN_OUTPUT or args.repeats < 1
            or (args.mode == "stock" and 524288 in args.lengths)):
        p.error("need fresh output, valid lengths and at least 1024 tokens")
    if args.mode in ("stock", "capacity"):
        from hybridinfer.backends.tpot41.sources import check_upstream_capacity
        expected = 524288 if args.mode == "stock" else 526848
        if check_upstream_capacity(args.tpot41, expected) != expected:
            p.error("control sources do not match --mode")
    os.environ["TPOT41_ROOT"] = str(args.tpot41.resolve())
    sys.path.insert(0, os.environ["TPOT41_ROOT"])
    # No inherited experimental overrides in the independent defaults run.
    for key in ("INDEX_KEYS", "INDEX_HISTORY", "INDEX_MIN_POS", "HISTORY_MIN_POS",
                "INDEX_PREFILL", "DRAFT_REQUEST_RESET"):
        os.environ.pop("TPOT41_" + key, None)
    controls = flags("four")
    for obsolete in ("MOE_MX4_SHUP", "MOE_MX8_GATE", "HEAD_MX4"):
        controls.pop("TPOT41_"+obsolete)
    os.environ.update(controls, TPOT41_MOE_BF16_WIRE="0", TPOT41_MOE_FP32_FN="1",
                      TPOT41_DRAFT_L0_LUT="1", TPOT41_TARGET_L0_LUT="1", TPOT41_HC_SHARD="attn")
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env
        os.execve(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                   "--nproc-per-node=8", *sys.argv], _discover_runtime_env())
    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
