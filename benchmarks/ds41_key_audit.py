"""Untimed native two-row T6 checks for the DS41 single-request runner."""
from contextlib import ExitStack
from unittest.mock import patch

from hybridinfer.models.ds41 import digest

import numpy as np
import torch
import torch.distributed as dist

if __package__:
    from .ds41_four_keys import BASE, LAYERS, Session, compare_shadow, one_probe, reduce_max
else:
    from ds41_four_keys import BASE, LAYERS, Session, compare_shadow, one_probe, reduce_max


def install(engine, model_dir):
    # Session.local always points at the original serving graph (shared here).
    session = Session(engine, model_dir)
    gate = engine.index_options.position
    for name in ("p_local", "p_l24", "p_shared"):
        session.install(name, gate)
    session.install("p_group", gate, history="all", history_threshold=engine.index_options.history_position)
    return session


def _arm(session, name, suffix, sample):
    session.use("local")
    session.prepare(suffix)
    return one_probe(session, "p_"+name, sample, sources=True)[0]


def _paths(image, name, options):
    """Test the live gate at each step, including mid-request transitions."""
    for path, (packet, _, _) in zip(image["paths"], image["track"], strict=True):
        pos = int(packet[:2].view(np.int32)[0])
        compact = pos >= options.position and name != "local"
        history = pos >= options.history_position and name == "group"
        layers = (24,) if name == "l24" else LAYERS[4:]
        expected = [2 if history and li < 24 else int(compact and li in layers) for li in LAYERS]
        if path != expected:
            return False
    return True


def audit_decode(session, length, suffix, emit, *, crossing=False):
    sample = 1 if crossing else 0
    options = session.engine.index_options
    if crossing:
        suffix = suffix[:-1]
    ref = _arm(session, "local", suffix, sample)
    arms = ["shared"] if crossing else ["local", "l24", "shared", "shared", "group"]
    for name in arms:
        item = _arm(session, name, suffix, sample)
        diff, codes = compare_shadow(ref, item)
        diff += reduce_max([int(not np.array_equal(a, b)) for a, b in zip(ref["source"], item["source"], strict=True)]
                           + [int(not _paths(x, mode, options)) for x, mode in ((ref, "local"), (item, name))]
                           + [sum(not np.array_equal(a, b) for a, b in zip(ref["tails"], item["tails"], strict=True))])
        # Counts differ across the three row groups. Sum exactly what each rank compared.
        counts = torch.tensor([codes, item["gathered"], item["union"], item["padded"],
                              item["rolled"], item["restored"]],
                              device="npu", dtype=torch.int64)
        dist.all_reduce(counts)
        checked, keys, union, padded, rolled, restored = counts.cpu().tolist()
        crossed = item["paths"][0][-1] == 0 and item["paths"][sample][-1] == 1
        ok = not any(diff) and checked > 0 and (not crossing or crossed)
        emit("key_audit", length=length, variant=name, steps=len(item["track"]), sample=sample,
             crossing=crossing, pos=item["pos"], active=item["active"], compared_codes=checked,
             key_records=keys, union_blocks=union, padded_blocks=padded, differences=diff, ok=ok,
             kept=int(item["target"][:2].view(np.int32)[1]), rolled=rolled, restored=restored)
        if not ok:
            raise ValueError("T6 probe differs from local")
    session.use("local")


def audit_prefill(session, length, suffix, emit, *, question=0):
    """Compare all ordered indices and prove the sparse path really ran."""
    from engine import backbone
    consumers = [session.engine.model.layers[i].attn for i in LAYERS[4:]]
    indices, sizes = [], []
    original = backbone.candidate_scores

    def observe(fn):
        def wrap(*args, **kwargs):
            result = fn(*args, **kwargs)
            indices.append(result.cpu().numpy().copy())
            return result
        return wrap

    def counted(q, *args, **kwargs):
        sizes.append(q.size(1))
        return original(q, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(backbone, "candidate_scores", counted))
        for a in consumers:
            stack.enter_context(patch.object(a, "_select", observe(a._select)))
        session.prepare(suffix)
        for a in consumers:
            stack.enter_context(patch.object(a, "candidate_prefill", True, create=True))
        session.prepare(suffix)
    if reduce_max([int(len(indices) != 8 or sum(sizes) != 4*128
                       or any(x.size != 128*512 for x in indices))])[0]:
        raise ValueError("missing sparse prefill or incomplete selection")
    diffs = reduce_max([int(np.count_nonzero(a != b)) for a, b in zip(indices[:4], indices[4:])])
    emit("prefill_indices", length=length, question=question, diff=diffs, ids_per_rank=4*128*512,
         tile_rows=max(sizes), products=len(sizes), ok=not any(diffs))
    return not any(diffs)


def set_sparse(engine, enabled):
    for li in LAYERS[4:]:
        engine.model.layers[li].attn.candidate_prefill = enabled


def check_question(session, worker, suffix, tail, limit, emit):
    """Keep the miss at exactly 128 tokens so the B1 prefill experiment is exercised."""
    aligned = suffix[:len(suffix)-len(tail)] + tail
    length = len(worker.prefix.tokens) + len(aligned)
    if not audit_prefill(session, length, aligned, emit, question=len(tail)):
        raise ValueError("different sparse prefill indices on a question")
    responses = []
    try:
        for sparse in (False, True):
            set_sparse(worker.runtime, sparse)
            result = worker.infer(dict(token_ids=aligned, max_new_tokens=limit, fixed_replay=True))
            stats = result["stats"]
            responses.append((result["token_ids"], stats["speculative_decoding"]["rounds"], stats["hits"]))
    finally:
        set_sparse(worker.runtime, False)
    words, rounds, hits = responses[0]
    ok = responses[0] == responses[1] and hits == length-128 and len(words) == limit
    emit("sparse_probe", length=length, question=len(tail), ok=ok, hits=hits, tokens=len(words),
         suffix_digest=digest(aligned), output_digest=digest(words), trajectory=digest(rounds))
    if not ok:
        raise ValueError("non-repeating output or acceptance mismatch")
