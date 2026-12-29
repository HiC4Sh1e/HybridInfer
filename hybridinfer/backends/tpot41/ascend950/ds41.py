"""Full-model DeepSeek-V4.1 TP8 support for a collective HybridInfer worker.

One scheduler owns all eight ranks. Every rank must receive the same requests
in the same order. The external TPOT41 checkout supplies the model and kernels.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
import torch.distributed as dist

from hybridinfer.models.ds41 import BASE, ROUNDS, digest, validate


CAPACITY = 526336  # Legacy benchmarks keep their original stride and memory footprint.
SERVICE_CAPACITY = 1 << 20
SIZES = (1, 2, 4, 8)
PREFILL_CHUNK = 4096


def check_prefill_chunk(value, *, graph=False):
    if graph:
        from .ds41_prefill_graph import WIDTHS
        if type(value) is not int or value not in WIDTHS:
            raise ValueError("graph prefill_chunk must be 32, 64 or 128")
        return value
    # Do not change the native 128-token math tiles or introduce extra odd C2 tails.
    if type(value) is not int or value <= 0 or value % 128:
        raise ValueError("prefill_chunk must be a positive multiple of 128")
    return value


def sync():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def prefill(e, ids, pos):
    if not ids or pos != e.model.position or pos + len(ids) > e.stop_pos:
        raise ValueError("empty, non-contiguous or oversize prefill")
    x = torch.tensor([ids], dtype=torch.long, device=e.device)
    if x.ndim != 2 or x.size(0) != 1:
        raise ValueError("prefill expects one sequence (B=1)")
    return e._prefill_tokens(x, start_pos=pos)


def _ring_state(e):
    return {"rings": e.journal.rings.clone(), "history": e.model.hash.history.clone(),
            **{f"d{i}": stage.ring.clone() for i, stage in enumerate(e.draft.stages)}}


def _restore_rings(e, state, pos):
    e.journal.rings.copy_(state["rings"])
    e.model.hash.history.copy_(state["history"])
    for i, stage in enumerate(e.draft.stages):
        stage.ring.copy_(state[f"d{i}"])
    e.model.position = e.model.hash.position = e.draft.position = pos
    e.model.shared.clear()
    for layer in e.model.layers:
        a = layer.attn
        a.next_pos, a.batch, a.tail = pos, 1, None


def _bank(e, pos):
    for layer in e.model.layers:
        a = layer.attn
        if a.produce:
            for name in ("kv", "keys"):
                yield f"{name}{a.layer}", getattr(a, name)[:, :pos // a.r]


def model_identity(root):
    """Bind local cache files to the tokenizer, config and weight deployment."""
    h = sha256(b"hybrid-ds41-kv-v1")
    root = Path(root)
    for name in ("tokenizer.json", "inference/config.json"):
        h.update((root / name).read_bytes())
    for f in sorted(root.glob("*.safetensors")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


@dataclass
class PrefixKV:
    """One pinned append-only prefix per engine, plus rank-local disk snapshots.

    Only the mutable rings need a device copy. Speculative writes and prompt
    suffixes start beyond the saved even bank boundary. The worker must call
    invalidate before replacing earlier bank entries.
    """
    engine: object
    identity: str
    tokens: tuple = ()
    state: dict | None = None
    anchor: torch.Tensor | None = None
    generation: int = 0
    prefill_chunk: int = field(default=PREFILL_CHUNK, kw_only=True)
    graphs: object | None = field(default=None, kw_only=True)

    def __post_init__(self):
        check_prefill_chunk(self.prefill_chunk, graph=self.graphs is not None)

    def invalidate(self):
        self.generation += 1
        self.tokens, self.state, self.anchor = (), None, None

    @property
    def pos(self):
        return BASE + len(self.tokens)

    def pin(self, ids, anchor=None):
        pos = BASE + len(ids)
        e = self.engine
        if pos % 2 or pos != e.model.position or not ids:
            raise ValueError("pin requires an even, nonempty prefilled boundary")
        self.generation += 1
        self.tokens = tuple(ids)
        self.state = _ring_state(e)
        self.anchor = None if anchor is None else anchor.clone()

    def match(self, ids):
        n = len(self.tokens)
        return n if self.state is not None and tuple(ids[:n]) == self.tokens else 0

    def restore(self):
        if self.state is None:
            raise RuntimeError("no pinned prefix")
        _restore_rings(self.engine, self.state, self.pos)

    def store(self, directory):
        """Save only occupied rows. Call after pin, outside all timings."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        e = self.engine
        if self.state is None:
            raise RuntimeError("no pinned prefix")
        data = {k: v.to("cpu", copy=True) for k, v in self.state.items()}
        data.update({k: v.to("cpu", copy=True) for k, v in _bank(e, self.pos)})
        if self.anchor is not None:
            data["anchor"] = self.anchor.cpu()
        target = root / f"prefix-{e.rank}.pt"
        tmp = target.with_suffix(".part")
        torch.save(dict(identity=self.identity, rank=e.rank, done=len(self.tokens),
                        hash=digest(self.tokens), state=data), tmp)
        tmp.replace(target)
        sync()
        if e.rank == 0:
            ready = root / "ready.json"
            tmp = ready.with_suffix(".part")
            tmp.write_text(json.dumps(dict(hash=digest(self.tokens), done=len(self.tokens),
                                           identity=self.identity)), encoding="utf8")
            tmp.replace(ready)
        sync()

    def load(self, directory, ids, *, legacy=False, source=None):
        """Load trusted local snapshots only. Reject a mismatch before writes."""
        root = Path(directory)
        e = self.engine
        validate(ids, e.cfg.vocab_size, e.journal.cap)
        if not legacy:
            receipt = json.loads((root / "ready.json").read_text(encoding="utf8"))
            if receipt["identity"] != self.identity or receipt["hash"] != digest(ids) or receipt["done"] != len(ids):
                raise ValueError("unexpected prefill snapshot")
        data = torch.load(root / f"prefix-{e.rank}.pt", map_location="cpu", weights_only=True)
        pos = BASE + len(ids)
        if (not ids or pos % 2 or pos > e.stop_pos or data["done"] != len(ids)
                or data["hash"] != digest(ids) or
                (not legacy and (data["identity"] != self.identity or data["rank"] != e.rank))):
            raise ValueError("KV rank, model or token prefix mismatch")
        state = data["state"]
        anchor = state.get("anchor")
        if anchor is not None and (anchor.shape != (1, 1) or anchor.dtype != torch.long
                                   or not 0 <= int(anchor.item()) < e.cfg.vocab_size):
            raise ValueError("invalid snapshot anchor")
        dst = dict(_bank(e, pos))
        for name, value in {**_ring_state(e), **dst}.items():
            if state[name].shape != value.shape or state[name].dtype != value.dtype:
                raise ValueError("KV shape or dtype mismatch")
        pages = getattr(e.journal, "paged", None)
        if source is not None and (pages is None or legacy or source.state is None
                or self.identity != source.identity or source.tokens[:len(ids)] != tuple(ids)):
            raise ValueError("shared snapshot requires identical leading tokens")
        self.invalidate()
        if source is not None:
            # Causal bank rows match. The shorter prefix needs its OWN window,
            # history, draft rings and anchor from its validated snapshot.
            pages.share_from(source.engine.journal.paged, pos)
        else:
            if pages is not None:
                pages.replace(pos)
            for name, value in dst.items():
                value.copy_(state[name])
        _restore_rings(e, state, pos)
        self.pin(ids, None if anchor is None else anchor.to(e.device))

    def extend(self, ids, progress=None):
        """Compute the missing prefix exactly, in the model's native prefill."""
        e = self.engine
        validate(ids, e.cfg.vocab_size, e.journal.cap)
        if len(ids) % 2:
            raise ValueError("C2 requires an even prefix boundary")
        hit = self.match(ids)
        if hit:
            self.restore()
            if hit == len(ids):
                return hit
        else:
            self.invalidate()
            e._restore_base_1024()
        self.generation += 1
        pages = getattr(e.journal, "paged", None)
        if pages is not None:
            pages.writable(BASE + hit, BASE + len(ids))
        for lo in range(hit, len(ids), self.prefill_chunk):
            hi = min(len(ids), lo + self.prefill_chunk)
            anchor = prefill(e, ids[lo:hi], BASE + lo)
            if progress:
                torch.npu.synchronize()
                progress(hi)
        self.pin(ids, anchor)
        return hit

    def admit(self, ids):
        """Blocking admission used by single-request callers and benchmarks."""
        for _, matched, anchor in self.admit_chunks(ids):
            if anchor is not None:
                return anchor, matched
        raise RuntimeError("prefill ended without a terminal anchor")

    def admit_chunks(self, ids, *, suffix_only=False):
        """Yield (processed prompt tokens, initial cache hit, terminal anchor or None).

        A suspended iterator owns the live scratch state. A new admission or a
        change to the pinned prefix invalidates it, including a full cache hit.
        """
        e = self.engine
        ids = tuple(ids)
        validate(ids, e.cfg.vocab_size, e.journal.cap)
        budget = check_prefill_chunk(self.prefill_chunk, graph=self.graphs is not None)
        if suffix_only:
            if self.state is None or not self.tokens:
                raise ValueError("suffix requires an installed prefix")
            matched = len(self.tokens)
            if BASE + matched + len(ids) > e.stop_pos:
                raise ValueError("suffix exceeds KV capacity")
        else:
            matched = self.match(ids)
        offset = matched if suffix_only else 0
        total = len(ids) + offset
        self.generation += 1
        if matched == total and self.anchor is not None:
            self.restore()
            yield matched, matched, self.anchor.clone()
            return
        if matched and matched < total:
            self.restore()
        else:
            self.invalidate()
            e._restore_base_1024()
            matched = 0
        generation = self.generation
        pages = getattr(e.journal, "paged", None)
        if pages is not None:
            pages.writable(BASE + matched, BASE + total)
        for lo in range(matched, total, budget):
            if generation != self.generation:
                raise RuntimeError("prefix bank changed during chunked prefill")
            end = min(lo + budget, total)
            block = ids[lo-offset:end-offset]
            if self.graphs is not None and end - lo == budget:
                anchor = self.graphs(e, block, BASE + lo, end == total)
            else:
                anchor = prefill(e, block, BASE + lo)
            # TPOT41 returns a candidate even for a partial prompt. Never seed
            # decode from it or feed it into the next chunk.
            yield end, matched, anchor if end == total else None


def open_engine(model_dir, capacity=CAPACITY, *, native_profile=None):
    if not dist.is_initialized() or dist.get_world_size() != 8 or dist.get_backend() != "hccl":
        raise RuntimeError("initialize eight HCCL ranks first")
    if not 17920 <= capacity <= SERVICE_CAPACITY or capacity % 2048 and capacity != 17920:
        raise ValueError("unsupported KV capacity")
    if native_profile is not None:
        # Historical 5-kernel experiments supply their own checkout on PYTHONPATH.
        from engine import TPOTEngine
        from .tpot41_profiles import startup
        with startup(native_profile):
            return TPOTEngine(str(model_dir), max_seq_len=capacity)
    from ..sources import engine_class
    TPOTEngine = engine_class("batch")
    from engine.megamla import validate_config
    from engine.checkpoint import load_config
    validate_config(load_config(model_dir, max_seq_len=capacity))
    return TPOTEngine(str(model_dir), max_seq_len=capacity)


def set_plan(e, name):
    """Change only future captures. Existing device graphs are immutable."""
    variants = {"tp8": 0, "rows": 3, "v11": 11, "v13": 13, "v17": 17, "v18": 18, "v19": 19}
    if name not in variants:
        raise ValueError("unsupported decode plan")
    if name == "v17" and not hasattr(e.indexed_attn.lib, "ds41_index_select_workers"):
        raise ValueError("V17 requires a 30-worker select build")
    if name in ("v18","v19") and not hasattr(e.indexed_attn.lib, "ds41_local_allow_rows"):
        raise ValueError("V18 and V19 require an L20 row-sharded build")
    e.indexed_attn.local_variant = variants[name]
    e.indexed_attn.paired = frozenset()
    e.indexed_attn.wide = False


def _capture(e):
    def reset():
        e._restore_base_1024()
        e._seed_graph_state(BASE, e.base_anchor)
        sync()
    reset()
    e._graph_step_body()
    reset()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=e.stream):
        e._graph_step_body()
    reset()
    e.reducer.check()
    return graph


def capture_variants(e, modes):
    """Capture opt-in index kernels without changing the TP8 reference."""
    extra = {}
    try:
        for name in modes:
            if name not in ("v6", "v7", "v11", "v12", "v13", "v14", "v15", "v16", "v19", "overlap"):
                raise ValueError("unknown local index variant")
            set_plan(e, "tp8")
            if name == "v19":
                set_plan(e, name)
                extra[name] = _capture(e)
            elif name == "overlap":
                from copy import copy
                standard = e.indexed_attn
                fast = copy(standard)
                fast.local_variant = 13
                mixed = copy(fast)
                def local(hc, attn, *args, **kwargs):
                    use_fast = attn.layer != 20
                    return (fast if use_fast else standard).run_fused_hc(hc, attn, *args, **kwargs)
                mixed.run_fused_hc = local
                try:
                    e.indexed_attn = mixed
                    extra[name] = _capture(e)
                finally:
                    e.indexed_attn = standard
            else:
                e.indexed_attn.local_variant = int(name[1:])
                extra[name] = _capture(e)
    finally:
        set_plan(e, "tp8")
    return extra


def capture_single(e, *, probe=False, variants=()):
    """Capture the local O projection and distributed row scoring variant."""
    e.indexed_attn.prepare_pairs(e.model, e.reducer)
    set_plan(e, "rows")
    graphs = {"tp8": e.npu_graph, "rows": _capture(e)}
    set_plan(e, "tp8")
    if probe:
        # C2 has half as many keys as L24-36. Test limiting communication to
        # the four longest scans while retaining the original L20 candidates.
        from copy import copy
        original = e.indexed_attn
        split = copy(original)
        split.local_variant = 3
        hybrid = copy(original)
        def fused(hc, attn, *args, **kwargs):
            impl = split if attn.layer in (24, 28, 32, 36) else original
            return impl.run_fused_hc(hc, attn, *args, **kwargs)
        hybrid.run_fused_hc = fused
        try:
            e.indexed_attn = hybrid
            graphs["reindex"] = _capture(e)
        finally:
            e.indexed_attn = original
    graphs.update(capture_variants(e, variants))
    return graphs
