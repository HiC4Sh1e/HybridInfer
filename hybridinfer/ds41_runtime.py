"""Collective DeepSeek worker. All ranks call the same methods in lockstep."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from .ds41 import (BASE, CAPACITY, PREFILL_CHUNK, ROUNDS, SIZES, PrefixKV, capture_single,
                   check_prefill_chunk, digest, model_identity,
                   open_engine, set_plan, sync, validate, _ring_state, _restore_rings)
from .ds41_batch import prepare_batch, batch_step
from .ds41_slots import fork_lane, copy_prefix


@dataclass(frozen=True)
class PrefillProgress:
    """Host-side scheduling progress. Counts exclude the permanent system prefix."""
    slot: int
    cache_hits: int
    chunk_tokens: int
    processed: int
    remaining: int
    batch_ready: bool


def _serial_prefill(mode):
    """Keep legacy request dictionaries usable without enabling grouped kernels."""
    if mode in ("paired", "strict"):
        warnings.warn(f"prefill mode {mode!r} is disabled; using serial (B=1)",
                      UserWarning, stacklevel=3)
    elif mode != "serial":
        raise ValueError("expected serial prefill (B=1)")
    return "serial"


def controls(pk):
    """Decode the three packed int32 counters in the native int64 packet."""
    return pk[..., :2].copy().view("<i4")[..., :3]


def single_plan(length, available=()):
    """Empirical dispatch by user length, excluding the permanent system prefix."""
    if 6144 <= length <= 16384:
        for name in ("v14", "v13"):
            if name in available:
                return name
    if length < 65536:
        return "tp8"
    if "v11" in available:
        return "v11"
    if 131072 <= length < 262144:
        return "reindex"
    return "rows"


def batch_plan(lengths, fusion):
    if not lengths:
        raise ValueError("empty batch")
    if fusion != "adaptive":
        return fusion
    if all(6144 <= n <= 16384 for n in lengths):
        return "both_v13"
    if min(lengths) >= 65536:
        return "both_v11"
    return "both"


class _Graph:
    def __init__(self, owner, graph, packets):
        self.graph = graph
        self.packets = packets
        self.dev = torch.empty((2, *packets.shape), dtype=packets.dtype, device=owner.device)
        self.host = torch.empty(self.dev.shape, dtype=packets.dtype, pin_memory=True)
        self.owner = owner

    def enqueue(self, step):
        e = self.owner
        i = step % 2
        self.graph.replay()
        self.dev[i].copy_(self.packets)
        e.g_pkt_ready[i].record(e.stream)
        with torch.npu.stream(e.d2h_stream):
            e.d2h_stream.wait_event(e.g_pkt_ready[i])
            self.host[i].copy_(self.dev[i], non_blocking=True)
            e.g_pkt_copied[i].record(e.d2h_stream)

    def read(self, step):
        i = step % 2
        self.owner.g_pkt_copied[i].synchronize()
        return self.host[i].numpy().copy()


def _capture(lanes, mode, shared_embed=True, fusion="none"):
    e = lanes[0]
    modes = (mode,) * len(lanes) if isinstance(mode, str) else tuple(mode)
    for lane, plan in zip(lanes, modes, strict=True):
        set_plan(lane, plan)
    prepare_batch(lanes)
    packets = torch.empty((len(lanes), 10), dtype=torch.int64, device=e.device)

    def reset():
        for lane in lanes:
            lane._restore_base_1024()
            lane._seed_graph_state(BASE, lane.base_anchor)
        sync()

    def step():
        batch_step(lanes, shared_embed=shared_embed, fusion=fusion)
        torch.cat([lane.g_out_pkt for lane in lanes], out=packets.view(-1))

    reset()
    step()
    sync()
    e.reducer.check()
    reset()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=e.stream):
        step()
    reset()
    e.reducer.check()
    return _Graph(e, graph, packets)


class DeepSeekBatch:
    """Single-request prefill followed by fixed-batch TP8 decode.

    A prefill fork owns a private mutable journal until the next admission.
    Model weights, packed experts and the TP8 transport stay resident.
    """

    @torch.inference_mode()
    def __init__(self, engine, cache, singles, sizes=SIZES, batch_mode="tp8", on_capture=None,
                 *, shared_embed=None, comparison=False, fusion="none", batch_prefill="serial"):
        if (not sizes or any(type(b) is not int or b not in SIZES for b in sizes)
                or cache.engine is not engine or cache.state is not None):
            raise ValueError("capture before pinning KV, with sizes in 1,2,4,8")
        self.engine, self.cache = engine, cache
        self.graphs = {(1, mode): _Graph(engine, g, engine.g_out_pkt.view(1, 10))
                       for mode, g in singles.items()}
        self.batch_mode = batch_mode
        if fusion not in ("none", "moe", "attention", "both", "adaptive"):
            raise ValueError("unknown fusion plan")
        if fusion == "adaptive" and batch_mode != "tp8":
            raise ValueError("adaptive fusion requires the TP8 reference graph")
        self.batch_prefill = _serial_prefill(batch_prefill)
        self.fusion = fusion
        self.lanes = [engine]
        self._clear_prefixes()
        self.starts = []
        engine._restore_base_1024()
        for b in sorted(set(sizes) - {1}):
            while len(self.lanes) < b:
                self.lanes.append(fork_lane(engine))
            use_shared = b >= 4 if shared_embed is None else shared_embed
            self.graphs[b, batch_mode] = _capture(self.lanes, batch_mode, use_shared)
            if fusion == "adaptive":
                for index in ("tp8", "v13", "v11"):
                    name = "both" if index == "tp8" else f"both_{index}"
                    self.graphs[b, name] = _capture(self.lanes, index, use_shared, "both")
            elif fusion != "none":
                self.graphs[b, fusion] = _capture(self.lanes, batch_mode, use_shared, fusion)
            if comparison:
                self.graphs[b, "alternate"] = _capture(self.lanes, batch_mode, not use_shared)
            if on_capture:
                on_capture(b)
        for lane in self.lanes:
            set_plan(lane, "tp8")

    def health(self):
        return self.engine is not None

    def _clear_prefixes(self):
        self.resident = self._prefix_ids = self._pinned_tokens = ()

    def _check(self):
        if not self.health():
            raise RuntimeError("worker closed")
        if torch.npu.current_stream(self.engine.device) != self.engine.stream:
            raise RuntimeError("must use the graph capture stream")

    @torch.inference_mode()
    def pin(self, token_ids):
        self._check()
        self.starts = []
        self._clear_prefixes()
        return self.cache.extend(token_ids)

    @torch.inference_mode()
    def load_prefixes(self, entries):
        """Pin one trusted snapshot per lane outside the request path, in slot order."""
        self._check()
        if not 0 < len(entries) <= len(self.lanes):
            raise ValueError("expected one prefix per available lane")
        self.starts = []
        self._clear_prefixes()
        installed = []
        for j, (directory, ids) in enumerate(entries):
            ids = tuple(ids)
            lane = self.lanes[j]
            cache = self.cache if not j else PrefixKV(
                lane, self.cache.identity, prefill_chunk=self.cache.prefill_chunk,
                graphs=self.cache.graphs)
            source = next((c for c in installed if c.tokens == ids), None)
            if source is None:
                cache.load(directory, ids)
            else:
                source.restore()
                copy_prefix(source.engine, lane, source.pos, pinned=True)
                cache.pin(ids, source.anchor)
            installed.append(cache)
        self.resident = tuple(installed)
        self._pinned_tokens = tuple(c.tokens for c in installed)
        self._prefix_ids = tuple(digest(c.tokens) for c in installed)
        return list(self._prefix_ids)

    @torch.inference_mode()
    def capture_index_plan(self, modes):
        """Capture one caller-selected index variant per lane before installing KV."""
        self._check()
        b = len(modes)
        if (b not in (2,4,8) or (b,self.batch_mode) not in self.graphs
                or self.starts or self.cache.state is not None or self.resident
                or any(m not in ("tp8", "v11", "v13") for m in modes)):
            raise ValueError("invalid per-lane capture plan or nonempty KV")
        key = "lanes_" + "_".join(modes)
        if (b,key) not in self.graphs:
            try:
                self.graphs[b,key] = _capture(self.lanes[:b], modes, b >= 4, "both")
            finally:
                for lane in self.lanes:
                    set_plan(lane, "tp8")
        return key

    def kv_stats(self):
        """KV backing only. Excludes ring buffers, model weights and graph workspaces."""
        self._check()
        slot = getattr(self.engine.journal, "paged", None)
        if slot is not None:
            return dict(mode="paged", **slot.pool.stats())
        size = sum(l.journal.bank.nbytes for l in self.lanes)
        return dict(mode="contiguous", physical_bytes=size, dense_bytes=size)

    def _reserve_decode(self, size, extra):
        if not hasattr(self.engine.journal, "paged"):
            return
        for lane, start in zip(self.lanes[:size], self.starts[:size]):
            slot = getattr(lane.journal, "paged", None)
            if slot is not None:
                slot.writable(start[0], start[0] + extra)

    @torch.inference_mode()
    def prepare(self, prompts, *, reference=None, prefill_mode=None):
        """Drain incremental B1 preparation, preserving the requested decode order."""
        hits = [0] * len(prompts)
        for event in self.prepare_chunks(prompts, reference=reference, prefill_mode=prefill_mode):
            hits[event.slot] = event.cache_hits
        return hits

    @torch.inference_mode()
    def prepare_chunks(self, prompts, *, reference=None, prefill_mode=None, observer=None,
                       prefix_ids=None):
        """Advance one B1 chunk per next(). All ranks must advance in lockstep.

        No graph is ready until the final event. To abandon preparation, close
        the iterator and submit a new batch. No extra NPU sync per chunk.
        """
        self._check()
        if prefill_mode is not None:
            _serial_prefill(prefill_mode)
        e = self.engine
        b = len(prompts)
        if (b, self.batch_mode) not in self.graphs:
            raise ValueError("batch was not captured")
        prompts = tuple(tuple(ids) for ids in prompts)
        for ids in prompts:
            validate(ids, e.cfg.vocab_size, e.journal.cap)
        banks = getattr(self, "resident", ())
        if prefix_ids is not None:
            if (b > len(banks) or tuple(prefix_ids) != self._prefix_ids[:b] or
                    any(not bank.tokens or bank.tokens is not self._pinned_tokens[j]
                        for j,bank in enumerate(banks[:b]))):
                raise ValueError("stale prefix handle or slot order")
            for j, ids in enumerate(prompts):
                validate(ids, e.cfg.vocab_size, e.journal.cap, len(banks[j].tokens))
        elif banks and (b > len(banks) or any(not banks[j].match(ids) or
                      (len(ids) == len(banks[j].tokens) and banks[j].anchor is None)
                      for j, ids in enumerate(prompts))):
            # A miss may overwrite a secondary lane through copy_prefix.
            self._clear_prefixes()
            banks = ()
        # A fresh object gives each iterator ownership even if another prepare
        # or pin later reuses the identical prefix and positions.
        self.starts = pending = []
        # A resident slot can advance in place. For the shared-prefix fallback
        # lane zero is scratch and must run last. Keep the order in both modes.
        starts = [None] * b
        for j in reversed(range(b)):
            ids = prompts[j]
            bank = banks[j] if banks else self.cache
            if observer:
                observer("begin", j, None)
            previous = None
            length = len(ids) + (len(bank.tokens) if prefix_ids is not None else 0)
            for end, hit, anchor in bank.admit_chunks(ids, suffix_only=prefix_ids is not None):
                count = end - (hit if previous is None else previous)
                if observer:
                    observer("chunk", j, count)
                if anchor is not None:
                    break
                previous = end
                generation = self.cache.generation
                yield PrefillProgress(j, hit, count, end, length - end, False)
                self._check_progress(pending, generation)
            anchor = anchor.clone()
            pos = BASE + length
            if j and not banks:
                copy_prefix(e, self.lanes[j], pos)
            state = _ring_state(bank.engine)
            tails = [(a, a.tail.clone()) for layer in self.lanes[j].model.layers
                     if (a := layer.attn).produce and pos % a.r]
            starts[j] = pos, anchor, state, tails
            if observer:
                observer("ready", j, hit)
            if reference is not None:
                reference(j, state, pos, anchor)
            generation = self.cache.generation
            if j == 0:
                self.starts = starts
                self.prepared_generation = generation
            yield PrefillProgress(j, hit, count, end, 0, j == 0)
            if j:
                self._check_progress(pending, generation)

    def _check_progress(self, pending, generation):
        self._check()
        if self.starts is not pending or self.cache.generation != generation:
            raise RuntimeError("stale prefill iterator; prepare the batch again")

    @torch.inference_mode()
    def reset(self, size=None, mode="auto"):
        self._check()
        b = len(self.starts) if size is None else size
        if not 1 <= b <= len(self.starts):
            raise ValueError("no prepared batch of this size")
        if self.prepared_generation != self.cache.generation:
            raise RuntimeError("prefix bank changed, prepare the batch again")
        if mode == "auto":
            if b > 1:
                mode = self.batch_mode if self.fusion == "none" else batch_plan(
                    [s[0] - BASE for s in self.starts[:b]], self.fusion)
            else:
                mode = single_plan(self.starts[0][0] - BASE,
                                   {m for size, m in self.graphs if size == 1})
                if mode == "reindex" and (1, mode) not in self.graphs:
                    mode = "rows"
        if (b, mode) not in self.graphs:
            raise ValueError("plan was not captured")
        for lane, (pos, anchor, state, tails) in zip(self.lanes[:b], self.starts):
            _restore_rings(lane, state, pos)
            for attn, tail in tails:
                attn.tail = tail.clone()
            lane._seed_graph_state(pos, anchor)
        return self.graphs[b, mode]

    @torch.inference_mode()
    def replay(self, size, steps, mode="auto"):
        """Fixed-round measurement with the native double-buffered D2H pipeline."""
        graph = self.reset(size, mode)
        if steps < 1 or max(s[0] for s in self.starts[:size]) + steps * ROUNDS > self.engine.stop_pos:
            raise ValueError("speculative rounds exceed KV capacity")
        self._reserve_decode(size, steps * ROUNDS)
        sync()
        packets = []
        latency = []
        start = last = time.perf_counter()
        for j in range(min(2, steps)):
            graph.enqueue(j)
        for j in range(steps):
            packets.append(graph.read(j))
            now = time.perf_counter()
            latency.append(1000 * (now - last))
            last = now
            if j + 2 < steps:
                graph.enqueue(j + 2)
        self.engine.reducer.check()
        return np.stack(packets), (last - start) * 1000, latency

    @torch.inference_mode()
    def infer(self, request, *, observer=None):
        """Collective greedy generation. Clip each row at its own EOS and limit."""
        self._check()
        handles = request.get("prefix_ids")
        if ("suffix_ids" in request) != (handles is not None) or (
                handles is not None and "token_ids" in request):
            raise ValueError("provide token_ids or suffix_ids with prefix_ids")
        ids = request["token_ids" if handles is None else "suffix_ids"]
        single = isinstance(ids, list) and ids and isinstance(ids[0], int)
        prompts = [ids] if single else ids
        limit = request.get("max_new_tokens", 32)
        if type(limit) is not int or limit < 1 or not isinstance(prompts, list) or not prompts:
            raise ValueError("expected prompts and a positive token limit")
        e = self.engine
        if handles is not None and (len(prompts) > len(self.resident)
                                    or tuple(handles) != self._prefix_ids[:len(prompts)]):
            raise ValueError("stale prefix handle or slot order")
        for j, p in enumerate(prompts):
            # Finished lanes participate until all rows finish. Bound the worst
            # case if one lane accepts six tokens while another accepts one.
            reserve = (limit + 4 if len(prompts) == 1 else ROUNDS * (limit - 1)) if limit > 1 else 0
            pinned = len(self.resident[j].tokens) if handles is not None else 0
            validate(p, e.cfg.vocab_size, e.journal.cap, reserve + pinned)
        if observer is None and handles is None:
            hits = self.prepare(prompts, prefill_mode=request.get("prefill_mode"))
        else:
            hits = [0] * len(prompts)
            for p in self.prepare_chunks(prompts, prefill_mode=request.get("prefill_mode"),
                                         observer=observer, prefix_ids=handles):
                hits[p.slot] = p.cache_hits
        self._reserve_decode(len(prompts), reserve)
        graph = self.reset(mode=request.get("plan", "auto"))
        output = [[] for _ in prompts]
        done = [False] * len(prompts)

        def append(j, tokens):
            for t in tokens:
                if done[j]:
                    break
                if t == e.eos_id:
                    done[j] = True
                    break
                output[j].append(int(t))
                done[j] = len(output[j]) == limit

        cursors = []
        for j, (pos, anchor, _, _) in enumerate(self.starts):
            cursors.append(pos)
            append(j, [int(anchor.item())])
            if observer:
                observer("first", j, output[j][:])
        launched = step = 0
        while True:
            # Queue a second round only when some active row will still need
            # tokens even at maximum acceptance. Drain lookahead after EOS.
            while launched - step < 2:
                pending = launched - step
                if not any(not ended and len(words) + pending * ROUNDS < limit
                           for ended, words in zip(done, output)):
                    break
                if max(cursors) + (pending + 1) * ROUNDS > e.stop_pos:
                    raise RuntimeError("insufficient space for speculative round")
                graph.enqueue(launched)
                launched += 1
            if step == launched:
                break
            pk = graph.read(step)
            if observer:
                observer("packet", step, pk)
            for j, (cursor, kept, accepted) in enumerate(controls(pk)):
                if not (1 <= kept <= ROUNDS and accepted == kept - 1 and cursor == cursors[j] + kept):
                    raise RuntimeError("invalid speculative packet")
                cursors[j] = int(cursor)
                append(j, pk[j, 4:4+kept])
            step += 1
        e.reducer.check()
        return dict(token_ids=output[0] if single else output, cache_hits=hits, rounds=step,
                    backend="ds41")

    def close(self):
        if self.engine is not None:
            slot = getattr(self.engine.journal, "paged", None)
            self._clear_prefixes()
            self.cache.graphs = None
            if slot is not None:
                self.graphs.clear()
                slot.pool.close()
            self.engine.close()
            self.engine = None
            self.graphs.clear()
            self.starts.clear()
            self.lanes.clear()
            self.cache = None


def create(config):
    """Run inside each initialized HCCL worker on the matching device."""
    path = config["model_dir"]
    prefill_mode = _serial_prefill(config.get("batch_prefill", "serial"))
    use_graph = config.get("prefill_graph", False)
    if type(use_graph) is not bool:
        raise ValueError("prefill_graph must be boolean")
    chunk = check_prefill_chunk(config.get("prefill_chunk", 128 if use_graph else PREFILL_CHUNK),
                                graph=use_graph)
    if use_graph and chunk != 128:
        raise ValueError("serving requires prefill_chunk=128 for graph prefill; "
                         "smaller graph widths are for offline diagnostics only")
    mode = config.get("kv_mode", "contiguous")
    if mode not in ("contiguous", "paged"):
        raise ValueError("kv_mode must be contiguous or paged")
    if mode == "paged":
        from .ds41_pages import attach, check_page_mib
        check_page_mib(config.get("page_mib", 2))
        if type(config.get("share_pages", True)) is not bool:
            raise ValueError("share_pages must be boolean")
    e = open_engine(path, config.get("max_seq_len", CAPACITY))
    pool = None
    try:
        if mode == "paged":
            from .ds41 import _capture
            pool = attach(e, page_mib=config.get("page_mib", 2), share=config.get("share_pages", True))
            set_plan(e, "tp8")
            e.npu_graph = _capture(e)
        native = (hasattr(e.normal_attn.lib, "ag_run_normal_tiles") and
                  hasattr(e.target_moe.lib, "project_ffn_tp8_batch_bf16"))
        optimized = config.get("optimized", native)
        if optimized and not native:
            raise ValueError("rebuild the matching TPOT41 operators for optimized execution")
        singles = capture_single(e, probe=config.get("capture_reindex", True),
                                 variants=config.get("variants", ("v11", "v14") if optimized else ()))
        batch_mode = config.get("batch_mode", "tp8")
        default_fusion = "adaptive" if optimized and batch_mode == "tp8" else "none"
        from .ds41_prefill_graph import PrefillGraphs
        cache = PrefixKV(e, model_identity(path), prefill_chunk=chunk,
                         graphs=PrefillGraphs(e) if use_graph else None)
        return DeepSeekBatch(e, cache, singles,
                             config.get("batch_sizes", SIZES), batch_mode,
                             shared_embed=config.get("shared_embed"),
                             fusion=config.get("fusion", default_fusion),
                             batch_prefill=prefill_mode)
    except Exception:
        if pool is not None:
            pool.close()
        e.close()
        raise
