"""Single-owner, continuous-batch runtime with explicit prompt admission."""
from dataclasses import dataclass
from typing import Sequence

import torch

from ...core.cache import Cursor, PrefixStore, WindowPages, encode_ids
from ...models.local import EngineConfig, LocalDecoder


@dataclass(frozen=True)
class PartialPrefill:
    """Private sliding window for the single unfinished FIFO head."""
    offset: int
    hits: int
    state: torch.Tensor


class Engine:
    """Own a local causal decoder, immutable prefix pages and active rows.

    Calls are synchronous and must be serialized by the hosting worker. The
    output order is active_ids order. step() returns prefill's anchor for each
    newly admitted row while existing rows advance in one decode batch.
    """
    def __init__(self, config: EngineConfig | None = None, *, packed_decode: bool = False):
        self.config = cfg = config or EngineConfig()
        self.device, self.dtype = cfg.resolve()
        self.model = LocalDecoder(cfg).to(device=self.device, dtype=self.dtype).eval()
        self.decode_fn = self.model.decode
        self.pages = WindowPages(cfg, self.device, self.dtype)
        self.prefixes = PrefixStore(cfg.prefix_capacity, self.pages)
        self._active = {}
        self.packed_decode = packed_decode
        self._packed = None
        self._closed = False
        self._serial = 0
        self._counters = dict(prime_tokens=0, prefill_tokens=0, prefix_hits=0,
                              sampled_tokens=0, decode_tokens=0, decode_batches=0,
                              packed_reuses=0, packed_flushes=0)

    @property
    def active_ids(self):
        return tuple(self._active)

    def _require_open(self):
        if self._closed:
            raise RuntimeError("engine has been closed")

    def synchronize(self):
        if self.device.type != "cpu":
            getattr(torch, self.device.type).synchronize(self.device)

    def _history(self, hit):
        return self.pages.data[hit.page].clone() if hit else torch.zeros_like(self.pages.data[0])

    def _consume(self, suffix, history, count, final):
        states = history.unsqueeze(0)
        lens = torch.tensor([min(self.config.window, count)], device=self.device, dtype=torch.long)
        ids = torch.frombuffer(bytearray(suffix), dtype=torch.int32).view(1, -1).long().to(self.device)
        for part in ids.split(self.config.prefill_chunk, dim=1):
            hidden, states, lens = self.model.prefill(part, states, lens)
        return states[0], self.model.predict(hidden)[0] if final else None

    def _extend(self, key, hit):
        """Run every chunk of one prompt at B=1, then return its page and anchor."""
        count = hit.length if hit else 0
        return self._consume(key[4*count:], self._history(hit), count, True)

    @torch.inference_mode()
    def _admit_chunk(self, rid, ids, partial, budget):
        """Advance an already validated scheduler request without exposing a partial row."""
        self._require_open()
        if rid in self._active or len(self._active) >= self.config.max_batch_size:
            raise ValueError("invalid chunk admission")
        if partial is None:
            hit = self.prefixes.match(encode_ids(ids, self.config))
            hits = offset = hit.length if hit else 0
            if hits == len(ids):
                self._active[rid] = Cursor(self.pages.share(hit.page), hits, hit.anchor)
                self._counters["prefix_hits"] += hits
                return None, hits, 0
            history = self._history(hit)
        else:
            hits, offset, history = partial.hits, partial.offset, partial.state
        end = min(len(ids), offset + budget)
        suffix = encode_ids(ids[offset:end], self.config)
        state, anchor = self._consume(suffix, history, offset, end == len(ids))
        self._counters["prefill_tokens"] += end - offset
        if anchor is None:
            return PartialPrefill(end, hits, state), hits, end - offset
        page = self.pages.acquire()
        try:
            self.pages.data[page].copy_(state)
        except Exception:
            self.pages.drop(page)
            raise
        self._active[rid] = Cursor(page, end, anchor)
        self._counters["prefix_hits"] += hits
        return None, hits, end - offset

    @torch.inference_mode()
    def prime(self, token_ids: Sequence[int]) -> int:
        """Install a reusable snapshot. Its whole missing suffix is computed."""
        self._require_open()
        key = encode_ids(token_ids, self.config)
        hit = self.prefixes.match(key)
        count = len(key)//4
        if hit is None or hit.length != count:
            state, anchor = self._extend(key, hit)
            self.prefixes.add(key, state, anchor)
            self._counters["prime_tokens"] += count - (hit.length if hit else 0)
        return count

    @torch.inference_mode()
    def admit(self, prompts, request_ids=None, *, cache_prompts=False):
        """Return hits from earlier calls. Optionally retain this batch's prompts."""
        self._require_open()
        prompts = list(prompts)
        size = len(prompts)
        if not size or len(self._active)+size > self.config.max_batch_size:
            raise ValueError("empty batch or admission capacity exceeded")
        # Validate every lane before allocating automatic IDs or touching the prefix LRU.
        keys = [encode_ids(ids, self.config) for ids in prompts]
        if request_ids is None:
            request_ids = []
            while len(request_ids)<size:
                self._serial += 1
                if self._serial not in self._active:
                    request_ids.append(self._serial)
        request_ids = list(request_ids)
        if len(request_ids)!=size or len(set(request_ids))!=size or self._active.keys() & set(request_ids):
            raise ValueError("request IDs must be unique and match the batch size")
        hits = [self.prefixes.match(key) for key in keys]
        counts = [h.length if h else 0 for h in hits]
        fresh = {}
        try:
            for i, (key, hit) in enumerate(zip(keys, hits)):
                if hit and hit.length == len(key)//4:
                    fresh[i] = Cursor(self.pages.share(hit.page), hit.length, hit.anchor)
                    continue
                state, anchor = self._extend(key, hit)
                page = self.pages.acquire()
                fresh[i] = Cursor(page, len(key)//4, anchor)
                self.pages.data[page].copy_(state)
            if cache_prompts:
                for i, key in enumerate(keys):
                    self.prefixes.remember(key, fresh[i])
        except Exception:
            for cur in fresh.values():
                self.pages.drop(cur.page)
            raise
        self._active.update((rid, fresh[i]) for i, rid in enumerate(request_ids))
        self._counters["prefix_hits"] += sum(counts)
        self._counters["prefill_tokens"] += sum(len(k)//4 for k in keys)-sum(counts)
        return counts

    def prefill(self, prompts):
        """Start a fresh batch. Use admit() to add to a running batch."""
        self.reset()
        return self.admit(prompts)

    @torch.inference_mode()
    def _flush_packed(self):
        # Dirty rows own private pages. Prefix readers never see pending KV.
        if self._packed is not None:
            previous, _, states, _ = self._packed
            for cur, state in zip(previous, states.unbind()):
                self.pages.data[cur.page].copy_(state)
            self._packed = None
            self._counters["packed_flushes"] += 1

    def _advance(self, rows, count):
        # Only reuse buffers that belong to exactly the same ordered cursors.
        if (self.packed_decode and self._packed is not None
                and len(rows) == len(self._packed[0])
                and all(a is b for a, b in zip(rows, self._packed[0]))):
            _, ids, states, valid = self._packed
            self._counters["packed_reuses"] += 1
        else:
            self._flush_packed()
            states = torch.stack([self.pages.data[r.page] for r in rows])
            valid = torch.tensor([min(r.length,self.config.window) for r in rows],
                                 dtype=torch.long, device=self.device)
            ids = torch.stack([r.anchor for r in rows])
        if hasattr(self.decode_fn, "decode_many"):
            generated, states, valid = self.decode_fn.decode_many(ids, states, valid, count)
        else:
            tokens = []
            for _ in range(count):
                ids, states, valid = self.decode_fn(ids, states, valid)
                # Device graph adapters can reuse output storage on replay.
                tokens.append(ids.clone() if count > 1 else ids)
            generated = tokens[0][:, None] if count == 1 else torch.stack(tokens, dim=1)
        if self.packed_decode:
            # Both built-in backends return owned outputs. Only retain one
            # contiguous token per row, even after a long block request.
            ids = generated[:, -1].clone()
            for cur, token in zip(rows, ids.unbind()):
                cur.page = self.pages.writable(cur.page)
                cur.anchor = token
                cur.length += count
            self._packed = (tuple(rows), ids, states, valid)
        else:
            for i, cur in enumerate(rows):
                cur.page = self.pages.writable(cur.page)
                self.pages.data[cur.page].copy_(states[i])
                cur.anchor = generated[i, -1].clone()
                cur.length += count
        self._counters["decode_tokens"] += len(rows)*count
        self._counters["decode_batches"] += count
        return generated

    @torch.inference_mode()
    def decode(self, count: int):
        """Produce [batch, count] token IDs with a single result transfer."""
        self._require_open()
        rows = list(self._active.values())
        if not rows or type(count) is not int or count < 1:
            raise ValueError("need active requests and a positive output count")
        if any(r.length + count - int(r.fresh) > self.config.max_seq_len for r in rows):
            raise ValueError("context length exceeded")
        first = []
        if any(r.fresh for r in rows):
            existing = [r for r in rows if not r.fresh]
            if existing:
                self._advance(existing,1)
            first.append(torch.stack([r.anchor for r in rows])[:,None])
            for r in rows:
                r.fresh = False
            count -= 1
        if count:
            first.append(self._advance(rows,count))
        result = first[0] if len(first)==1 else torch.cat(first,dim=1)
        self._counters["sampled_tokens"] += result.numel()
        return result.cpu().tolist()

    def step(self):
        return [row[0] for row in self.decode(1)]

    def release(self, request_id):
        self._flush_packed()
        cur = self._active.pop(request_id)
        self.pages.drop(cur.page)

    def reset(self):
        self._packed = None
        for cur in self._active.values():
            self.pages.drop(cur.page)
        self._active.clear()

    def clear_prefixes(self):
        self.prefixes.clear()

    def export_state(self):
        from ...core.snapshot import export_state
        self._require_open()
        self._flush_packed()
        return export_state(self)

    def import_state(self, state):
        from ...core.snapshot import import_state
        self._require_open()
        return import_state(self, state)

    def stats(self):
        return dict(self._counters, active=len(self._active), prefixes=len(self.prefixes.entries),
                    prefix_evictions=self.prefixes.evictions, kv_page_bytes=self.pages.data[0].nbytes,
                    kv_pages=self.pages.capacity, free_pages=len(self.pages.free),
                    kv_references=sum(self.pages.refs), private_writes=self.pages.copies,
                    backend=self.device.type, dtype=str(self.dtype))

    def health(self):
        return (not self._closed and
                sum(self.pages.refs)==len(self._active)+len(self.prefixes.entries))

    def close(self):
        if not self._closed:
            self.reset()
            self.clear_prefixes()
            self.synchronize()
            self._closed=True
