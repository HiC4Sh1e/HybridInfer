"""HybridInfer schedules B1 prefill, target verification and the committed KV frontier."""
from contextlib import contextmanager
from threading import Lock
from time import perf_counter_ns

import torch

from ..core.timing import delivery_stats, round_timing
from .ds41 import digest


def _tokens(ids):
    if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 129280 for t in ids):
        raise ValueError("expected one nonempty DS41 token list")
    return list(ids)


def verify_step(drafts, prediction):
    if len(drafts) != 5 or len(prediction) != 6:
        raise ValueError("verification needs five candidates and six target predictions")
    accepted = next((i for i, t in enumerate(drafts) if prediction[i] != t), 5)
    return accepted, drafts[:accepted] + [prediction[accepted]]


class DS41Single:
    """Each TP rank executes the same requests. There is no background scheduler."""

    def __init__(self, target, chunk, eos_ids):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("invalid prefill chunk")
        self.target, self.chunk = target, chunk
        self.backend = target.backend
        self.eos = frozenset(eos_ids)
        self._lock = Lock()
        self._failed = False
        self._prefix = []
        self._key = None

    def health(self):
        return self.target is not None and not self._failed

    def kv_stats(self):
        if not self.health():
            raise RuntimeError("direct model unavailable")
        return self.target.pages.stats()

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("direct execution is B1 only")
        try:
            if not self.health():
                raise RuntimeError("direct model unavailable")
            yield
        finally:
            self._lock.release()

    @contextmanager
    def _lease(self, end, **kwargs):
        with self.target.pages.reserve(end, **kwargs):
            try:
                yield
            except BaseException:
                self._failed = True
                raise

    def _forward(self, phase, ids, start, end, logits):
        target = self.target
        pages = target.pages
        if pages.committed != start:
            raise RuntimeError("forward starts outside the committed KV prefix")
        positions = torch.arange(start, end, dtype=torch.int64, device=pages.device)
        depth = target.lookback_depth
        history = ids[max(0, start-depth):start][::-1]
        window = torch.tensor([history + [-1] * (depth-len(history))],
                              dtype=torch.int32, device=pages.device)
        return target.forward(phase, torch.tensor(ids[start:end], dtype=torch.int32, device=pages.device),
                              positions, window, start, pages.slots(positions, start, end-start), logits)

    def _prefill(self, ids, offset=0, *, pin=False):
        for start in range(offset, len(ids), self.chunk):
            end = min(len(ids), start + self.chunk)
            out = self._forward("prefill", ids, start, end, int(not pin and end == len(ids)))
            self.target.pages.commit(start, end-start)
        return None if pin else out[0]

    @torch.inference_mode()
    def pin(self, token_ids):
        ids = _tokens(token_ids)
        with self._exclusive():
            if self._prefix:
                if ids == self._prefix:
                    return self._key
                raise ValueError("unpin the existing prefix first")
            with self._lease(len(ids), pin=True):
                self._prefill(ids, pin=True)
            self._prefix, self._key = ids, digest(ids)
            return self._key

    @torch.inference_mode()
    def pin_pages(self, token_ids, cache_tokens):
        """Populate full DS41 pages from one warm prompt, excluding its last partial block."""
        ids = _tokens(token_ids)
        if type(cache_tokens) is not int:
            raise ValueError("cache_tokens must be an integer")
        with self._exclusive():
            if self._prefix:
                raise ValueError("unpin the existing prefix first")
            with self._lease(len(ids), pin=True, cache_tokens=cache_tokens):
                self._prefill(ids, pin=True)
            self._prefix = ids[:cache_tokens]
            self._key = digest(self._prefix)
            return self._key

    @torch.inference_mode()
    def unpin(self):
        with self._exclusive():
            self.target.pages.unpin()
            self._prefix, self._key = [], None

    @torch.inference_mode()
    def infer(self, request):
        with self._exclusive():
            return self._infer(request)

    @torch.inference_mode()
    def prime(self, request, cache_tokens):
        """Run one real cold request before publishing its complete prompt pages.

        This is deliberately separate from pin(): never reuse a previously
        published prefix, nor expose a generated or speculative row as a hit.
        """
        with self._exclusive():
            if self._prefix or "prefix_ids" in request or type(cache_tokens) is not int:
                raise ValueError("prime requires a new prompt and an unused prefix slot")
            return self._infer(request, cache_tokens=cache_tokens), self._key

    def _infer(self, request, *, cache_tokens=None):
        reuse = "prefix_ids" in request
        fields = {"suffix_ids", "prefix_ids"} if reuse else {"token_ids"}
        if set(request) - fields - {"max_new_tokens", "ignore_eos", "dspark"}:
            raise ValueError("unsupported direct model request")
        if reuse and (not self._prefix or request["prefix_ids"] != [self._key]):
            raise ValueError("unknown or stale prefix handle")
        raw = request.get("suffix_ids" if reuse else "token_ids")
        nested = isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list)
        suffix = _tokens(raw[0] if nested else raw)
        limit, ignore = request.get("max_new_tokens", 32), request.get("ignore_eos", False)
        speculative = request.get("dspark", False)
        if type(limit) is not int or limit < 1 or type(ignore) is not bool or type(speculative) is not bool:
            raise ValueError("invalid generation options")
        if speculative and not getattr(self.target, "draft", None):
            raise ValueError("load DSpark weights before requesting speculative decoding")
        start = perf_counter_ns()
        ids = self._prefix + suffix if reuse else suffix
        length = len(ids)
        hits = len(self._prefix) if reuse else 0
        result, deliveries = [], []
        accepted, corrected, rounds = 0, 0, []
        reason = "length"
        extra = 4 if speculative and limit > 1 else 0
        publish = (dict(pin=True, cache_tokens=cache_tokens, prompt_length=length)
                   if cache_tokens is not None else {})
        with self._lease(length + limit + extra, reuse=reuse, **publish):
            first = self._prefill(ids, hits)
            ids.append(first)
            result.append(first)
            deliveries.append((perf_counter_ns(), 1))
            if not ignore and first in self.eos:
                reason = "stop"
            while reason != "stop" and len(result) < limit:
                cursor = len(ids)-1
                if speculative:
                    joint = getattr(self.target, "round_forward", None)
                    if joint is not None and cursor >= 512:
                        depth = self.target.lookback_depth
                        drafts, prediction = joint(ids[-1], cursor, ids[cursor-depth:cursor][::-1])
                    else:
                        drafts = self.target.propose(ids[-1], cursor)
                        ids.extend(drafts)
                        prediction = self._forward("verify", ids, cursor, cursor+6, 6)
                        del ids[cursor+1:]
                    keep, packet = verify_step(drafts, prediction)
                    accepted += keep
                    corrected += int(keep < 5)
                else:
                    packet = self._forward("decode", ids, cursor, cursor+1, 1)
                packet = packet[:limit-len(result)]
                if not ignore:
                    for i, t in enumerate(packet):
                        if t in self.eos:
                            packet = packet[:i+1]
                            reason = "stop"
                            break
                # KV contains the old anchor and accepted rows. The final emitted
                # token is the next anchor, never an extra committed KV row.
                self.target.pages.commit(cursor, len(packet))
                if speculative:
                    self.target.commit_context(len(packet))
                    rounds.append([cursor, keep, len(packet)])
                ids.extend(packet)
                result.extend(packet)
                deliveries.append((perf_counter_ns(), len(packet)))
        if cache_tokens is not None:
            self._prefix = ids[:cache_tokens]
            self._key = digest(self._prefix)
        stats = delivery_stats(deliveries, start, perf_counter_ns(), len(result))
        stats.update(speculative_decoding=None, prefill_chunks=(length-hits+self.chunk-1)//self.chunk,
                     packets=[[(stamp-start)/1e6, n] for stamp, n in deliveries])
        if speculative:
            proposed = 5 * len(rounds)
            stats["speculative_decoding"] = dict(
                draft_tokens=proposed, accepted_tokens=accepted, corrections=corrected, rounds=rounds,
                draft_acceptance_rate=accepted/proposed if proposed else None)
        stats.update(round_timing(stats["packets"], stats["speculative_decoding"]))
        return dict(backend=self.backend, mode="direct", token_ids=[result] if nested else result,
                    finish_reason=reason, cache_hits=[hits], stats=stats)

    @torch.inference_mode()
    def verify(self, prompt, drafts):
        """Terminal target-only T=6 probe. Never reuse a speculative cache suffix."""
        ids, drafts = _tokens(prompt), _tokens(drafts)
        if len(drafts) != 5:
            raise ValueError("verification needs exactly five candidate tokens")
        n = len(ids)
        with self._exclusive(), self._lease(n + 6):
            first = self._prefill(ids)
            prediction = self._forward("verify", ids + [first] + drafts, n, n+6, 6)
            accepted, verified = verify_step(drafts, prediction)
        return dict(first=first, target=prediction, accepted=accepted, verified=verified)

    def close(self):
        with self._lock:
            if self.target is not None:
                self.target.close()
                self.target = None
                self._prefix, self._key = [], None
