"""HybridInfer controls the request and KV lease. A TP rank only runs model forwards."""
from contextlib import contextmanager
from threading import Lock
from time import perf_counter_ns

import torch

from ..core.timing import delivery_stats


def _tokens(ids):
    if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 129280 for t in ids):
        raise ValueError("expected one nonempty DS41 token list")
    return list(ids)


class DS41Single:
    """Collective B1 worker. No queue, sampling engine, child processes or remote cache."""

    def __init__(self, target, chunk, eos_ids):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("invalid prefill chunk")
        self.target, self.chunk = target, chunk
        self.backend = target.backend
        self.eos = frozenset(eos_ids)
        self._lock = Lock()
        self._failed = False

    def health(self):
        return self.target is not None and not self._failed

    def kv_stats(self):
        if not self.health():
            raise RuntimeError("direct model unavailable")
        return self.target.pages.stats()

    @contextmanager
    def _lease(self, end):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("direct execution is B1 only")
        try:
            if not self.health():
                raise RuntimeError("direct model unavailable")
            with self.target.pages.reserve(end):
                try:
                    yield
                except BaseException:
                    # A partially completed collective cannot be retried on this rank.
                    self._failed = True
                    raise
        finally:
            self._lock.release()

    def _forward(self, phase, ids, start, end, logits):
        target = self.target
        pages = target.pages
        positions = torch.arange(start, end, dtype=torch.int64, device=pages.device)
        depth = target.lookback_depth
        history = ids[max(0, start-depth):start][::-1]
        window = torch.tensor([history + [-1] * (depth-len(history))],
                              dtype=torch.int32, device=pages.device)
        return target.forward(phase, torch.tensor(ids[start:end], dtype=torch.int32, device=pages.device),
                              positions, window, start, pages.slots(positions, start, end-start), logits)

    def _prefill(self, ids):
        for start in range(0, len(ids), self.chunk):
            end = min(len(ids), start + self.chunk)
            out = self._forward("prefill", ids, start, end, int(end == len(ids)))
        return out[0]

    @torch.inference_mode()
    def infer(self, request):
        if set(request) - {"token_ids", "max_new_tokens", "ignore_eos"}:
            raise ValueError("unsupported direct model request")
        raw = request.get("token_ids")
        nested = isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list)
        ids = _tokens(raw[0] if nested else raw)
        limit, ignore = request.get("max_new_tokens", 32), request.get("ignore_eos", False)
        if type(limit) is not int or limit < 1 or type(ignore) is not bool:
            raise ValueError("invalid max_new_tokens or ignore_eos")
        start = perf_counter_ns()
        result, deliveries = [], []
        reason = "length"
        with self._lease(len(ids) + limit):
            token = self._prefill(ids)
            for i in range(limit):
                if i:
                    token, = self._forward("decode", ids, len(ids)-1, len(ids), 1)
                deliveries.append((perf_counter_ns(), 1))
                ids.append(token)
                result.append(token)
                if not ignore and token in self.eos:
                    reason = "stop"
                    break
        stats = delivery_stats(deliveries, start, perf_counter_ns(), len(result))
        stats.update(speculative_decoding=None, prefill_chunks=(len(ids)-len(result)+self.chunk-1)//self.chunk)
        return dict(backend=self.backend, token_ids=[result] if nested else result,
                    finish_reason=reason, cache_hits=[0], stats=stats)

    @torch.inference_mode()
    def verify(self, prompt, drafts):
        """Terminal target-only T=6 probe. Never reuse a speculative cache suffix."""
        ids, drafts = _tokens(prompt), _tokens(drafts)
        if len(drafts) != 5:
            raise ValueError("verification needs exactly five candidate tokens")
        n = len(ids)
        with self._lease(n + 6):
            first = self._prefill(ids)
            prediction = self._forward("verify", ids + [first] + drafts, n, n+6, 6)
            accepted = next((i for i, t in enumerate(drafts) if prediction[i] != t), 5)
        return dict(first=first, target=prediction, accepted=accepted,
                    verified=drafts[:accepted] + [prediction[accepted]])

    def close(self):
        with self._lock:
            if self.target is not None:
                self.target.close()
                self.target = None
