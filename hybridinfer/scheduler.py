"""FIFO admission and immediate slot reuse at token boundaries."""
from collections import OrderedDict
from dataclasses import dataclass

from .cache import decode_ids, encode_ids


@dataclass(frozen=True)
class TokenEvent:
    request_id: int | str
    token_id: int
    finish_reason: str | None
    prefix_hits: int | None


@dataclass
class _Request:
    ids: list[int]
    remaining: int
    stop: int | None
    hits: int | None = None


def _check_limits(cfg, remaining, stop, available):
    if type(remaining) is not int or not 0 < remaining <= available:
        raise ValueError("invalid output length")
    if stop is not None and (type(stop) is not int or not 0 <= stop < cfg.vocab_size):
        raise ValueError("invalid EOS")


def _pending_request(cfg, token_ids, remaining, stop):
    ids = decode_ids(encode_ids(token_ids, cfg))
    _check_limits(cfg, remaining, stop, cfg.max_seq_len - len(ids) + 1)
    return _Request(ids, remaining, stop)


class ContinuousBatcher:
    """Exclusive owner of an engine's active rows during a scheduling session."""
    def __init__(self, engine):
        if engine.active_ids:
            raise ValueError("attach to an idle engine")
        self.engine = engine
        self.pending = OrderedDict()
        self.running = {}

    @property
    def busy(self):
        return bool(self.pending or self.running)

    def submit(self, request_id, token_ids, max_new_tokens=1, eos_token_id=None):
        if type(request_id) not in (int,str):
            raise TypeError("request ID must be an integer or string")
        if request_id in self.pending or request_id in self.running:
            raise ValueError("duplicate request ID")
        self.pending[request_id] = _pending_request(
            self.engine.config, token_ids, max_new_tokens, eos_token_id)

    def cancel(self, request_id):
        if request_id in self.pending:
            del self.pending[request_id]
            return True
        if request_id in self.running:
            self.engine.release(request_id)
            del self.running[request_id]
            return True
        return False

    def _check_ownership(self):
        if tuple(self.running) != self.engine.active_ids:
            raise RuntimeError("active rows changed outside the scheduler")

    def export_state(self):
        """Snapshot at a token boundary, after delivering the previous events."""
        self._check_ownership()
        # Arrays retain FIFO order and distinguish integer IDs from strings.
        return dict(
            version=1,
            engine=self.engine.export_state(),
            pending=[dict(id=key, token_ids=req.ids.copy(), remaining=req.remaining,
                          eos_token_id=req.stop) for key, req in self.pending.items()],
            running=[dict(id=key, remaining=req.remaining, eos_token_id=req.stop,
                          prefix_hits=req.hits) for key, req in self.running.items()])

    def import_state(self, state):
        """Validate both queues and staged KV before replacing any live objects."""
        from .snapshot import prepare_state

        self._check_ownership()
        cfg = self.engine.config
        pending, running = OrderedDict(), {}
        try:
            if (state["version"] != 1 or not isinstance(state["pending"], list)
                    or not isinstance(state["running"], list)):
                raise ValueError("invalid scheduler restart format")
            for row in state["pending"]:
                key = row["id"]
                if type(key) not in (int, str) or key in pending:
                    raise ValueError("invalid pending request ID")
                if not isinstance(row["token_ids"], list):
                    raise ValueError("expected pending tokens")
                pending[key] = _pending_request(
                    cfg, row["token_ids"], row["remaining"], row["eos_token_id"])
            staged = prepare_state(self.engine, state["engine"])
            for row in state["running"]:
                key = row["id"]
                if (type(key) not in (int, str) or key not in staged.active
                        or key in pending or key in running):
                    raise ValueError("invalid running request ID")
                cur = staged.active[key]
                remaining, stop, hits = row["remaining"], row["eos_token_id"], row["prefix_hits"]
                _check_limits(cfg, remaining, stop, cfg.max_seq_len - cur.length + int(cur.fresh))
                if cur.fresh:
                    if type(hits) is not int or not 0 <= hits <= cur.length:
                        raise ValueError("invalid first-token hit count")
                elif hits is not None:
                    raise ValueError("prefix hits already delivered")
                running[key] = _Request([], remaining, stop, hits)
            if tuple(running) != tuple(staged.active):
                raise ValueError("running order differs from engine rows")
        except (AttributeError, KeyError, TypeError, OverflowError) as error:
            raise ValueError("malformed scheduler snapshot") from error
        staged.install(self.engine)
        self.pending, self.running = pending, running

    def tick(self):
        self._check_ownership()
        free = self.engine.config.max_batch_size - len(self.running)
        if self.pending and free:
            from itertools import islice
            keys = list(islice(self.pending, free))
            hits = self.engine.admit([self.pending[k].ids for k in keys], keys)
            for k,n in zip(keys,hits):
                req = self.pending.pop(k)
                req.hits = n
                req.ids.clear()
                self.running[k] = req
        if not self.running:
            return []
        events = []
        for key, token in zip(self.engine.active_ids, self.engine.step()):
            req = self.running[key]
            req.remaining -= 1
            reason = "eos" if token == req.stop else "length" if req.remaining == 0 else None
            events.append(TokenEvent(key,token,reason,req.hits))
            req.hits = None
            if reason:
                self.cancel(key)
        return events
