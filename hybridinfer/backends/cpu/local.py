"""Local model execution and the original HybridRSI process protocol."""

from time import perf_counter_ns

from .engine import Engine
from ...models.local import EngineConfig


class Adapter(Engine):
    """The legacy single-prompt protocol also supports explicit local torch devices."""

    def _generate(self, prompts, count, *, timed):
        self._require_open()
        if self.active_ids:
            raise RuntimeError("finish streaming requests before invoking the process adapter")
        if (
            type(count) is not int
            or count < 1
            or any(len(ids) + count - 1 > self.config.max_seq_len for ids in prompts)
        ):
            raise ValueError("invalid output length")
        try:
            start = perf_counter_ns()
            hits = self.admit(prompts, cache_prompts=True)
            if not timed:
                return self.decode(count), hits, None
            rows = self.decode(1)
            first = perf_counter_ns()
            if count > 1:
                tail = self.decode(count - 1)
                for row, rest in zip(rows, tail, strict=True):
                    row.extend(rest)
            end = perf_counter_ns()
            mean = (end - first) / 1e6 / (count - 1) if count > 1 else None
            stats = dict(
                source="cpu_wall",
                timing_scope="anchor_then_block",
                ttft_ms=(first - start) / 1e6,
                elapsed_ms=(end - start) / 1e6,
                tpot_ms=mean,
                itl_ms=mean,
                decode_rounds=count - 1,
                output_tokens=count,
                input_lengths=list(map(len, prompts)),
            )
            return rows, hits, stats
        finally:
            self.reset()

    def infer(self, request):
        rows, hits, _ = self._generate([request["token_ids"]], request.get("max_new_tokens", 1), timed=False)
        return dict(token_ids=rows[0], prefix_hits=hits[0])


class CPUWorker(Adapter):
    """Real greedy token IDs, serialized B1 prefill and batched decode."""

    def __init__(self, config, *, packed_decode=False):
        if config.device not in ("cpu", "cpu:0"):
            raise ValueError("CPU backend requires device=cpu")
        if type(packed_decode) is not bool:
            raise ValueError("packed_decode must be boolean")
        super().__init__(config, packed_decode=packed_decode)

    def infer(self, request):
        if not isinstance(request, dict) or set(request) - {"token_ids", "max_new_tokens"}:
            raise ValueError("expected token_ids and optional max_new_tokens")
        ids = request.get("token_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("expected a non-empty prompt or batch")
        single = type(ids[0]) is int
        prompts = [ids] if single else ids
        if len(prompts) > self.config.max_batch_size or any(
            not isinstance(row, list) or not row or any(type(t) is not int for t in row) for row in prompts
        ):
            raise ValueError("expected one or more non-empty integer token lists within capacity")
        rows, hits, stats = self._generate(prompts, request.get("max_new_tokens", 1), timed=True)
        return dict(
            backend="cpu",
            mode="local",
            token_ids=rows[0] if single else rows,
            prefix_hits=hits[0] if single else hits,
            cache_hits=hits,
            stats=stats,
        )


def create(config):
    options = dict(config)
    if options.pop("mode", "local") != "local" or options.pop("graph", False) is not False:
        raise ValueError("CPU backend supports local mode without device graphs")
    packed = options.pop("packed_decode", False)
    try:
        cfg = EngineConfig(**options)
    except TypeError as error:
        raise ValueError("invalid local CPU engine options") from error
    return CPUWorker(cfg, packed_decode=packed)
