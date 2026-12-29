"""Four-kernel TPOT41 adapter for a single request per TP8 group."""
from __future__ import annotations

from .tpot41_profiles import startup_flags


def _index_controls(optimized):
    """A local four-kernel control must not inherit the serving optimizations."""
    if type(optimized) is not bool:
        raise ValueError("optimized must be boolean")
    return startup_flags({} if optimized else {
        "TPOT41_INDEX_KEYS": "off", "TPOT41_INDEX_HISTORY": "off",
        "TPOT41_INDEX_PREFILL": "0", "TPOT41_FUSE_TARGET_ROWS": "0",
    })


class TPOT41Backend:
    """Collective, single-request adapter for eight existing HCCL workers.

    Call infer on every rank with identical validated inputs. Process group
    startup, tokenizer, request broadcasting and shutdown belong to the caller.
    """

    def __init__(self, runtime, model_dir=None):
        if runtime.world != 8:
            raise ValueError("TPOT41 requires exactly eight ranks")
        self.runtime = runtime
        self.model_dir = model_dir
        self.prefix = None

    def load_prefix(self, directory, ids):
        """Install a checked rank-local snapshot for fixed-output replay tests."""
        if not self.health():
            raise RuntimeError("closed")
        from .ds41 import PrefixKV, model_identity
        self.prefix = None
        cache = PrefixKV(self.runtime, model_identity(self.model_dir), prefill_chunk=128)
        cache.load(directory, ids)
        self.prefix = cache

    def health(self):
        return self.runtime is not None

    def infer(self, request):
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("closed")
        ids, limit = request["token_ids"], request.get("max_new_tokens", 32)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_new_tokens must be positive")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("expected one non-empty list of token ids")
        if len(ids) + limit + 16 > runtime.stop_pos - runtime.start_pos:
            raise ValueError("request would cause TPOT41 to truncate the prompt")
        if hasattr(runtime, "tokenizer"):
            vocab = runtime.tokenizer.get_vocab_size()
            if max(ids) >= vocab:
                raise ValueError("token id outside tokenizer vocabulary")
        if request.get("fixed_replay") is True:
            if self.prefix is None or limit < 8:
                raise ValueError("fixed replay requires an installed prefix and >=8 outputs")
            if len(ids) + self.prefix.pos + limit + 16 > runtime.stop_pos:
                raise ValueError("replay would exceed TPOT41 capacity")
            from .replay import request as replay
            tokens, stats = replay(runtime, self.prefix, ids, limit)
            return {"token_ids": tokens, "stats": stats, "backend": "tpot41", "mode": "single"}
        self.prefix = None
        tokens = []
        for chunk, done, stats in runtime.generate_stream(ids, max_new_tokens=limit):
            tokens.extend(chunk)
            if done:
                if "rounds" in stats:
                    # The upstream itl_mean_ms counts tokens. Use the graph rounds here.
                    stats = dict(stats, itl_ms=stats.get("round_ms") if stats["rounds"] else None,
                                 decode_rounds=stats["rounds"])
                return {"token_ids": tokens, "stats": stats, "backend": "tpot41", "mode": "single"}
        raise RuntimeError("TPOT41 finished without completion metadata")

    def close(self):
        if self.runtime is not None:
            self.prefix = None
            self.runtime.close()
            self.runtime = None


def create(config):
    """Import TPOT41 only inside a correctly initialized TPOT41 worker."""
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8 or dist.get_backend() != "hccl":
        raise RuntimeError("initialize an eight-rank HCCL group before creating this adapter")
    from ..sources import check_upstream_capacity, engine_class, source_root

    capacity = config.get("max_seq_len", 526848)
    if type(capacity) is not int or not 17920 <= capacity <= 526848:
        raise ValueError("single mode requires 17920..526848 physical positions")
    source = config.get("tpot41_source", "single")
    if source not in ("single", "upstream"):
        raise ValueError("expected single or upstream sources")
    control = source == "upstream"
    if control and config.get("optimized", False) is not False:
        raise ValueError("upstream requires optimized=False")
    if control:
        check_upstream_capacity(source_root(source), capacity)
    with _index_controls(config.get("optimized", not control)):
        engine = engine_class(source)
        path = config["model_dir"]
        return TPOT41Backend(engine(path, max_seq_len=capacity), path)
