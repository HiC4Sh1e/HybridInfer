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

    def __init__(self, runtime):
        if runtime.world != 8:
            raise ValueError("TPOT41 requires exactly eight ranks")
        self.runtime = runtime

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
            self.runtime.close()
            self.runtime = None


def create(config):
    """Import TPOT41 only inside a correctly initialized TPOT41 worker."""
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8 or dist.get_backend() != "hccl":
        raise RuntimeError("initialize an eight-rank HCCL group before creating this adapter")
    from ..sources import engine_class

    capacity = config.get("max_seq_len", 526848)
    if type(capacity) is not int or not 17920 <= capacity <= 526848:
        raise ValueError("single mode requires 17920..526848 physical positions")
    with _index_controls(config.get("optimized", True)):
        engine = engine_class("single")
        return TPOT41Backend(engine(config["model_dir"], max_seq_len=capacity))
