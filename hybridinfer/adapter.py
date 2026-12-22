"""HybridRSI process adapter. Only JSON-safe token IDs cross the boundary."""
from .engine import Engine
from .model import EngineConfig


class Adapter(Engine):
    def infer(self, request):
        ids = request["token_ids"]
        count = request.get("max_new_tokens", 1)
        if type(count) is not int or count < 1 or len(ids)+count-1 > self.config.max_seq_len:
            raise ValueError("invalid output length")
        if self.active_ids:
            raise RuntimeError("finish streaming requests before invoking the process adapter")
        try:
            prefix_hits, = self.admit([ids], cache_prompts=True)
            result = self.decode(count)[0]
            return dict(token_ids=result, prefix_hits=prefix_hits)
        finally:
            self.reset()


def create(config: dict):
    return Adapter(EngineConfig(**config))
