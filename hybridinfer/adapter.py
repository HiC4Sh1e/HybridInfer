"""HybridRSI process adapter. Only JSON-safe token IDs cross the boundary."""
from .core.engine import Engine
from .models.local import EngineConfig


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
    options = dict(config)
    graph = options.pop("graph", False)
    packed = options.pop("packed_decode", False)
    if type(graph) is not bool or type(packed) is not bool:
        raise ValueError("graph and packed_decode must be booleans")
    cfg = EngineConfig(**options)
    if graph and cfg.device.split(":")[0] != "npu":
        raise ValueError("graph requires an Ascend NPU")
    engine = Adapter(cfg, packed_decode=packed)
    if graph:
        from .backends.ascend_graph import enable_graph
        enable_graph(engine)
    return engine
