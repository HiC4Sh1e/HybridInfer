"""Compatibility entry point for existing HybridRSI local/torch process configurations."""
from .backends.cpu.local import Adapter
from .models.local import EngineConfig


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
        from .hardware.ascend950 import enable_graph
        enable_graph(engine)
    return engine
