"""Resolve the model/hardware combination once, before any request enters the engine."""
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Protocol


class Worker(Protocol):
    def health(self) -> bool: ...
    def infer(self, request: dict) -> dict: ...
    def close(self) -> None: ...


Factory = Callable[[dict], Worker]

# Trusted package modules only. Import a native dependency only for its own backend.
_MODULES = {
    ("local", "torch"): "hybridinfer.adapter",
    ("ds41", "ascend950"): "hybridinfer.backends.ascend950.ds41_runtime",
    ("ds41", "tpot41"): "hybridinfer.backends.tpot41",
    ("ds41", "vllm_ascend_model"): "hybridinfer.backends.vllm_ascend.rank",
    ("ds41", "vllm_ascend"): "hybridinfer.backends.vllm_ascend",
}


def available_backends():
    """Built-in routes, not a probe for installed drivers or device availability."""
    return tuple(_MODULES)


def create(config: Mapping, *, extensions: Mapping[tuple[str,str], Factory] | None = None) -> Worker:
    """Create a worker from explicit routes. Never silently change hardware or model."""
    options = dict(config)
    key = options.pop("model", None), options.pop("backend", None)
    if not all(isinstance(s,str) and s for s in key):
        raise ValueError("model and backend are required")
    if key in _MODULES:
        if extensions and key in extensions:
            raise ValueError("cannot replace a built-in route")
        factory = import_module(_MODULES[key]).create
    elif extensions and key in extensions and callable(extensions[key]):
        factory = extensions[key]
    else:
        raise ValueError(f"unsupported model/backend: {key}")
    worker = factory(options)
    if not all(callable(getattr(worker,attr,None)) for attr in ("infer","health","close")):
        close = getattr(worker,"close",None)
        if callable(close):
            close()
        raise TypeError("worker requires infer, health and close")
    return worker
