"""Resolve the model/hardware combination once, before any request enters the engine."""
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Protocol


class Worker(Protocol):
    def health(self) -> bool: ...
    def infer(self, request: dict) -> dict: ...
    def close(self) -> None: ...


Factory = Callable[[dict], Worker]

# A fixed registry keeps imports lazy. Hardware is scoped to a backend.
_MODULES = {
    ("local", "cpu"): {"cpu": "hybridinfer.backends.cpu"},
    ("ds41", "tpot41"): {"ascend950": "hybridinfer.backends.tpot41.ascend950"},
    ("ds41", "vllm-ascend"): {"ascend950": "hybridinfer.backends.vllm_ascend.ascend950"},
}
_ALIASES = {
    "ascend950": ("tpot41", "batch"),
    "vllm_ascend_model": ("vllm-ascend", "direct"),
    "vllm_ascend": ("vllm-ascend", "engine"),
}


def available_backends():
    """Public routes. Legacy local/torch remains a compatibility alias."""
    return tuple(_MODULES)


def available_hardware(model: str, backend: str):
    """Declared implementations, without loading the accelerator stack."""
    return tuple(_MODULES.get((model, backend), ()))


def create(config: Mapping, *, extensions: Mapping[tuple[str, str], Factory] | None = None) -> Worker:
    """Resolve one implementation at startup. Never silently change hardware."""
    options = dict(config)
    key = options.pop("model", None), options.pop("backend", None)
    if not all(isinstance(s, str) and s for s in key):
        raise ValueError("model and backend are required")
    requested = key
    if key[0] == "ds41" and key[1] in _ALIASES:
        backend, mode = _ALIASES[key[1]]
        if options.setdefault("mode", mode) != mode:
            raise ValueError("legacy backend conflicts with mode")
        key = key[0], backend

    if key in _MODULES or key == ("local", "torch"):
        if extensions and (key in extensions or requested in extensions):
            raise ValueError("cannot replace a built-in route")
        if key == ("local", "torch"):
            if "hardware" in options:
                raise ValueError("use device for the local torch example")
            module = "hybridinfer.adapter"
        else:
            hardware = options.pop("hardware", "cpu" if key == ("local", "cpu") else "ascend950")
            if not isinstance(hardware, str) or hardware not in _MODULES[key]:
                raise ValueError(f"unsupported hardware for {key}: {hardware}")
            module = _MODULES[key][hardware]
        factory = import_module(module).create
    elif extensions and key in extensions and callable(extensions[key]):
        factory = extensions[key]
    else:
        raise ValueError(f"unsupported model/backend: {key}")

    worker = factory(options)
    if not all(callable(getattr(worker, attr, None)) for attr in ("infer", "health", "close")):
        close = getattr(worker, "close", None)
        if callable(close):
            close()
        raise TypeError("worker requires infer, health and close")
    return worker
