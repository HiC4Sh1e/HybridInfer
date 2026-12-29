"""Public factories, with lazy imports for the local decoder and scheduler."""
from importlib import import_module

from .core.factory import Worker, available_backends, available_hardware, create

_LOCAL = {"Engine": ".backends.cpu.engine", "EngineConfig": ".models.local",
          "ContinuousBatcher": ".core.scheduler", "TokenEvent": ".core.scheduler"}

__all__ = [*_LOCAL, "Worker", "available_backends", "available_hardware", "create"]


def __getattr__(name):
    if name not in _LOCAL:
        raise AttributeError(name)
    value = getattr(import_module(_LOCAL[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _LOCAL.keys())
