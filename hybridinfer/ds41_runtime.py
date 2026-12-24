"""Compatibility alias for hybridinfer.backends.ascend950.ds41_runtime."""
import sys
from .backends.ascend950 import ds41_runtime as _implementation

sys.modules[__name__] = _implementation
