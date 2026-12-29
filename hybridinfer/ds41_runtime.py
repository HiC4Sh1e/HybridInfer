"""Compatibility alias for hybridinfer.backends.tpot41.ascend950.ds41_runtime."""
import sys
from hybridinfer.backends.tpot41.ascend950 import ds41_runtime as _implementation

sys.modules[__name__] = _implementation
