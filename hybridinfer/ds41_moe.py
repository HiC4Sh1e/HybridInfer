"""Compatibility alias for hybridinfer.backends.ascend950.ds41_moe."""
import sys
from .backends.ascend950 import ds41_moe as _implementation

sys.modules[__name__] = _implementation
