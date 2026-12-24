"""Compatibility alias for hybridinfer.backends.ascend950.ds41_fused."""
import sys
from .backends.ascend950 import ds41_fused as _implementation

sys.modules[__name__] = _implementation
