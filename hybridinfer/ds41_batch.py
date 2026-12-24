"""Compatibility alias for hybridinfer.backends.ascend950.ds41_batch."""
import sys
from .backends.ascend950 import ds41_batch as _implementation

sys.modules[__name__] = _implementation
