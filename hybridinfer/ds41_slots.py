"""Compatibility alias for hybridinfer.backends.ascend950.ds41_slots."""
import sys
from .backends.ascend950 import ds41_slots as _implementation

sys.modules[__name__] = _implementation
