"""Compatibility alias for hybridinfer.backends.ascend950.ds41."""
import sys
from .backends.ascend950 import ds41 as _implementation

sys.modules[__name__] = _implementation
