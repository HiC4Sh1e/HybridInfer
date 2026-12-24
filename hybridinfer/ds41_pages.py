"""Compatibility alias for hybridinfer.backends.ascend950.ds41_pages."""
import sys
from .backends.ascend950 import ds41_pages as _implementation

sys.modules[__name__] = _implementation
