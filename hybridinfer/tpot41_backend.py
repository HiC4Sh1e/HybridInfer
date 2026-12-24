"""Compatibility alias for hybridinfer.backends.tpot41."""
import sys
from .backends import tpot41 as _implementation

sys.modules[__name__] = _implementation
