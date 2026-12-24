"""Compatibility alias for hybridinfer.core.cache."""
import sys
from .core import cache as _implementation

sys.modules[__name__] = _implementation
