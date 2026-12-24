"""Compatibility alias for hybridinfer.core.snapshot."""
import sys
from .core import snapshot as _implementation

sys.modules[__name__] = _implementation
