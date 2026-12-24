"""Compatibility alias for hybridinfer.core.engine."""
import sys
from .core import engine as _implementation

sys.modules[__name__] = _implementation
