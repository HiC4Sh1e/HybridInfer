"""Compatibility alias for hybridinfer.core.scheduler."""
import sys
from .core import scheduler as _implementation

sys.modules[__name__] = _implementation
