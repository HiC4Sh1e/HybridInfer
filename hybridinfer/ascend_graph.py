"""Compatibility alias for hybridinfer.backends.ascend_graph."""
import sys
from .backends import ascend_graph as _implementation

sys.modules[__name__] = _implementation
