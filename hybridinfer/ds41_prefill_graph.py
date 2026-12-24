"""Compatibility alias for hybridinfer.backends.ascend950.ds41_prefill_graph."""
import sys
from .backends.ascend950 import ds41_prefill_graph as _implementation

sys.modules[__name__] = _implementation
