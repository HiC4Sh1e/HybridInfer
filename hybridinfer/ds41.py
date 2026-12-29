"""Compatibility alias for hybridinfer.backends.tpot41.ascend950.ds41."""
import sys
from hybridinfer.backends.tpot41.ascend950 import ds41 as _implementation

sys.modules[__name__] = _implementation
