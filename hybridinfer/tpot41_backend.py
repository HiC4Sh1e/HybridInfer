"""Compatibility alias for hybridinfer.backends.tpot41.ascend950.single."""
import sys
from hybridinfer.backends.tpot41.ascend950 import single as _implementation

sys.modules[__name__] = _implementation
