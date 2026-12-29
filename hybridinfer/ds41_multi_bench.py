"""Compatibility alias for hybridinfer.experiments.ds41_multi_bench."""
import sys
from hybridinfer.experiments import ds41_multi_bench as _implementation

sys.modules[__name__] = _implementation
