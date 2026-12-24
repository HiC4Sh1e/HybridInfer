"""Compatibility alias for hybridinfer.models.local."""
import sys
from .models import local as _implementation

sys.modules[__name__] = _implementation
