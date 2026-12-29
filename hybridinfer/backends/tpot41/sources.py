"""Resolve the matching external TPOT41 tree once, before creating an engine."""
from importlib import import_module
import os
from pathlib import Path
import sys


# Gitlinks in the superproject are the authoritative revision pins.
_ROOT = Path(__file__).resolve().parents[3] / "third_party"
_TREES = {"single": ("tpot41", "index_options.py"),
          "batch": ("tpot41-batch", "megamla.py")}


def source_root(mode):
    name, marker = _TREES[mode]
    override = os.getenv("TPOT41_ROOT")
    root = (Path(override) if override else _ROOT / name).resolve()
    if not (root / "engine" / marker).is_file() or not (root / "engine" / "__init__.py").is_file():
        raise RuntimeError(
            f"Missing or incompatible TPOT41 {mode} source at {root}. "
            f"Run git submodule update --init third_party/{name} in HybridInfer "
            "or set TPOT41_ROOT to that checkout."
        )
    return root


def engine_class(mode):
    """Two incompatible trees both export 'engine'. Never swap it in a live rank."""
    root = source_root(mode)
    loaded = sys.modules.get("engine")
    expected = (root / "engine" / "__init__.py").resolve()
    if loaded is not None and Path(getattr(loaded, "__file__", "") or "").resolve() != expected:
        raise RuntimeError(f"another TPOT41 engine is loaded, start fresh ranks for {root}")
    if loaded is None:
        sys.path.insert(0, str(root))
        try:
            loaded = import_module("engine")
        finally:
            sys.path.pop(0)
    if Path(loaded.__file__).resolve() != expected:
        raise RuntimeError(f"engine did not resolve to {root}")
    return loaded.TPOTEngine
