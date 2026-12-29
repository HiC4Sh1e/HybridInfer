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
    override = os.getenv("TPOT41_ROOT")
    if mode == "upstream":
        if not override:
            raise RuntimeError("the upstream control requires an explicit TPOT41_ROOT")
        name, marker = "tpot41", "ops_fused.py"
        if (Path(override) / "engine/index_options.py").exists():
            raise RuntimeError("the upstream control cannot use the optimized source")
    else:
        name, marker = _TREES[mode]
    root = (Path(override) if override else _ROOT / name).resolve()
    if not (root / "engine" / marker).is_file() or not (root / "engine" / "__init__.py").is_file():
        raise RuntimeError(
            f"Missing or incompatible TPOT41 {mode} source at {root}. "
            f"Run git submodule update --init third_party/{name} in HybridInfer "
            "or set TPOT41_ROOT to that checkout."
        )
    return root


def check_upstream_capacity(root, capacity):
    """The untouched fa1531f control cannot address 512K plus the system and output."""
    from hashlib import sha256

    known = {
        "adc55b7791c115fcdf257dc3b1246a5166d4b52b844ea2145e0bb4c3d002fc95": 524288,
        "c9365ee0ca731748c5e98d825561bdbcbf05ac37350144d0b8829d16de2068dd": 526848,
    }
    digest = sha256()
    for name in ("engine/backbone.py", "engine/ops_attn.py", "csrc/attn_indexed.asc",
                 "csrc/fused_target_40l.asc"):
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    limit = known.get(digest.hexdigest())
    if limit is None or capacity > limit:
        raise ValueError("unknown or undersized fa1531f control, see tools/prepare_tpot41_control.py")
    return limit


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
