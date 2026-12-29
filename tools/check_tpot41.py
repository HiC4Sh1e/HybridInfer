"""Offline check of the Git pin, source location and optional compiled libraries."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hybridinfer.backends.tpot41.sources import engine_class, source_root


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def verify(mode, built=False):
    module = "third_party/tpot41" + ("-batch" if mode == "batch" else "")
    branch = git(ROOT, "config", "-f", ".gitmodules", "--get", "submodule." + module + ".branch")
    pin = git(ROOT, "rev-parse", ":" + module)
    root = source_root(mode)
    if git(root, "rev-parse", "HEAD") != pin or git(root, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"expected clean {branch} at {pin} for {mode}, check {root}")
    libs = ["moe", "attn_indexed", "attn_normal"]
    if mode == "single":
        libs.extend(("fused_draft_layer", "fused_target_40l_keys", "fused_target_40l_cp8"))
    if built:
        for lib in libs:
            path = root / "csrc" / "build" / f"lib{lib}.so"
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"missing {path}, build {root} first")
    # Each invocation imports only one 'engine'. No group, weights or device.
    cls = engine_class(mode)
    if mode == "single":
        from engine.index_options import IndexOptions, four_kernel_defaults
        with four_kernel_defaults(os.environ) as enabled:
            resolved = IndexOptions.read(os.environ, serving_capacity=526848 if enabled else None)
        print(resolved)
    print(f"{mode} {branch} {pin} {root} {cls.__name__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "batch"))
    parser.add_argument("--built", action="store_true", help="also check the key bisheng .so files")
    args = parser.parse_args()
    verify(args.mode, args.built)
