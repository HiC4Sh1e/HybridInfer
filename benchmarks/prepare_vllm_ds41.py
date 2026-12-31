"""Prepare an isolated vLLM-Ascend worktree using local, pinned Git objects."""
import argparse
import json
from pathlib import Path
import subprocess

from hybridinfer.backends.vllm_ascend.ascend950.compat import audit

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
PLUGIN = "2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1"
BASE_BINDINGS = "bfbb08575e75e717da179ca889144da49bbbb918"
KERNELS = {"pinned": "6c293e996687e56f7deac5209aae749a43646106",
           "track_f": "ebcaa045d20c26459905b32e46478d03c4ae1f91",
           "qli_cp8": "208b2fce96e35efc4bd0bccdf56547b6b6b9607a"}
LOW = "vllm_ascend/models/deepseek_v41/low_latency/"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def prepare(plugin, kernels, dest, profile, mx=False, kernel_dest=None, direct_graphs=False):
    expected = "qli_cp8" if profile == "pinned" else profile
    if profile == "qli_cp8" and not kernel_dest:
        raise ValueError("legacy 208b2fce requires --kernel-dest for the C2 and ui32 fixes")
    if direct_graphs and expected != "qli_cp8":
        raise ValueError("direct graph capture requires the pinned qli_cp8 plugin")
    plugin, kernels, dest = (Path(p).resolve() for p in (plugin, kernels, dest))
    for tree in (plugin, kernels):
        if not (tree / ".git").exists():
            raise ValueError(f"missing Git checkout at {tree}. Run git submodule update --init "
                             "third_party/vllm-ascend third_party/ascend-dsv41-kernels")
    patches = ROOT / "tools" / "vllm_ascend" / "ascend950"
    outputs = [dest] + ([Path(kernel_dest).resolve()] if kernel_dest else [])
    for directory in outputs:
        if directory.exists() or any(directory.is_relative_to(p) for p in (plugin, kernels)):
            raise ValueError("use a new directory outside both source trees")
    if kernel_dest and (outputs[1].is_relative_to(dest) or dest.is_relative_to(outputs[1])):
        raise ValueError("use a separate kernel destination")
    if profile == "pinned":
        for repo, revision in ((plugin, PLUGIN), (kernels, KERNELS[profile])):
            if git(repo, "rev-parse", "HEAD") != revision:
                raise ValueError(f"expected {repo.name} at {revision}. Check the HybridInfer submodule pins")
    git(kernels, "cat-file", "-e", KERNELS[profile] + "^{commit}")
    if not kernel_dest and (git(kernels, "rev-parse", "HEAD") != KERNELS[profile] or git(
            kernels, "status", "--porcelain", "--", "src/dsv41_kernels")):
        raise ValueError(f"use clean kernel sources at {KERNELS[profile]}")
    git(plugin, "cat-file", "-e", PLUGIN + "^{commit}")
    if profile == "track_f":
        git(plugin, "cat-file", "-e", BASE_BINDINGS + "^{commit}")
    git(plugin, "worktree", "add", "--detach", str(dest), PLUGIN)
    if profile == "track_f":
        # Retain fixes to the executor, serial prefill, and Engram from the tip.
        # Only the two Python callers of the new CP8/C1 kernel ABI are replaced.
        git(dest, "restore", "--source=" + BASE_BINDINGS, "--worktree", "--",
            LOW + "attention.py", LOW + "fused_layer.py")
    if mx:
        patch = patches / "vllm-ascend-ds41-mx.patch"
        git(dest, "apply", "--check", str(patch))
        git(dest, "apply", str(patch))
    if direct_graphs:
        # Deferring the final LM head must not collapse a non-terminal layer.
        patch = patches / "vllm-ascend-ds41-tail.patch"
        git(dest, "apply", "--check", str(patch))
        git(dest, "apply", str(patch))
    if kernel_dest:
        git(kernels, "worktree", "add", "--detach", str(outputs[1]), KERNELS[profile])
        kernels = outputs[1]
    # The release submodule already has both the C2 and uint32 fixes.
    if kernel_dest and profile != "pinned":
        patch = patches / ("dsv41-kernels-track-f.patch" if profile == "track_f" else "dsv41-kernels-c2.patch")
        git(kernels, "apply", "--check", str(patch))
        git(kernels, "apply", str(patch))
    report = audit(dest / "vllm_ascend", kernels / "src" / "dsv41_kernels")
    if not report["compatible"] or report["profile"] != expected:
        raise RuntimeError(f"kernel contract failed: {report}")
    return dict(source=profile, plugin=PLUGIN, kernels=KERNELS[profile], mx=mx,
                boundary_patch=bool(kernel_dest and profile == "track_f"),
                c2_patch=bool(kernel_dest and profile == "qli_cp8"), direct_graphs=direct_graphs,
                bindings=BASE_BINDINGS if profile == "track_f" else PLUGIN, **report)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plugin", type=Path, nargs="?", help="external plugin checkout (provide both or neither)")
    p.add_argument("kernels", type=Path, nargs="?", help="external kernel checkout")
    p.add_argument("dest", type=Path, help="new directory for the plugin worktree")
    p.add_argument("--profile", choices=KERNELS, help="default pinned with submodules, track_f with external paths")
    p.add_argument("--kernel-dest", type=Path, help="prepare a separate kernel worktree for building")
    p.add_argument("--direct-graphs", action="store_true", help="limit target tail fusion to the last layer")
    p.add_argument("--mx", action="store_true", help="enable the optional six-row torch_npu cast fallback")
    args = p.parse_args(argv)
    if (args.plugin is None) != (args.kernels is None):
        p.error("specify only DEST or all three paths PLUGIN KERNELS DEST")
    if args.plugin is None:
        args.plugin = THIRD_PARTY / "vllm-ascend"
        args.kernels = THIRD_PARTY / "ascend-dsv41-kernels"
        args.profile = args.profile or "pinned"
    else:
        args.profile = args.profile or "track_f"
    return args


if __name__ == "__main__":
    print(json.dumps(prepare(**vars(parse_args())), indent=2))
