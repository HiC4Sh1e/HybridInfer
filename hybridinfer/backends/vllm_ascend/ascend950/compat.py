"""Read the two upstream Python trees without loading drivers or running upstream code."""
import argparse
import ast
import json
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path


def _read(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _constant(tree, key):
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in stmt.targets):
            return ast.literal_eval(stmt.value)
    return None


def audit(plugin, kernels):
    """Check lazy exports as well as the caller's Track F keyword contract."""
    plugin, kernels = Path(plugin), Path(kernels)
    low = plugin / "models" / "deepseek_v41" / "low_latency"
    sources = [low / (s + ".py") for s in (
        "__init__", "attention", "engram", "executor", "fused_layer", "moe", "runtime", "spec_decode")]
    sources += [plugin / "distributed" / "ubmem_comm.py",
                plugin / "distributed" / "device_communicators" / "npu_communicator.py",
                plugin / "worker" / "v2" / "decode_specialization.py"]
    required = set()
    calls = {}
    for path in sources:
        for node in ast.walk(_read(path)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("dsv41_kernels."):
                required.update((node.module, item.name) for item in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
                    "build_fused_group_descriptor", "launch_fused_decode_group"):
                calls.setdefault(node.func.id, set()).update(k.arg for k in node.keywords if k.arg)

    @lru_cache(None)
    def definitions(path):
        if not path.is_file():
            return {}, {}
        tree = _read(path)
        symbols = {n.name:n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        exports = _constant(tree, "_EXPORTS")
        if exports is None and path.name == "__init__.py":
            public = set(_constant(tree, "__all__") or ())
            exports = {item.name:node.module for node in ast.walk(tree)
                       if isinstance(node, ast.ImportFrom) and node.level == 1
                       for item in node.names if item.name in public}
        return symbols, exports or {}

    missing = []
    for module, name in sorted(required):
        path = kernels.joinpath(*module.split(".")[1:])
        symbols, lazy = definitions(path / "__init__.py" if path.is_dir() else path.with_suffix(".py"))
        if name in lazy:
            symbols, _ = definitions(path / (lazy[name] + ".py"))
        if name not in symbols:
            missing.append(module + "." + name)
            continue
        if name in calls:
            args = symbols[name].args
            allowed = {arg.arg for arg in (*args.args, *args.kwonlyargs)}
            if args.kwarg is None:
                missing.extend(name + "." + k for k in sorted(calls[name] - allowed))
    abi = _constant(_read(kernels / "abi.py"), "ABI_VERSION")
    if abi != "1.0":
        missing.append("dsv41_kernels.ABI_VERSION=1.0")
    if set(calls) != {"build_fused_group_descriptor", "launch_fused_decode_group"}:
        missing.append("Track F calls")
    cp8 = any(mod.endswith(".qli_cp8") for mod, _ in required)
    return dict(abi=abi, profile="qli_cp8" if cp8 else "track_f", imports=len(required),
                missing=missing, compatible=not missing)


def installed():
    roots = []
    for name in ("vllm_ascend", "dsv41_kernels"):
        spec = find_spec(name)
        if spec is None or not spec.origin:
            raise RuntimeError(f"missing {name}, see docs/VLLM-ASCEND.md")
        roots.append(Path(spec.origin).parent)
    try:
        info = audit(*roots)
    except (OSError, SyntaxError, ValueError) as exc:
        raise RuntimeError(f"cannot inspect DS41 plugin and kernels: {exc}") from exc
    if not info["compatible"]:
        raise RuntimeError("incompatible DS41 kernel package: " + ", ".join(info["missing"]))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plugin", type=Path, help="vllm-ascend checkout")
    p.add_argument("kernels", type=Path, help="ascend-dsv41-kernels checkout")
    a = p.parse_args()
    info = audit(a.plugin / "vllm_ascend", a.kernels / "src" / "dsv41_kernels")
    print(json.dumps(info, indent=2))
    raise SystemExit(0 if info["compatible"] else 1)
