"""Check the C2 reindex, C1 and AscendC signatures on CPU. No launches."""
import torch
from dsv41_kernels.attention.source_cache import compile_source_cache, compile_l20_source
from dsv41_kernels.attention.source_consumer import compile_source_consumer


def main():
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-aot", action="store_true",
                        help="require the complete pinned QLI-CP8 shared library")
    args = parser.parse_args()
    from dsv41_kernels._internal import ascendc
    if args.require_aot and not ascendc._LIBRARY.is_file():
        raise RuntimeError(f"build the QLI-CP8 library first: {ascendc._LIBRARY}")
    if ascendc._LIBRARY.is_file():
        symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(ascendc._LIBRARY)], text=True)
        names = [line.split()[-1][6:-7] for line in symbols.splitlines()
                 if line.split()[-1].startswith("dsv41_") and line.endswith("_v1_abi")]
        if args.require_aot and len(set(names)) != 156:
            raise RuntimeError(f"expected 156 pinned QLI-CP8 signatures, found {len(set(names))}")
        if not names or not all(ascendc.program(name) is not None for name in names):
            raise RuntimeError("missing AscendC binding")
        print(f"Read {len(names)} AscendC operator signatures")
    checks = 0
    for stride in (6, 32):
        for index64 in (False, True):
            for flat64 in (False, True):
                for reindex in (None, (9279, 21760, 128, torch.int64)):
                    compile_source_cache(stride, 64, False, 2, 9279, index64, flat64, reindex, True)
                    checks += 1
                compile_l20_source(stride, 128, True, index64, flat64)
                checks += 1
        compile_source_consumer(6, 9279, 21760, 128, torch.int64, ratio=1, prefix_stride=stride)
        checks += 1
    print(f"Checked {checks} source kernel configurations, no NPU launches")


if __name__ == "__main__":
    main()
