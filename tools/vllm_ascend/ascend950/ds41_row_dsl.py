"""Apply T6 row-local FP4 routing to runtime-compiled layers in a disposable source tree."""
import argparse
import hashlib
from pathlib import Path
from textwrap import indent

SOURCE = "939b735bd90e34038e9328454f5aded95a44a640a7f4bc678296d8eaccf0b7d0"

# Keep the metadata ABI used by the paired AOT overlay in ds41_row_fp4.inc.
# One live route per descriptor. Each of the six tokens owns six slots.
BODY = """\
token = reg.vshr(reg.vmul(lanes, reg.vdups(dt.int32(43), dtype=dt.int32), mask=m), 8, mask=m)
base = reg.vmul(token, reg.vdups(dt.int32(6), dtype=dt.int32), mask=m)
route_key = reg.vbitwise_or(reg.vshl(exp, 6, mask=m), lanes, mask=m)
ordinal = base
row_bit = zero
for r in d.range_constexpr(6):
    idx = reg.vselect(reg.vadds(base, dt.int32(r), mask=m), zero, cond_mask=valid)
    other = reg.vgather_reg(route_key, reg.vreinterpret(idx, dt.uint32))
    larger = reg.vgt(route_key, other, mask=valid)
    ordinal = reg.vadd(ordinal, reg.vselect(one, zero, cond_mask=larger), mask=m)
    same_row = reg.veq(token, reg.vdups(dt.int32(r), dtype=dt.int32), mask=m)
    row_bit = reg.vselect(reg.vdups(dt.int32(1 << (10 + r)), dtype=dt.int32), row_bit, cond_mask=same_row)
entry = reg.vbitwise_or(reg.vbitwise_or(exp, row_bit, mask=m), reg.vshl(ordinal, 16, mask=m), mask=m)
entry = reg.vadds(entry, dt.int32(4194304), mask=m)
ord_token = reg.vbitwise_or(reg.vshl(ordinal, 3, mask=m), token, mask=m)
reg.vstore(meta, 0, zero, m)
reg.vstore(meta, 64, zero, m)
reg.vmem_bar(mode="vst_vld")
reg.vstore_first(meta, 0, reg.vdups(dt.int32(36), dtype=dt.int32))
reg.vscatter(meta, entry, reg.vreinterpret(reg.vadd(ordinal, one, mask=m), dt.uint32), mask=valid)
reg.vscatter(meta, lanes, reg.vreinterpret(reg.vadds(ordinal, dt.int32(40), mask=m), dt.uint32), mask=valid)
reg.vscatter(meta, ord_token, reg.vreinterpret(reg.vadds(ordinal, dt.int32(80), mask=m), dt.uint32), mask=valid)
reg.vmem_bar(mode="vst_vld")
"""


def apply(path):
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE:
        raise ValueError("expected clean 208b2fce fp4_moe.py")
    pad = " "*20
    start = source.index(pad+"pf = reg.vmaxs", source.index("def _build_fp4_dedup_meta"))
    end = source.index("                vec_pipe_barrier(PIPE.ALL)", start)
    block = (pad + "if d.const_expr(draft or prefill):\n" + indent(source[start:end], " "*4)
             + pad + "else:\n" + indent(BODY, pad+" "*4))
    updated = source[:start]+block+source[end:]
    compile(updated, str(path), "exec")
    path.write_text(updated, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp4_moe_copy", type=Path)
    apply(parser.parse_args().fp4_moe_copy)
