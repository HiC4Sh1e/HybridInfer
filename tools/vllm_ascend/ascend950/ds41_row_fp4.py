"""Build-time overlay for the qli_cp8 AscendC source snapshot at 208b2fce.

Use on a disposable copy of the ascendc directory BEFORE make check. Other
profiles, the T5 draft, the DSL fallback and the original tree are untouched.
"""
import argparse
import hashlib
from pathlib import Path
import re

TARGETS = {
    "layer_c1_short": "4ce8063b82b99da585b301334549bdf5c8dfade1d5e0c1479e8bd5f1130155ac",
    "layer_l0_swa_bnd": "bbc1a762b3ddc0cec872b12e86822dd5afbac5d29879142c9e827016e9334250",
    "layer_l1_swa_s32": "9929a50d8137d25a93e8e7ed09cfeaffc74b8498bf8df3db525923375d2f3644",
    "layer_l1_swa_s6": "8ec1fd13621b0028be7e916dae734f1de92d9419c3d4e0fbf01f5ce95e07aadf",
    "layer_mla_only_bnd": "ee26a7349acab4d367d9a8a0f72bd718856cffddfdcff37510ee5a64155d2b38",
    "layer_mla_only_cont": "3aa86be1fca7dc3ba3286826f4afad8b40727ccb93e541cc8815c21bd437cc65",
    "local_fp4_target_aic28": "2174bdd7b6690091fbd9d195b875c551ebfe0d03d27f4719d6b5c76bc5b30579",
    "local_fp4_target_aic32": "460fd5add7be7c40f6f19755a294855ad4f03f47008e8fb820d0e654469f1825",
    "local_fp4_target_aic36": "f1be8e87c70a853977ff2ee845d2ad2ba4667d0950656b6665f3008b1856a618",
    "track_f_head": "7459f01d723733d6a56ad91f0b7426a08db88944bf614ea546ad74cdf3638bd2",
    "track_f_head_aic28": "5c210e0166705e84772735781ede175b5972616bbcd4a35739ca669eeba0e2e0",
    "track_f_head_aic36": "e0c285b5a651cd54618cbe1ae312c66bf39d5b473d5274d82c0baa2bfe186588",
    "track_f_m1_20l": "71cb44d9a0ffb4f19d1befaf04b024054f8017ff86c5f00caa4d6659a0b00332",
    "track_f_tail": "3c3fc4198976fbd501c15b5b2fe43deaaf67f5d58b9dafe8ee657055a9e28811",
    "track_f_tail_aic28": "e0b710e35d50151549823860e5abd1e1f8b01d01809b1753f0c31403a069f416",
    "track_f_tail_aic36": "69237422d8f18df55f88aa9b30f6d5474294431065b2775f944a60c623031d90",
}
SIGNATURE = re.compile(
    r"^__simd_vf__ inline void \w+\(__ubuf__ int32_t\* (buf\d+), __ubuf__ float\* buf\d+, "
    r"__ubuf__ int32_t\* buf\d+, __ubuf__ int32_t\* (buf\d+), __ubuf__ int32_t\* buf\d+\)\n\{\n",
    re.M,
)


def rewrite(source, body):
    (match,) = SIGNATURE.finditer(source)
    end = source.index("\n}", match.end())
    old = source[match.end():end]
    if "65535);" not in old or ", 36, " not in old or old.count("asc_scatter(") != 4:
        raise ValueError("unexpected verifier metadata kernel")
    ids, meta = match.groups()
    # Standalone kernels pass separate UB pointers. Track F coalesces the
    # buffers and passes the same root for ids and meta. Its offsets are
    # in int32 elements, not bytes. Verify every access before substituting.
    offsets = re.findall(rf"\b{meta} \+ (\d+)", old)
    if offsets not in (["0", "64", "0", "0", "0", "0"],
                       ["320", "384", "320", "320", "320", "320"]):
        raise ValueError("unknown FP4 metadata UB layout")
    if re.findall(rf"\b{ids} \+ (\d+)", old) != ["0"]:
        raise ValueError("unknown FP4 ID layout")
    address = f"({meta} + {offsets[0]})"
    code = re.sub(r"\bids\b", ids, re.sub(r"\bmeta\b", address, body))
    return source[:match.end()] + code.rstrip() + source[end:]


def apply(directory, *, include_groups=True):
    body = Path(__file__).with_name("ds41_row_fp4.inc").read_text(encoding="utf8")
    edits = {}
    for name, digest in TARGETS.items():
        if not include_groups and name.startswith("track_f_"):
            continue
        path = directory / "generated" / (name + ".asc")
        source = path.read_text(encoding="utf8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise ValueError(f"expected clean 208b2fce input for {name}")
        edits[path] = rewrite(source, body)
    for path, updated in edits.items():
        path.write_text(updated, encoding="utf8", newline="\n")
    return len(edits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ascendc_copy", type=Path)
    parser.add_argument("--skip-track", action="store_true", help="reproduce the partial nine-kernel control")
    args = parser.parse_args()
    print("Rewrote", apply(args.ascendc_copy, include_groups=not args.skip_track), "target metadata kernels")
