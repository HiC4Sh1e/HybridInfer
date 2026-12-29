"""Exercise the build overlay without vendoring or compiling the operator tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import hashlib

from tools.vllm_ascend.ascend950 import ds41_row_fp4 as overlay
from tools.vllm_ascend.ascend950.ds41_row_dsl import BODY


def generated(offset):
    return f"""__simd_vf__ inline void sample(__ubuf__ int32_t* buf1, __ubuf__ float* buf2, __ubuf__ int32_t* buf3, __ubuf__ int32_t* buf4, __ubuf__ int32_t* buf5)
{{
    asc_duplicate_scalar(a, 65535);
    asc_lt_scalar(valid, x, 36, all);
    asc_loadalign_deintlv(ids, hi, buf1 + 0);
    asc_storealign(buf4 + {offset}, zero, all);
    asc_storealign(buf4 + {offset+64}, zero, all);
    asc_scatter(buf5, x, y, valid);
    asc_storealign_1st(buf4 + {offset}, count);
    asc_scatter(buf4 + {offset}, d, y, valid);
    asc_scatter(buf4 + {offset}, x, y, valid);
    asc_scatter(buf4 + {offset}, z, y, valid);
}}
"""


class RowLayout(TestCase):
    def test_preserves_both_ub_layouts(self):
        body = Path(overlay.__file__).with_suffix(".inc").read_text(encoding="utf8")
        for offset in (0, 320):
            edited = overlay.rewrite(generated(offset), body)
            self.assertEqual(edited.count(f"(buf4 + {offset})"), 6)
            self.assertIn(f"asc_storealign_1st((buf4 + {offset}), count)", edited)
            self.assertNotIn("buf4 + 0", edited if offset else "")
        with self.assertRaisesRegex(ValueError, "layout"):
            overlay.rewrite(generated(384), body)

    def test_refuse_mismatch_before_touching_first_file(self):
        with TemporaryDirectory() as d:
            folder = Path(d)/"generated"
            folder.mkdir()
            good = generated(320)
            for name in ("first", "second"):
                (folder/(name+".asc")).write_text(good, encoding="utf8")
            with patch.object(overlay, "TARGETS", {"first": hashlib.sha256(good.encode()).hexdigest(),
                                                  "second": "unknown"}):
                with self.assertRaisesRegex(ValueError, "clean"):
                    overlay.apply(Path(d))
            self.assertEqual((folder/"first.asc").read_text(encoding="utf8"), good)

    def test_dsl_metadata_matches_scalar_order_with_duplicate_and_padded_ids(self):
        from types import SimpleNamespace as NS
        import numpy as np
        # Execute only our fixed vector-expression body with a NumPy register
        # stub. Check the 128-word ABI, including all invalid and padding rows.
        def scatter(dst, v, idx, mask):
            self.assertEqual(len(set(idx[mask])), 36)
            dst[idx[mask]] = v[mask]

        def binary(op):
            return lambda x, y, mask: np.where(mask, op(x, y), 0)

        reg = NS(vdups=lambda x, dtype: np.full(64, x, dtype=dtype),
                 vadd=binary(np.add), vadds=binary(np.add), vmul=binary(np.multiply),
                 vshr=binary(np.right_shift), vshl=binary(np.left_shift),
                 vbitwise_or=binary(np.bitwise_or), vgt=binary(np.greater), veq=binary(np.equal),
                 vselect=lambda x, y, cond_mask: np.where(cond_mask, x, y),
                 vreinterpret=lambda x, dtype: x.view(dtype),
                 vgather_reg=lambda data, idx: data[idx],
                 vstore=lambda dst, i, v, mask: dst.__setitem__(slice(i, i+64), v),
                 vmem_bar=lambda mode: None, vscatter=scatter,
                 vstore_first=lambda dst, i, v: dst.__setitem__(i, v[0]))
        lanes = np.arange(64, dtype=np.int32)
        rng = np.random.default_rng(41)
        for count in range(1, 7):
            ids = rng.integers(0, 384, 64, dtype=np.int32)
            ids[:3] = 383
            ids[6*count:] = 0
            meta = np.full(128, -1, np.int32)
            expect = np.zeros(128, np.int32)
            expect[0] = 36
            for t in range(6):
                order = sorted(range(6*t, 6*t+6), key=lambda i: (ids[i], i))
                for u, lane in enumerate(order, 6*t):
                    expect[1+u] = ids[lane] | (1 << (10+t)) | (u << 16) | (1 << 22)
                    expect[40+u] = lane
                    expect[80+u] = u*8 + t
            exec(BODY, dict(d=NS(range_constexpr=range), dt=np, reg=reg, meta=meta, lanes=lanes,
                            exp=ids, m=lanes<64, valid=lanes<36, zero=lanes*0, one=lanes*0+1))
            np.testing.assert_array_equal(meta, expect)

    def test_every_valid_route_has_one_owner_and_never_shares_its_down_splits(self):
        for i in range(36):
            self.assertEqual((43*i) >> 8, i//6)
        for row in range(6):
            groups = [{i for i in range(6) if (6*row+i)%4 == lane} for lane in range(4)]
            self.assertCountEqual(groups, [{0,4},{1,5},{2},{3}])
