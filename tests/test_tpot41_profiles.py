import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from hybridinfer.backends.tpot41.ascend950 import tpot41_profiles as tp


def engine(profile):
    enabled = profile != "upstream"
    return SimpleNamespace(
        npu_graph=object(), target_moe=SimpleNamespace(use_mx4_direct=enabled, use_mx8_shared=False),
        draft_moe=SimpleNamespace(use_mx4_direct=enabled),
        fused_target_40l=SimpleNamespace(row_split=profile == "five_rows") if enabled else None,
        _fuse_target_40l=enabled, _fuse_draft_layer=enabled, _fuse_draft_chain=enabled,
        _fuse_verifier_seed=enabled, _fuse_draft_tail_input=enabled)


class NativeProfile(TestCase):
    def test_controls_scoped_to_initialization(self):
        original = {"TPOT41_FUSE_TARGET_ROWS": "1", "TPOT41_MOE_MX8_SHARED": "1", "OTHER": "other"}
        with patch.dict(os.environ, original, clear=True):
            for name in tp.PROFILES:
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    with tp.startup(name):
                        self.assertEqual(os.environ["TPOT41_FUSE_TARGET_ROWS"], str(int(name == "five_rows")))
                        self.assertEqual(os.environ["TPOT41_MOE_MX8_SHARED"], "0")
                        self.assertEqual(os.environ["OTHER"], "other")
                        for key in ("FUSE_TARGET_40L", "FUSE_DRAFT_CHAIN", "MOE_MX4_DIRECT",
                                    "DRAFT_MOE_MX4_DIRECT", "FUSE_DRAFT_TAIL_INPUT", "FUSE_VERIFIER_SEED"):
                            self.assertEqual(os.environ["TPOT41_"+key], str(int(name != "upstream")))
                        raise RuntimeError("test failure")
                self.assertEqual(dict(os.environ), original)

    def test_reject_missing_or_mismatched_graph(self):
        for actual in tp.PROFILES:
            for expected in tp.PROFILES:
                if actual == expected:
                    tp.verify(engine(actual), expected)
                else:
                    with self.assertRaises(RuntimeError):
                        tp.verify(engine(actual), expected)
        broken = engine("five")
        broken._fuse_verifier_seed = False
        with self.assertRaises(RuntimeError):
            tp.verify(broken, "five")
        with self.assertRaises(ValueError):
            tp.options("auto")

    def test_captured_addresses_are_stable(self):
        for name in tp.PROFILES:
            tp.validate(name, {}, [1], "contiguous", 524288)
            for cfg in (dict(fusion="both"), dict(max_slots=2), dict(optimized=True),
                        dict(variants=["v14"]), dict(capture_reindex=True), dict(batch_kernel="dual")):
                with self.assertRaises(ValueError):
                    tp.validate(name, cfg, (1,), "contiguous", 524288)
            for mode, sizes in (("pool", (1,)), ("paged", (1,)), ("contiguous", (1, 2))):
                with self.assertRaises(ValueError):
                    tp.validate(name, {}, sizes, mode, 524288)
            limit = 526336 if name == "five_rows" else 524288
            tp.validate(name, {}, [1], "contiguous", limit)
            with self.assertRaises(ValueError):
                tp.validate(name, {}, (1,), "contiguous", limit+2048)
