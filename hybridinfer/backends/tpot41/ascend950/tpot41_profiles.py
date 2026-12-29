"""Scoped TPOT41 startup controls and historical five-kernel profiles."""
from contextlib import contextmanager
import os

PROFILES = ("upstream", "five", "five_rows")
_SWITCHES = ("MOE_MX4_DIRECT", "DRAFT_MOE_MX4_DIRECT", "FUSE_DRAFT_LAYER", "FUSE_DRAFT_CHAIN",
             "FUSE_TARGET_40L", "FUSE_BOOKEND_PAIRS", "FUSE_VERIFIER_SEED", "FUSE_DRAFT_TAIL_INPUT")


def options(profile):
    if profile not in PROFILES:
        raise ValueError("expected upstream, five or five_rows")
    active = profile != "upstream"
    return {"TPOT41_"+key: str(int(active)) for key in _SWITCHES} | {
        "TPOT41_MOE_MX8_SHARED": "0", "TPOT41_FUSE_NORMAL_MOE": "0",
        "TPOT41_FUSE_NORMAL_CHAIN": "0", "TPOT41_FUSE_INDEXED_MOE": "0",
        "TPOT41_FUSE_TARGET_ROWS": str(int(profile == "five_rows"))}


def startup(profile):
    return startup_flags(options(profile))


@contextmanager
def startup_flags(flags):
    """A dedicated process per rank. Only the constructor reads these controls."""
    original = {key: os.environ.get(key) for key in flags}
    try:
        os.environ.update(flags)
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def validate(profile, config, sizes, mode, capacity):
    options(profile)
    if (tuple(sizes) != (1,) or config.get("max_slots", 1) != 1 or mode != "contiguous"
            or config.get("fusion", "none") != "none" or config.get("variants")
            or config.get("mixed_profiles") or config.get("optimized") or config.get("capture_reindex")
            or config.get("batch_kernel", "stock") != "stock" or config.get("batch_long_index", "v11") != "v11"):
        raise ValueError("native TPOT41 profiles require one contiguous slot and no legacy plan selection")
    limit = 526336 if profile == "five_rows" else 524288
    if type(capacity) is not int or capacity > limit:
        raise ValueError("invalid capacity for the indexed metadata stride of this build")


def verify(engine, profile):
    options(profile)
    active = profile != "upstream"
    observed = (engine.target_moe.use_mx4_direct, engine.draft_moe.use_mx4_direct,
                engine._fuse_target_40l, engine._fuse_draft_layer, engine._fuse_draft_chain,
                engine._fuse_verifier_seed, engine._fuse_draft_tail_input,
                engine.fused_target_40l is not None)
    if (engine.npu_graph is None or engine.target_moe.use_mx8_shared
            or any(v != active for v in observed)
            or getattr(engine.fused_target_40l, "row_split", False) != (profile == "five_rows")):
        raise RuntimeError("TPOT41 graph does not match the selected profile")
