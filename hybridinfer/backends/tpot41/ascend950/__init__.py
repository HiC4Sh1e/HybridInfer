"""Ascend 950 TP8. Select a graph ABI once, before loading the weights."""

_BATCH_OPTIONS = {
    "batch_sizes", "batch_prefill", "batch_mode", "batch_kernel", "batch_long_index",
    "batch_index_min_tokens", "max_slots", "kv_mode", "prefix_hit_rate", "page_mib",
    "share_pages", "private_keys", "mixed_profiles", "shared_embed", "prefill_graph",
    "prefill_chunk", "variants", "fusion", "capture_reindex", "tpot41_profile",
}


def create(config):
    batch = _BATCH_OPTIONS.intersection(config)
    mode = config.pop("mode", "batch" if batch else "single")
    if mode == "single":
        if batch:
            raise ValueError(f"single mode cannot use batch options: {sorted(batch)}")
        from .single import create as make_worker
    elif mode == "batch":
        if "tpot41_source" in config:
            raise ValueError("tpot41_source is only for single mode")
        from .ds41_runtime import create as make_worker
    else:
        raise ValueError("tpot41 mode must be single or batch")
    return make_worker(config)
