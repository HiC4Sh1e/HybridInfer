"""Device-free DS41 layout check using real plugin cache specs and a synthetic layer list."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import triton

from hybridinfer.backends.vllm_ascend.ascend950.options import engine_options
from hybridinfer.backends.vllm_ascend.ascend950.rank import _layout, _copy_block
from hybridinfer.backends.vllm_ascend.ascend950.pages import Pages


def register_caches(cfg):
    from vllm_ascend.models.deepseek_v41.cache_config import (
        STATE_RING_ROWS, make_swa_cache_spec, make_mla_cache_spec, make_index_cache_spec, make_folded_index_cache_spec,
    )
    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
    from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec

    text = cfg.model_config.hf_text_config
    size = cfg.cache_config.block_size
    for i, ratio in enumerate(text.compress_ratios):
        draft = i >= text.num_hidden_layers
        prefix = (f"model.mtp.{i-text.num_hidden_layers}" if draft else f"model.layers.{i}") + ".self_attn."

        def add(name, spec):
            layer = DeepseekV41CacheLayer(cfg, prefix+name, spec)
            if draft:
                layer.is_draft_layer = True

        add("dsa_attn.swa_cache", make_swa_cache_spec(
            block_size=size, window_size=text.sliding_window, head_size=text.head_dim,
            dtype=torch.bfloat16, cache_dtype=cfg.cache_config.cache_dtype))
        if i in text.kv_source_layer_ids:
            add("long_kv_cache", make_mla_cache_spec(
                block_size=size, head_size=text.head_dim, compress_ratio=ratio))
            add("indexer.k_cache", make_index_cache_spec(
                block_size=size, head_size=text.index_head_dim, compress_ratio=ratio))
            if i == text.candidate_source_layer_id:
                add("indexer.k_cache_folded", make_folded_index_cache_spec(block_size=size))
            if ratio == 2:
                add("compressor.state_cache", AscendCircularBufferSpec(
                    block_size=STATE_RING_ROWS, num_kv_heads=1, head_size=2*text.head_dim,
                    dtype=torch.float32, head_size_v=0))


def probe(cfg):
    from vllm.v1.core.kv_cache_planning import (
        _pool_bytes_per_block_from_builder, get_global_kv_cache_groups, get_kv_cache_config_builder, get_kv_cache_configs,
    )
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm_ascend.worker.v2 import attn_utils as attn

    register_caches(cfg)
    layers = [attn.get_kv_cache_layer_configs(cfg)]
    supported = get_supported_kv_cache_layouts(get_current_attn_backends(cfg))
    layout = resolve_kv_cache_layout(cfg, [[item.name for item in supported]], layers[0].values())
    groups = get_global_kv_cache_groups(cfg, layers)
    cfg.adjust_dcp_kv_cache_interleave_size(groups)
    stride = _pool_bytes_per_block_from_builder(get_kv_cache_config_builder(cfg), cfg, groups)
    budget = 8 << 30
    cache, = get_kv_cache_configs(cfg, layers, [budget], groups)
    cache.kv_cache_layout = layout.name
    sizes = _layout(cfg, cache)
    assert 0 < cache.num_blocks*stride <= budget
    pages = Pages(sizes, cache.num_blocks, cfg.model_config.max_model_len, "cpu", lambda ids: None,
                  copy_block=lambda *a: None, max_step=cfg.scheduler_config.max_num_batched_tokens)
    cases = []
    for n in (6144, 16384, 65536, 131072, 262144, 524288):
        prefix = n+1024-128
        with pages.reserve(prefix, pin=True):
            pages.commit(0, prefix)
        with pages.reserve(n+1024+64+4, reuse=True):
            used = 1+pages.live+pages.pinned
            cases.append(dict(length=n, live=pages.live, pinned=pages.pinned,
                              occupied_bytes=used*stride, free=pages.stats()["free"]))
        pages.unpin()

    # Exercise the real views at small capacity. Keep the 8 GiB pool virtual on CPU.
    builder = get_kv_cache_config_builder(cfg)
    small = builder.get_kv_cache_config_from_groups(cfg, cache.kv_cache_groups, num_blocks=8)
    small.kv_cache_layout = layout.name
    cfg.cache_config.num_gpu_blocks = small.num_blocks
    views = attn.allocate_kv_cache_main(small, torch.device("cpu"), layout, [g.block_size for g in sizes])
    assert len(views) == len(layers[0])
    for i in range(len(sizes)):
        _copy_block(views, small, i, 1, 2)
    print(json.dumps(dict(device="cpu", layout=layout.name, views=len(views), groups=len(sizes),
                          block_bytes=stride, allocated_plan=cache.num_blocks*stride, cases=cases)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--trust-remote-code", action="store_true")
    args = p.parse_args()
    opts = engine_options(dict(model_dir=args.model_dir, prefill_chunk=2048, max_seq_len=526336,
                               trust_remote_code=args.trust_remote_code))
    # The specialized kernel eligibility probe requires a device. Use the normal
    # attention layout for this CPU-only check. No model or HCCL group is created.
    opts.update(distributed_executor_backend="external_launcher", additional_config={})
    with patch.dict(os.environ, LOCAL_RANK="0", RANK="0", WORLD_SIZE="8", LOCAL_WORLD_SIZE="8"), \
            patch.object(triton.runtime.driver.active, "get_current_target", side_effect=RuntimeError("CPU")):
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode, CompilationConfig
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.models import registry
        graph = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                                  decode_cudagraph_capture_request_sizes=[1])
        with patch.object(registry, "_run_in_subprocess", lambda fn: fn()):
            cfg = EngineArgs(**opts, compilation_config=graph).create_engine_config()
        with set_current_vllm_config(cfg):
            probe(cfg)


if __name__ == "__main__":
    main()
