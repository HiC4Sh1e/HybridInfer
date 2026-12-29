"""Checkpoint validation and model settings shared by the two DS41 launchers."""
import json
from pathlib import Path


def engine_options(config):
    """Build a narrow, reproducible DS41 profile before initializing vLLM."""
    cfg = dict(config)
    model = cfg.pop("model_dir", None)
    if not model:
        raise ValueError("a local DS41 model_dir is required")
    path = Path(model).resolve()
    data = json.loads((path / "config.json").read_text(encoding="utf-8"))
    text = data.get("text_config", data)
    if ("DeepseekV41ForCausalLM" not in data.get("architectures", [])
            or (text.get("vocab_size"), text.get("hidden_size"), text.get("num_hidden_layers"),
                text.get("candidate_source_layer_id"), text.get("num_nextn_predict_layers"))
            != (129280, 5120, 40, 20, 3)
            or data.get("quantization_config", {}).get("quant_method") != "fp8"):
        raise ValueError("expected the FP8 DeepSeek-V4.1-Flash checkpoint with three DSpark layers")
    capacity = cfg.pop("max_seq_len", 16384)
    chunk = cfg.pop("prefill_chunk", min(8192, capacity // 128 * 128) if type(capacity) is int else 0)
    slots = cfg.pop("max_slots", 1)
    if type(slots) is not int or slots != 1 or cfg.pop("batch_prefill", "serial") != "serial":
        raise ValueError("latency_specialized requires max_slots=1 and serial prefill")
    if type(capacity) is not int or not 128 <= capacity <= min(text["max_position_embeddings"], 1048576):
        raise ValueError("invalid max_seq_len for this checkpoint")
    if type(chunk) is not int or not 128 <= chunk <= capacity or chunk % 128:
        raise ValueError("prefill_chunk must be a multiple of 128 within max_seq_len")
    memory = cfg.pop("gpu_memory_utilization", 0.90)
    if type(memory) not in (float, int) or not 0 < memory <= 1:
        raise ValueError("invalid gpu_memory_utilization")
    prefix = cfg.pop("enable_prefix_caching", False)
    trust = cfg.pop("trust_remote_code", False)
    if type(prefix) is not bool or type(trust) is not bool:
        raise ValueError("enable_prefix_caching and trust_remote_code must be booleans")
    if cfg:
        raise ValueError(f"unsupported vLLM-Ascend options: {sorted(cfg)}")
    return dict(model=str(path), tokenizer_mode="deepseek_v41", trust_remote_code=trust,
                tensor_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1,
                enable_expert_parallel=False, distributed_executor_backend="mp",
                max_model_len=capacity, max_num_seqs=1, max_num_batched_tokens=chunk,
                gpu_memory_utilization=memory, enable_chunked_prefill=True,
                enable_prefix_caching=prefix, swa_bounded_replay=False, block_size=128,
                quantization="deepseek_v4_fp8", safetensors_load_strategy="prefetch",
                engram_config=dict(cpu_offload=False),
                async_scheduling=True, stream_interval=1, disable_log_stats=True,
                per_request_spec_decode_metrics="summary",
                speculative_config=dict(method="dspark", num_speculative_tokens=5),
                additional_config=dict(decode_backend="latency_specialized"))
