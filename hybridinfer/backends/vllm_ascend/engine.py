"""A single HybridInfer controller owns a vLLM V1 engine and its eight NPU workers."""
import json
import os
import time
from itertools import count
from math import ceil
from pathlib import Path
from threading import Lock

from .compat import installed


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


def _timing(deliveries, start, end, tokens):
    """DELTA outputs share a timestamp per engine step, including the first one."""
    first, last = deliveries[0][0], deliveries[-1][0]
    gaps = [0.] * (deliveries[0][1] - 1)
    for (before, _), (after, n) in zip(deliveries, deliveries[1:]):
        gaps.append((after - before) / 1e6)
        gaps.extend([0.] * (n - 1))
    gaps.sort()
    return dict(ttft_ms=(first-start)/1e6, elapsed_ms=(end-start)/1e6,
                tpot_ms=(last-first)/1e6/(tokens-1) if tokens > 1 else None,
                delivery_count=len(deliveries), itl_samples=len(gaps),
                **{f"itl_p{q}_ms": gaps[ceil(q*len(gaps)/100)-1] if gaps else None
                   for q in (50, 95, 99)})


class VLLMAscendWorker:
    def __init__(self, engine, options, profile, tokens_input, params):
        self.engine, self.options, self.profile = engine, options, profile
        self._tokens_input, self._params = tokens_input, params
        self._ids, self._lock = count(), Lock()
        self._failed = False

    def health(self):
        engine = self.engine
        if engine is None or self._failed:
            return False
        try:
            engine.engine_core.ensure_alive()
        except Exception:
            return False
        return True

    def infer(self, request):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("latency_specialized already has an active request")
        try:
            if not self.health():
                raise RuntimeError("vLLM engine is closed or unhealthy")
            if set(request) - {"token_ids", "max_new_tokens", "ignore_eos"}:
                raise ValueError("expected token_ids, max_new_tokens and optional ignore_eos")
            ids = request.get("token_ids")
            nested = isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list)
            if nested:
                ids = ids[0]
            if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 129280 for t in ids):
                raise ValueError("expected one nonempty DS41 token_ids sequence (B1 only)")
            limit, ignore = request.get("max_new_tokens", 32), request.get("ignore_eos", False)
            if type(ignore) is not bool or type(limit) is not int or limit < 1:
                raise ValueError("invalid max_new_tokens or ignore_eos")
            if len(ids) + limit > self.options["max_model_len"]:
                raise ValueError("prompt plus output exceeds max_seq_len")
            return self._run(list(ids), limit, ignore, nested)
        finally:
            self._lock.release()

    def _run(self, ids, limit, ignore, nested):
        engine = self.engine
        prompt = self._tokens_input(ids)
        params = self._params(limit, ignore)
        rid = f"hybrid-{next(self._ids)}"
        output, deliveries = [], []
        hits = None
        start = time.perf_counter_ns()
        try:
            engine.add_request(rid, prompt, params)
            while engine.has_unfinished_requests():
                results = engine.step()
                stamp = time.perf_counter_ns()
                for row in results:
                    if row.request_id != rid or len(row.outputs) != 1:
                        raise RuntimeError("unexpected vLLM request or sequence")
                    seq = row.outputs[0]
                    if row.num_cached_tokens is not None:
                        hits = row.num_cached_tokens
                    if seq.token_ids:
                        deliveries.append((stamp, len(seq.token_ids)))
                        output.extend(seq.token_ids)
                    if len(output) > limit:
                        raise RuntimeError("DELTA output exceeded max_new_tokens")
                    if not row.finished:
                        continue
                    if (not output or seq.finish_reason not in ("stop", "length")
                            or ((ignore or seq.finish_reason == "length") and len(output) != limit)):
                        raise RuntimeError(f"incomplete vLLM generation: {seq.finish_reason}")
                    spec = seq.spec_decode_metrics
                    stats = _timing(deliveries, start, stamp, len(output))
                    stats["speculative_decoding"] = spec.to_dict() if spec is not None else None
                    return dict(backend="vllm_ascend", profile=self.profile,
                                token_ids=[output] if nested else output, cache_hits=[hits],
                                finish_reason=seq.finish_reason, stats=stats)
            raise RuntimeError("vLLM stopped without a final output")
        except BaseException:
            try:
                engine.abort_request([rid])
                self._failed = engine.has_unfinished_requests()
            except Exception:
                self._failed = True
            raise

    def reset_prefix_cache(self):
        with self._lock:
            if not self.health():
                raise RuntimeError("vLLM engine is closed or unhealthy")
            return self.engine.reset_prefix_cache()

    def close(self):
        with self._lock:
            if self.engine is not None:
                self.engine.engine_core.shutdown()
                self.engine = None


def create(config):
    options = engine_options(config)
    import torch.distributed as dist

    if dist.is_initialized() or os.environ.get("WORLD_SIZE", "1") != "1" or "LOCAL_RANK" in os.environ:
        raise RuntimeError("launch one controller without torchrun or a parent process group")
    profile = installed()["profile"]
    import vllm
    if vllm.__version__.split("+")[0] != "0.35.0":
        raise RuntimeError("DS41 graph capture requires vLLM 0.35.0")
    from vllm.config.compilation import CUDAGraphMode, CompilationConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.inputs import tokens_input
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.llm_engine import LLMEngine

    def params(limit, ignore):
        return SamplingParams(temperature=0., max_tokens=limit, ignore_eos=ignore,
                              detokenize=False, output_kind=RequestOutputKind.DELTA)

    graph = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                              decode_cudagraph_capture_request_sizes=[1])
    args = EngineArgs(**options, compilation_config=graph)
    engine = LLMEngine.from_engine_args(args, enable_multiprocessing=True)
    try:
        cfg = engine.vllm_config
        if (cfg.device_config.device_type != "npu" or cfg.parallel_config.tensor_parallel_size != 8
                or cfg.scheduler_config.max_num_seqs != 1
                or cfg.engram_config is None or cfg.engram_config.cpu_offload
                or cfg.compilation_config.cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
                or cfg.additional_config.get("decode_backend") != "latency_specialized"
                or cfg.speculative_config.method != "dspark" or cfg.speculative_config.num_speculative_tokens != 5):
            raise RuntimeError("vLLM did not retain the required NPU TP8 DSpark configuration")
        engine.engine_core.ensure_alive()
        return VLLMAscendWorker(engine, options, profile, tokens_input, params)
    except BaseException:
        engine.engine_core.shutdown()
        raise
