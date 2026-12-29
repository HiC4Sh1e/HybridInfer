"""A single HybridInfer controller owns a vLLM V1 engine and its eight NPU workers."""
import os
import time
from itertools import count
from threading import Lock

from .compat import installed
from .options import engine_options
from hybridinfer.core.timing import delivery_stats, round_timing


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
            if set(request) - {"token_ids", "max_new_tokens", "ignore_eos", "cache_salt"}:
                raise ValueError("expected token_ids, max_new_tokens and optional ignore_eos/cache_salt")
            salt = request.get("cache_salt")
            if salt is not None and (type(salt) is not str or not salt or not self.options.get("enable_prefix_caching")):
                raise ValueError("cache_salt requires a nonempty string and prefix caching")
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
            return self._run(list(ids), limit, ignore, nested, salt)
        finally:
            self._lock.release()

    def _run(self, ids, limit, ignore, nested, salt=None):
        engine = self.engine
        prompt = self._tokens_input(ids) if salt is None else self._tokens_input(ids, cache_salt=salt)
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
                    stats = delivery_stats(deliveries, start, stamp, len(output))
                    stats["packets"] = [[(when-start)/1e6, n] for when, n in deliveries]
                    stats["speculative_decoding"] = spec.to_dict() if spec is not None else None
                    stats.update(round_timing(stats["packets"], stats["speculative_decoding"], engine=True))
                    return dict(backend="vllm-ascend", mode="engine", profile=self.profile,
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
