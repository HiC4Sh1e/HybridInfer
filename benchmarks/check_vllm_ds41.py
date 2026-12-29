"""Test real vLLM API types with an in-memory engine double in a device-free container."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hybridinfer import create


def check(model_dir):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.metrics.stats import RequestSpecDecodeMetrics

    engine = Mock(spec=LLMEngine)

    def build(args, *, enable_multiprocessing):
        assert enable_multiprocessing and args.tensor_parallel_size == 8 and args.max_num_seqs == 1
        assert args.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        assert args.compilation_config.decode_cudagraph_capture_request_sizes == [1]
        assert args.engram_config.cpu_offload is False
        engine.engine_core = Mock()
        engine.vllm_config = SimpleNamespace(
            device_config=SimpleNamespace(device_type="npu"),
            parallel_config=args, scheduler_config=args,
            engram_config=args.engram_config,
            compilation_config=args.compilation_config, additional_config=args.additional_config,
            speculative_config=SimpleNamespace(**args.speculative_config))
        return engine

    def reply(request_id, prompt, params):
        assert prompt["type"] == "token" and prompt["prompt_token_ids"] == [12, 24]
        assert params.output_kind == RequestOutputKind.DELTA and params.max_tokens == 5
        assert not params.detokenize and params.ignore_eos
        spec = RequestSpecDecodeMetrics.new(5)
        spec.observe(num_draft_tokens=5, num_accepted=3, num_verified_tokens=5)
        packets = []
        for final, ids in ((False, [11]), (True, [22, 33, 44, 55])):
            output = CompletionOutput(index=0, text="", token_ids=ids, cumulative_logprob=None,
                                      logprobs=None, finish_reason="length" if final else None,
                                      spec_decode_metrics=spec if final else None)
            row = RequestOutput(request_id=request_id, prompt=None, prompt_token_ids=[12, 24],
                                prompt_logprobs=None, outputs=[output], finished=final, num_cached_tokens=0)
            packets.append([row])
        engine.step.side_effect = packets

    engine.add_request.side_effect = reply
    engine.has_unfinished_requests.return_value = True
    with patch.object(LLMEngine, "from_engine_args", side_effect=build):
        worker = create(dict(model="ds41", backend="vllm-ascend", mode="engine", model_dir=model_dir))
        try:
            result = worker.infer(dict(token_ids=[12, 24], max_new_tokens=5, ignore_eos=True))
            assert result["token_ids"] == [11, 22, 33, 44, 55]
            assert result["stats"]["itl_samples"] == 4
            assert result["stats"]["speculative_decoding"]["draft_acceptance_rate"] == .6
            print(f"vLLM controller API check passed ({worker.profile}, simulated output, no NPU)")
        finally:
            worker.close()
    engine.engine_core.shutdown.assert_called_once()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    check(parser.parse_args().model_dir)
