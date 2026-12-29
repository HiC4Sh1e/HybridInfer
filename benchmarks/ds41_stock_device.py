"""Capture an independent high-hit repeat on every vLLM worker after prefill."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from pathlib import Path
from unittest.mock import patch

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950 import engine
from hybridinfer.models.ds41 import digest

if __package__:
    from .ds41_cache_trace import CacheStudyWorker
else:
    from ds41_cache_trace import CacheStudyWorker


class Window:
    """Count worker sampling calls, excluding prefill from the recording."""

    def __init__(self, runner, capture, sync):
        self.capture, self.sync = capture, sync
        self.runner = runner
        self.sizes = []
        self.started = False
        self.sample = runner.sample
        self.scope = patch.object(runner, "sample", self.observe)
        self.scope.start()

    def observe(self, hidden_states, input_batch, grammar_output):
        n = input_batch.num_tokens
        output = self.sample(hidden_states, input_batch, grammar_output)
        self.sizes.append(n)
        if len(self.sizes) == 1:
            # This benchmark requires a single 128-token residual prefill.
            # Start after selecting the first token, before producing its drafts.
            if n != 128:
                raise RuntimeError(f"unexpected prefill size {n}")
            self.capture.start()
            self.started = True
            self.sync()
        elif n != 6:
            raise RuntimeError(f"unexpected verification size {n}")
        elif len(self.sizes) == 1 + (MIN_OUTPUT+4)//6:
            self.stop()
        return output

    def stop(self):
        if self.started:
            self.started = False
            self.capture.stop()

    def finish(self):
        try:
            self.stop()
            return self.sizes
        finally:
            self.scope.stop()


class ProfileWorker(CacheStudyWorker):
    def ds41_profile_arm(self, root):
        import torch.distributed as dist
        import torch_npu.profiler as prof
        if __package__:
            from .ds41_compare import barrier
        else:
            from ds41_compare import barrier

        rank = dist.get_rank()
        output = Path(root)/f"rank-{rank}"
        output.mkdir(parents=True, exist_ok=False)
        capture = prof.profile(activities=[prof.ProfilerActivity.NPU],
                               on_trace_ready=prof.tensorboard_trace_handler(str(output), analyse_flag=False),
                               experimental_config=prof._ExperimentalConfig(
                                   profiler_level=prof.ProfilerLevel.Level1,
                                   aic_metrics=prof.AiCMetrics.PipeUtilization, data_simplification=False))
        self._ds41_window = Window(self.model_runner, capture, barrier)
        return rank

    def ds41_profile_close(self):
        session, self._ds41_window = self._ds41_window, None
        return session.finish()


def capture_prefill(worker, request):
    """Collect only the cold control or a probe, never a timed repeat."""
    rpc = worker.engine.collective_rpc
    rpc("ds41_cache_begin", args=(True, True))
    try:
        result = worker.infer(request)
    finally:
        (trace,) = [t for t in rpc("ds41_cache_end") if t is not None]
    return result, {"trace": trace}


def profile_worker(config):
    options = engine.engine_options

    def profiled(settings):
        return dict(options(settings), worker_extension_cls=ProfileWorker.__module__+".ProfileWorker")

    with patch.object(engine, "engine_options", profiled):
        return create(config)


def device_trace(worker, ids, gold, folder):
    rpc = worker.engine.collective_rpc
    ranks = rpc("ds41_profile_arm", args=(str(folder.resolve()),))
    try:
        if sorted(ranks) != list(range(8)):
            raise RuntimeError("expected eight independent workers")
        result = worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
    finally:
        sizes = rpc("ds41_profile_close")
    spec = result["stats"]["speculative_decoding"]
    # V1 async scheduling may submit one extra T6 after the last useful
    # response. It is outside the capture and must not enter the ITL divisor.
    steps = (MIN_OUTPUT+4)//6
    if (len(sizes) != 8 or any(s not in ([128]+[6]*steps, [128]+[6]*(steps+1)) for s in sizes)
            or spec["acceptance_histogram"] != [0]*5+[steps]
            or result["cache_hits"] != [len(ids)-128] or len(result["token_ids"]) != MIN_OUTPUT
            or digest(result["token_ids"]) != gold):
        raise RuntimeError("stock capture differs from the healthy repeat")
    return dict(mode="vllm", ranks=8, sampling_sizes=[s[:steps+1] for s in sizes],
                extra_worker_steps=[len(s)-steps-1 for s in sizes], cached_tokens=len(ids)-128,
                output_digest=gold, speculative_decoding=spec)
