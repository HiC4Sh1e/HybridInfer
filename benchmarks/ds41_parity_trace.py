"""Opt-in, untimed DS41 prefill and proposal fingerprints. Never log input or output IDs."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
from contextlib import ExitStack
from hashlib import sha256
import json
from unittest.mock import patch

import torch

from hybridinfer.models.ds41 import digest


def _edges(x):
    # Two rows per chunk. Keep the bit patterns, including BF16 rounding.
    def one(t):
        return sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    return [one(x[:1]), one(x[-1:])]


class Trace:
    def __init__(self, network):
        self.stack = ExitStack()
        self.prefill = []
        self.verify = []
        self.samples = []
        owner = getattr(network, "language_model", network).model
        try:
            for index, layer in enumerate(owner.layers):
                def observe(module, args, result, layer=index):
                    if torch.npu.is_current_stream_capturing() or len(args) < 2:
                        return
                    positions, hidden = args[:2]
                    if positions.numel() <= 6:
                        return
                    if layer == 0:
                        self.prefill.append(dict(start=int(positions[0]), count=positions.numel(),
                                                 initial=_edges(hidden), layers={}))
                    self.prefill[-1]["layers"][str(layer)] = _edges(result[0])
                handle = layer.register_forward_hook(observe)
                self.stack.callback(handle.remove)
        except BaseException:
            self.stack.close()
            raise

    def collect(self):
        self.stack.close()
        return dict(prefill=self.prefill, verify=self.verify, samples=self.samples)

    def stock(self, runner):
        sample = runner.sample

        def observer(hidden_states, input_batch, grammar_output):
            n = input_batch.num_tokens
            if n > 6:
                self.samples.append(dict(count=n, padded=input_batch.num_tokens_after_padding,
                                         start=int(input_batch.positions[0]),
                                         tokens=digest(input_batch.input_ids[:n].tolist()),
                                         hidden=_edges(hidden_states[:n])))
            if n == 6:
                self.verify.append(digest(input_batch.input_ids[:n].tolist()))
            return sample(hidden_states, input_batch, grammar_output)
        self.stack.enter_context(patch.object(runner, "sample", observer))

    def direct(self, target):
        step = target.round_forward

        def observer(anchor, *args, **kwargs):
            drafted, predicted = step(anchor, *args, **kwargs)
            self.verify.append(digest([anchor, *drafted]))
            return drafted, predicted
        self.stack.enter_context(patch.object(target, "round_forward", observer))


class StockTrace:
    """Optional worker extension. These two RPCs run only after benchmarking."""
    def ds41_trace_begin(self):
        if torch.distributed.get_rank() == 0:
            self._ds41_trace = Trace(self.get_model())
            self._ds41_trace.stock(self.model_runner)
        return True

    def ds41_trace_end(self):
        if torch.distributed.get_rank() == 0:
            trace, self._ds41_trace = self._ds41_trace, None
            return trace.collect()
        return None


def stock_worker(config):
    # Supply the extension via vLLM's worker extension API for this run only.
    from hybridinfer.backends.vllm_ascend.ascend950 import engine
    from hybridinfer import create
    options = engine.engine_options

    def traced(settings):
        return dict(options(settings), worker_extension_cls=StockTrace.__module__ + ".StockTrace")
    with patch.object(engine, "engine_options", traced):
        return create(config)


def trace_probes(worker, ids, model_dir, output, *, direct, writer=True, complete_pages=False):
    if __package__:
        from .vllm_ds41 import alternate_suffixes
    else:
        from vllm_ds41 import alternate_suffixes

    path = output.with_suffix(".trace.jsonl")
    if writer and path.exists():
        raise ValueError("use a new trace file")
    for cut in (7040, 0):
        for suffix in alternate_suffixes(model_dir, ids[-128:]):
            prompt = ids[:-128] + suffix
            if direct:
                worker.unpin()
                key = (worker.pin_pages(ids[:cut], cut) if complete_pages else worker.pin(ids[:cut])) if cut else None
                request = (dict(prefix_ids=[key], suffix_ids=prompt[cut:]) if cut else dict(token_ids=prompt))
                request["dspark"] = True
                if writer:
                    trace = Trace(worker.target.model)
                    trace.direct(worker.target)
            else:
                if worker.reset_prefix_cache() is False:
                    raise RuntimeError("could not clear the stock prefix cache")
                if cut:
                    # Cache construction only. Decoding here could add a complete page beyond cut.
                    worker.infer(dict(token_ids=ids[:cut], max_new_tokens=1, ignore_eos=True))
                request = dict(token_ids=prompt)
                worker.engine.collective_rpc("ds41_trace_begin")
            try:
                result = worker.infer(dict(request, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
            finally:
                if not direct:
                    (sample,) = [s for s in worker.engine.collective_rpc("ds41_trace_end") if s is not None]
                elif writer:
                    sample = trace.collect()
            if writer:
                row = dict(requested_prefix=cut, cached_tokens=result["cache_hits"][0], suffix=len(suffix),
                           input_digest=digest(prompt), output_digest=digest(result["token_ids"]), **sample)
                with path.open("a", encoding="utf8") as f:
                    f.write(json.dumps(row)+"\n")
