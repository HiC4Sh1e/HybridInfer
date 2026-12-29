"""Run after installing HybridInfer. This checks scheduling, not model quality."""
import torch

from hybridinfer import ContinuousBatcher, Engine, EngineConfig, create
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT, output_length


def check(engine, reference, length, suffix=257, steps=MIN_OUTPUT):
    steps = output_length(steps)
    hit = length - suffix
    prefix = [1, 2, 3, 4] * (hit // 4) + [1, 2, 3, 4][:hit % 4]
    engine.prime(prefix)
    reference.prime(prefix)
    prompts = [prefix + [10 + j] * suffix for j in range(8)]
    expected = []
    for ids in prompts:
        if reference.prefill([ids]) != [hit]:
            raise AssertionError("missing reference prefix")
        expected.append(reference.decode(steps)[0])
        reference.reset()
    rows = []
    for batch in (1, 2, 4, 8):
        queue = ContinuousBatcher(engine, chunked_prefill=True)
        outputs = [[] for _ in range(batch)]
        for j in range(batch):
            queue.submit(j, prompts[j], steps)
        start = last = engine.stats()["prefill_tokens"]
        peak = ticks = 0
        while queue.busy:
            events = queue.tick()
            ticks += 1
            peak = max(peak, len(events))
            current = engine.stats()["prefill_tokens"]
            if current - last > engine.config.prefill_chunk or ticks > batch * (steps + suffix):
                raise AssertionError("prefill budget or progress failure")
            last = current
            for event in events:
                row = outputs[event.request_id]
                if event.prefix_hits != (None if row else hit):
                    raise AssertionError("incorrect hit count")
                row.append(event.token_id)
        if last - start != suffix * batch or peak != batch or outputs != expected[:batch]:
            raise AssertionError(f"incorrect results for {length=} {batch=}")
        rows.append(dict(length=length, hits=hit, batch=batch, ticks=ticks,
                         peak_rows=peak, checked_tokens=steps * batch))
    return rows


def matrix():
    engine = create(dict(model="local", backend="cpu", prefill_chunk=128, packed_decode=True))
    # The independent blocking reference fits all 257 uncached tokens in one call.
    reference = Engine(EngineConfig(prefill_chunk=1024, max_batch_size=1))
    try:
        for k in (6, 16, 64, 128, 256, 512):
            yield from check(engine, reference, k * 1024)
    finally:
        engine.close()
        reference.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("length,hits,batch,ticks,peak_rows,checked_tokens")
    for row in matrix():
        print(*row.values(), sep=",")
