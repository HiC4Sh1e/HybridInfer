"""Fixed-output prefix replay for comparison runs only. Intentionally ignore EOS."""
from time import perf_counter_ns as clock

import torch
import torch.distributed as dist

from hybridinfer.core.timing import delivery_stats, round_timing
from hybridinfer.models.ds41 import BASE, digest
from .ds41 import sync


def agree(ids):
    value = torch.tensor(list(bytes.fromhex(digest(ids))), device="npu", dtype=torch.int32)
    high = value.clone()
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    if not torch.equal(value, high):
        raise RuntimeError("rank outputs differ")


def packet_cursor(cursor, field, count, accepted, dual):
    # 241bc55 publishes the previous position, 66e099a publishes the next one.
    if field != (cursor if dual else cursor+count) or not 1 <= count <= 6 or accepted != count-1:
        raise ValueError(f"packet mismatch {cursor} {field} {count} {accepted}")
    return cursor+count


def request(e, cache, suffix, limit, profiler=None):
    """Use the stock prefill and graph replay order. Only fixed-size traces ignore EOS."""
    dual = hasattr(e, "npu_graphs")
    start = clock()
    for _, hits, anchor in cache.admit_chunks(suffix, suffix_only=True):
        pass
    cursor = BASE + hits + len(suffix)
    output = [int(anchor.item())]
    packets = [(clock(), 1)]
    if profiler:
        profiler.start()
        sync()
    e._seed_graph_state(cursor, anchor)
    torch.npu.synchronize()
    rounds = []

    def enqueue(index):
        slot = index & 1
        with torch.npu.stream(e.stream):
            if dual:
                e.npu_graphs[slot].replay()
                packet = e.g_out_pkt_ring[slot]
            else:
                e.npu_graph.replay()
                packet = e.g_pkt_ring[slot]
                packet.copy_(e.g_out_pkt)
            e.g_pkt_ready[slot].record(e.stream)
        with torch.npu.stream(e.d2h_stream):
            e.d2h_stream.wait_event(e.g_pkt_ready[slot])
            e.g_pkt_cpu[slot].copy_(packet, non_blocking=True)
            e.g_pkt_copied[slot].record(e.d2h_stream)

    enqueue(0)
    enqueue(1)
    issued = 2
    while len(output) < limit:
        slot = len(rounds) & 1
        e.g_pkt_copied[slot].synchronize()
        packet = e.g_pkt_cpu[slot]
        field, keep, accepted = packet[:2].view(torch.int32)[:3].tolist()
        end = packet_cursor(cursor, field, keep, accepted, dual)
        count = min(keep, limit-len(output))
        output.extend(packet[4:4+count].tolist())
        packets.append((clock(), count))
        rounds.append([cursor, accepted, count])
        cursor = end
        if len(output) + 6*(issued-len(rounds)) < limit:
            enqueue(issued)
            issued += 1
    e.stream.synchronize()
    e.d2h_stream.synchronize()
    end = clock()
    if profiler:
        profiler.stop()
    e.reducer.check()
    agree(output)
    if hits != len(cache.tokens) or issued != len(rounds):
        raise RuntimeError("prefix or lookahead accounting mismatch")
    stats = delivery_stats(packets, start, end, len(output))
    spec = dict(rounds=rounds, draft_tokens=5*len(rounds), accepted_tokens=sum(r[1] for r in rounds))
    spec["draft_acceptance_rate"] = spec["accepted_tokens"]/spec["draft_tokens"]
    stamps = [[(t-start)/1e6, n] for t, n in packets]
    stats.update(round_timing(stamps, spec))
    return output, dict(hits=hits, tokens=len(output), packets=stamps, speculative_decoding=spec,
                        output_digest=digest(output), eos_count=output.count(e.eos_id), **stats)
