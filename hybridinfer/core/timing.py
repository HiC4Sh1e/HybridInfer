"""Host-side token delivery metrics."""
from math import ceil, isfinite


def round_timing(packets, speculative=None, *, engine=False):
    """Mean first-to-last delivery time per decode round, excluding prefill.

    Model loop packets map to one decode each. A multiprocess engine can
    combine deliveries, so prefer its verification histogram to packet count.
    """
    if (any(type(k) is not int or k < 1 or not isfinite(t) for t, k in packets)
            or any(b[0] < a[0] for a, b in zip(packets, packets[1:]))):
        raise ValueError("invalid delivery timeline")
    count = sum(k for _, k in packets)
    if count <= 1:
        return dict(itl_ms=None, decode_rounds=0, tokens_per_round=None,
                    itl_source="no_decode", itl_estimated=False)
    speculative = speculative or {}
    estimated = False
    if "rounds" in speculative:
        rounds, source = len(speculative["rounds"]), "model_rounds"
    elif speculative.get("acceptance_histogram"):
        histogram = speculative["acceptance_histogram"]
        if any(type(x) is not int or x < 0 for x in histogram):
            raise ValueError("invalid verification histogram")
        rounds, source = sum(histogram), "verification_histogram"
        if speculative.get("num_spec_steps", rounds) != rounds:
            raise ValueError("inconsistent verification count")
    elif speculative.get("num_spec_steps"):
        rounds, source = speculative["num_spec_steps"], "verification_steps"
    elif engine:
        rounds, source, estimated = len(packets)-1, "packet_estimate", True
    else:
        rounds, source = len(packets)-1, "one_step_per_delivery"
    span = packets[-1][0] - packets[0][0]
    if type(rounds) is not int or rounds < 0 or span < 0:
        raise ValueError("invalid round count or delivery span")
    return dict(itl_ms=span/rounds if rounds and len(packets) > 1 else None,
                tokens_per_round=(count-1)/rounds if rounds else None,
                decode_rounds=rounds if rounds or not estimated else None,
                itl_source=source, itl_estimated=estimated)


def delivery_stats(deliveries, start, end, tokens):
    """Tokens in the same delivery share a timestamp per engine step, including the first one."""
    first, last = deliveries[0][0], deliveries[-1][0]
    gaps = [0.] * (deliveries[0][1] - 1)
    for (before, _), (after, n) in zip(deliveries, deliveries[1:]):
        gaps.append((after - before) / 1e6)
        gaps.extend([0.] * (n - 1))
    gaps.sort()
    percentiles = {q: gaps[ceil(q*len(gaps)/100)-1] if gaps else None for q in (50, 95, 99)}
    return dict(ttft_ms=(first-start)/1e6, elapsed_ms=(end-start)/1e6,
                tpot_ms=(last-first)/1e6/(tokens-1) if tokens > 1 else None,
                delivery_count=len(deliveries), itl_samples=len(gaps),
                # Keep the old token-gap keys for readers of archived results.
                **{f"{name}_p{q}_ms": value for name in ("token_gap", "itl")
                   for q, value in percentiles.items()})
