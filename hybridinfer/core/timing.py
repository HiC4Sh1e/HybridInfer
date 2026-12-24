"""Host-side token delivery metrics."""
from math import ceil


def delivery_stats(deliveries, start, end, tokens):
    """Tokens in the same delivery share a timestamp per engine step, including the first one."""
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
