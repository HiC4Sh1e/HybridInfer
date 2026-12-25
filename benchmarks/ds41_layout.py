"""Replay only physical block IDs from a B1 trace in an exclusive diagnostic KV pool.

No answers, tensor values, logits or token IDs are part of the placement file.
The scheduler still generates the entire request with the Direct model.
"""
from contextlib import contextmanager
import gzip
import json
from unittest.mock import patch

import torch


def extract(path, case="initial"):
    """Export only the cold request, last repeat and two probe schedules."""
    result = []
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if (row.get("event") != "sample" or row.get("case") != case
                    or row["index"] not in (0, 5, 6, 7)):
                continue
            if row["backend"] != "vllm" or row["index"] != (0, 5, 6, 7)[len(result)]:
                raise ValueError("expected stock traces in request order")
            trace = row["trace"]
            result.append([{k: x[k] for k in ("start", "count", "tables")}
                           for x in [*trace["prefill"], trace["decode"][0]]])
    if len(result) != 4:
        raise ValueError("need four recorded requests")
    return result


def validate(layout, blocks):
    """Check the logical ranges, unique live IDs, retention and SWA eviction."""
    cold = [(0, 2048), (2048, 2048), (4096, 2048), (6144, 1024)]
    shapes = [cold, [(7040, 128)], [(7040, 119)], [(7040, 93)]]
    if len(layout) != len(shapes):
        raise ValueError("incorrect number of requests")
    maximum = 0
    saved = {}
    for index, (calls, shape) in enumerate(zip(layout, shapes, strict=True)):
        end = sum(shape[-1])
        if [(x["start"], x["count"]) for x in calls] != shape + [(end, 6)]:
            raise ValueError("unexpected prefill or T6 shape")
        previous = dict(saved)
        for x in calls:
            if (set(x) != {"start", "count", "tables"} or len(x["tables"]) != 13
                    or type(x["start"]) is not int or type(x["count"]) is not int):
                raise ValueError("invalid metadata")
            start = x["start"]
            cols = (start+x["count"]+127)//128
            live = {}
            for g, row in enumerate(x["tables"]):
                first = max(0, (start-127)//128) if g >= 2 else 0
                if len(row) != (1 if g == 1 else cols):
                    raise ValueError("incorrect table width")
                for j, value in enumerate(row):
                    if type(value) is not int or not 0 <= value < blocks or (value == 0) != (j < first):
                        raise ValueError("invalid block or SWA hole")
                    if value:
                        live[g, j] = value
                        maximum = max(value, maximum)
            if len(live) != len(set(live.values())):
                raise ValueError("aliased live blocks")
            if any(k in previous and previous[k] != v for k, v in live.items()):
                raise ValueError("live pages moved without a copy")
            if any(v in saved.values() and saved.get(k) != v for k, v in live.items()):
                raise ValueError("overwriting a pinned page")
            if not index and start == 6144:
                saved = {(g, j): v for (g, j), v in live.items() if g != 1 and (j == 54 or g == 0 and j < 55)}
            previous = live
    if maximum+13 >= blocks:
        raise ValueError("need scratch blocks for the unobserved decode tail")
    return maximum


def reverse_one_pair(layout):
    """Swap two transient SWA pages. Both are already evicted before chunk two."""
    from copy import deepcopy
    changed = deepcopy(layout)
    row = changed[0][0]["tables"][2]
    if row[4] != row[3]+1 or any(changed[0][1]["tables"][2][3:5]):
        raise ValueError("need two consecutive, transient SWA pages")
    row[3], row[4] = row[4], row[3]
    return changed


@contextmanager
def replay(target, layout, *, offset=0):
    """Use only on one idle private pool. Never expose this as a serving allocator."""
    pages = target.pages
    if (pages.end or pages.pinned or type(offset) is not int or offset < 0
            or [(g.block_size, g.ring, g.reach) for g in pages.groups] !=
            [(128, False, 0), (32, True, 0)]+[(128, False, 127)]*11):
        raise ValueError("requires an unused DS41 13-group pool")
    maximum = validate(layout, pages.blocks-offset)
    # The trace only records the last identical hot repeat. Its private
    # suffix placement is reused for each of the five identical requests.
    schedule = iter([layout[0]] + [layout[1]]*5 + layout[2:])
    slots, step = pages.slots, target.round_forward
    pending = []
    limit = 0

    def write(start, count):
        item = pending.pop(0)
        if (item["start"], item["count"]) != (start, count):
            raise ValueError("unrecorded forward")
        pages._table.zero_()
        for g, (table, row) in enumerate(zip(pages.tables, item["tables"], strict=True)):
            ids = [v+offset if v else 0 for v in row]
            if count == 6 and g != 1 and len(ids) < (limit+127)//128:
                # Later T6 steps may cross one more boundary; never infer a
                # stock ID from the answer or recycle a previously used page.
                ids.append(maximum+offset+g+1)
            table[0, :len(ids)] = torch.tensor(ids, dtype=torch.int32, device=pages.device)

    def plan(end, reuse):
        nonlocal pending, limit
        if pending:
            raise ValueError("incomplete replay")
        pending = list(next(schedule))
        limit = end
        if reuse != bool(pending[0]["start"]) or end != pending[-1]["start"]+(68 if pending[-1]["start"] == 7168 else 36):
            raise ValueError("wrong request order or generation bound")
        ring = pending[0]["tables"][1][0]+offset
        # All addresses are owned exclusively for this diagnostic. reserve()
        # initializes the tables; slots() installs the live view for each call.
        tables = tuple(tuple(i+offset if i else 0 for i in r) for r in pending[-2]["tables"])
        return (0 if reuse else maximum+offset+13), tables, [], [0, ring], False

    def prefill(positions, start, count):
        write(start, count)
        return slots(positions, start, count)

    def decode(anchor, start, history, **kw):
        if pending:
            write(start, 6)
        return step(anchor, start, history, **kw)

    with patch.object(pages, "_plan", plan), patch.object(pages, "slots", prefill), \
            patch.object(target, "round_forward", decode):
        yield
        if pending or next(schedule, None) is not None:
            raise ValueError("incomplete replay schedule")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", default="initial")
    args = p.parse_args()
    result = extract(args.trace, args.case)
    validate(result, 2**31)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, separators=(",", ":"))
        out.write("\n")
