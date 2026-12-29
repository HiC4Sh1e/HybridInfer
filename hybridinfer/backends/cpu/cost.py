"""TP8 calibration domains. Times are exposed microseconds per verification round."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from importlib.resources import files
import json
from math import isfinite
from statistics import mean


@lru_cache(maxsize=1)
def calibration():
    data = json.loads(files(__package__).joinpath("calibration.json").read_text(encoding="utf8"))
    if data["schema"] != 1 or data["unit"] != "us" or data["suffix"] != 128:
        raise ValueError("unexpected TP8 calibration")
    return data


def nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _interpolate(points, n, value):
    knots = sorted(map(int, points))
    if not knots[0] <= n <= knots[-1]:
        raise ValueError("context outside calibration")
    i = bisect_left(knots, n)
    hi = knots[i]
    y = value(points[str(hi)])
    if hi == n:
        return y
    lo = knots[i - 1]
    x = value(points[str(lo)])
    return x + (y - x) * ((n - lo) / (hi - lo))


def _apply(ops, factors):
    # A factor can address a family, a layer, or an exposed subset. Never
    # discount both a parent and a child without an explicit new measurement.
    changed = set()
    for selector, factor in factors.items():
        keys = set()
        for key in ops:
            names = {key}
            if key.startswith("L"):
                layer, family, part = key.split(".")
                names |= {family, layer + "." + family, family + "." + part}
            if selector in names:
                keys.add(key)
        if not keys or keys & changed or not nonnegative(factor):
            raise ValueError(f"unknown, overlapping or invalid cost factor: {selector}")
        changed.update(keys)
        for key in keys:
            ops[key] *= factor
    if not 0 < sum(ops.values()) < float("inf"):
        raise ValueError("need a positive, finite model cost")
    return ops


class Costs:
    """Keep each hardware revision and measurement boundary separate."""

    def __init__(self, profile, lengths, limit, plan, factors):
        if profile not in ("single", "four", "five", "batch"):
            raise ValueError("expected single, four, five or batch profile")
        if not isinstance(factors, dict) or not all(isinstance(k, str) for k in factors):
            raise ValueError("expected a mapping of operator to cost multiplier")
        if plan != "default" and not (
            (profile == "single" and plan in ("local", "shared", "group"))
            or (profile == "batch" and plan in ("stock", "tuned"))
        ):
            raise ValueError("use single with local/shared/group or batch with stock/tuned")
        if plan == "tuned" and factors:
            raise ValueError("tuned has whole-round ratios only; use stock for layer experiments")
        self.profile, self.plan = profile, plan
        self.data = calibration()[profile]
        self.source = self.data["source"]
        self.start = lengths[0]
        self.shape = "uniform"
        self.notes = []
        self.layers, self.subsets = [], defaultdict(float)
        self.fixed = None
        self.setup = 0.0
        batch = profile == "batch"
        if len(lengths) not in ((2, 4, 8) if batch else (1,)):
            raise ValueError("batch requires B2/B4/B8; single/four/five require B1")
        hi = 262144 if profile in ("four", "five") else 524288
        if not all(6144 <= n <= hi for n in lengths):
            raise ValueError("input outside the profile's calibrated domain")
        reserve = 6 * (limit - 1) if batch else limit + 16
        if 1024 + max(lengths) + reserve + 8 > self.data["capacity"]:
            raise ValueError("system, prompt, generation and lookahead exceed KV capacity")
        if not batch and self.start + limit > hi + 1024:
            raise ValueError("decode extends beyond calibrated contexts")
        if limit != 1024:
            self.notes.append("long_output_projection")
        if factors:
            self.notes.append("hypothetical_costs")
        if batch:
            self._batch(lengths, factors)
        elif profile == "single":
            if factors:
                raise ValueError("single has whole-round measurements only; use plan or a kernel profile")
            # Prefill was not optimized in this experiment. Use one common control.
            self.prefill = [_interpolate(self.data["plans"]["local"], self.start, lambda p: p["prefill"])]
            self.notes.append("whole_round_only")
            if str(self.start) not in self.data["plans"]["local"]:
                self.notes.append("interpolated_context")
        else:
            self._stock(factors)

    def _stock(self, factors):
        points = self.data["points"]
        n = self.start
        self.prefill = [_interpolate(points, n, lambda p: p["prefill"])]
        self.setup = _interpolate(points, n, lambda p: p["setup"])
        names = next(iter(points.values()))["ops"]
        self.fixed = _apply({key: _interpolate(points, n, lambda p: p["ops"][key]) for key in names}, factors)
        self.notes.extend(("historical_stock_device_span", "fixed_cost_at_prompt_length"))
        if str(n) not in points:
            self.notes.append("interpolated_context")

    def _batch(self, lengths, factors):
        size = len(lengths)
        points = self.data["points"][str(size)]
        ratios = self.data["tuned_ratios"][str(size)]
        self.prefill = [_interpolate(self.data["prefill"], n, float) for n in lengths]
        if list(lengths) == self.data["mixed"][:size]:
            self.shape, vector = "mixed", points["mixed"]
            tuned_ratio = ratios["mixed"]
        else:
            # Homogeneous endpoints identify a slope, not the cost of a skewed
            # batch. Mark any other composition explicitly as an approximation.
            if len(set(lengths)) > 1:
                self.shape = "unseen_mixed"
                self.notes.append("unvalidated_mix_mean_length")
            ratio = (mean(lengths) - 6144) / (524288 - 6144)
            if 0 < ratio < 1:
                self.notes.append("interpolated_context")
            vector = [a + (b - a) * ratio for a, b in zip(points["6144"], points["524288"], strict=True)]
            tuned_ratio = ratios["6144"] + (ratios["524288"] - ratios["6144"]) * ratio
        self.notes.extend(
            (
                "fixed_shape_until_last_slot",
                "fixed_cost_at_prompt_length",
                "prefill_fitted_from_128_token_suffixes",
            )
        )
        if self.plan == "tuned":
            self.source = "scale/tuned"
            self.notes.extend(("historical_batch_tuned", "whole_round_ratio_only"))
            self.fixed = {"round": sum(vector) * tuned_ratio}
            return
        values = _apply(dict(zip(self.data["keys"], vector, strict=True)), factors)
        stages = defaultdict(float)
        self.layers = [defaultdict(float) for _ in range(40)]
        for key, cost in values.items():
            if key.startswith("L"):
                layer, family, part = key.split(".")
                self.layers[int(layer[1:])][family] += cost
                if part != "body":
                    self.subsets[family + "." + part] += cost
                stages[family] += cost
            else:
                stages[key] += cost
        self.fixed = dict(stages)
        self.notes.append("historical_batch_stock")

    def step(self, position, index):
        if self.fixed is not None:
            if not index and self.setup:
                return self.profile, dict(self.fixed, seed=self.setup)
            return self.profile, self.fixed
        # Screen shared keys at physical position 65536. The shipped control
        # gates them later. Group history is a separate, optional experiment.
        name = "local"
        if self.plan == "default":
            if position >= 132096:
                name = "shared"
        elif self.plan != "local" and position >= 65536:
            name = "group" if self.plan == "group" and position >= 132096 else "shared"
        field = "first" if index == 0 else "later"
        # One fitted point covers the whole 1024-token window. Threshold
        # selection above still uses the actual cursor on every invocation.
        n = self.start + ((position - 1024 - self.start) // 1024) * 1024
        cost = _interpolate(self.data["plans"][name], n, lambda point: point[field])
        return name, {"round": cost}
