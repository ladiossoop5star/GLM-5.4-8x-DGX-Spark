"""CPU-only prefill budget controller; no torch/vLLM dependencies."""
from collections import deque
import math


def validate_policy(value):
    required = {"revision", "mode", "fixed_budget", "target_gap_s", "hold_s"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("policy fields must be exactly " + str(sorted(required)))
    if not isinstance(value["revision"], str) or not value["revision"] or len(value["revision"]) > 100:
        raise ValueError("invalid revision")
    if value["mode"] not in ("fixed", "adaptive"):
        raise ValueError("invalid mode")
    if type(value["fixed_budget"]) is not int or value["fixed_budget"] not in (512, 768, 1024):
        raise ValueError("invalid budget")
    for key, low, high in (("target_gap_s", .5, 5.), ("hold_s", 3., 30.)):
        n = value[key]
        if type(n) not in (float, int) or not math.isfinite(n) or not low <= n <= high:
            raise ValueError("invalid " + key)
    return dict(value)


class Controller:
    LEVELS = (512, 768, 1024)

    def __init__(self, policy):
        self.policy = validate_policy(policy)
        self.budget = self.policy["fixed_budget"]
        self.samples = deque(maxlen=128)
        self.last_change = float("-inf")
        self.mixed = False
        self.last_gap = None

    def observe(self, now, gap):
        if self.mixed and math.isfinite(gap) and 0.45 < gap <= 120:
            self.samples.append((now, gap))

    def select(self, now, mixed):
        if not mixed:
            self.mixed = False
            self.samples.clear()
            self.budget = self.policy["fixed_budget"]
            self.last_gap = None
            return self.budget
        if not self.mixed:
            self.samples.clear()
            self.last_change = now
        self.mixed = True
        if self.policy["mode"] == "fixed":
            self.budget = self.policy["fixed_budget"]
            return self.budget
        while self.samples and now - self.samples[0][0] > 20:
            self.samples.popleft()
        if len(self.samples) < 4 or now - self.last_change < self.policy["hold_s"]:
            return self.budget
        ordered = sorted(v for _, v in self.samples)
        self.last_gap = ordered[math.ceil(.9 * len(ordered)) - 1]
        index = self.LEVELS.index(self.budget)
        if self.last_gap > self.policy["target_gap_s"]:
            index = max(0, index - 1)
        elif self.last_gap < self.policy["target_gap_s"] * .72:
            index = min(len(self.LEVELS) - 1, index + 1)
        selected = self.LEVELS[index]
        if selected != self.budget:
            self.last_change = now
            self.samples.clear()
            self.budget = selected
        return selected
