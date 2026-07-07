"""Mock tools and services with controllable latency and failure.

Tool latency is drawn from a lognormal distribution per tool type so that
the workload includes a realistic long tail. A configurable failure rate
triggers retries, which is how agent traffic produces amplification.

These are deterministic given a seed so runs are reproducible.
"""
import random


# mean latency (seconds) and failure probability per tool
TOOL_PROFILES = {
    "web_search":  {"mean": 0.45, "sigma": 0.5, "fail": 0.06},
    "kb_retrieval":{"mean": 0.30, "sigma": 0.4, "fail": 0.04},
    "db_lookup":   {"mean": 0.12, "sigma": 0.3, "fail": 0.03},
    "api_call":    {"mean": 0.60, "sigma": 0.6, "fail": 0.10},
    "calculator":  {"mean": 0.02, "sigma": 0.2, "fail": 0.00},
}

# A human approval gate is NOT measured by running code. It is a modeled
# parameter representing typical human-in-the-loop latency. It is reported
# separately and labeled as an assumption, never as a measured value.
APPROVAL_PAUSE_SECONDS = 4.0


class ToolRegistry:
    def __init__(self, rng, max_retries=2):
        self.rng = rng
        self.max_retries = max_retries

    def call(self, tool_name):
        """Return (total_latency_seconds, attempts). Retries on failure."""
        profile = TOOL_PROFILES[tool_name]
        attempts = 0
        total = 0.0
        while True:
            attempts += 1
            lat = self.rng.lognormvariate(
                mu=_mu_from_mean(profile["mean"], profile["sigma"]),
                sigma=profile["sigma"],
            )
            total += lat
            failed = self.rng.random() < profile["fail"]
            if not failed or attempts > self.max_retries:
                return total, attempts


def _mu_from_mean(mean, sigma):
    # convert a desired arithmetic mean to lognormal mu
    import math
    return math.log(mean) - (sigma ** 2) / 2.0
