"""Shared helpers: token estimation and simple timing."""
import math
import time


def approx_tokens(text):
    """Rough token estimate when no real tokenizer is available.

    Real backends (mlx, vllm) report exact token counts from the model's
    own tokenizer; this estimate is used only by the mock backend.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


class Stopwatch:
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
