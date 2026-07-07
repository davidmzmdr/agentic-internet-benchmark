"""Swappable model backends.

Backend.generate(prompt_text, gen_words_hint) returns a dict with:
  prompt_tokens, gen_tokens, model_latency_s, peak_mem_mb

- MockBackend  : simulates prefill + decode latency and KV-cache memory
                 growth from cumulative context. Runs anywhere.
- MLXBackend   : real Apple Silicon inference via mlx_lm; peak memory from
                 mx.metal.get_peak_memory(). Use on your Mac.
- VLLMBackend  : real NVIDIA inference via vLLM; KV-cache usage from the
                 engine metrics. Use on a cloud GPU for the datacenter slice.

The mlx and vllm imports are deferred so the mock path runs with no extra
dependencies installed.
"""
import random
from .util import approx_tokens


class MockBackend:
    """Deterministic simulator. Latency and memory follow simple, stated models."""
    name = "mock"

    def __init__(self, rng, model="mock-8b",
                 prefill_s_per_ktok=0.020, decode_s_per_tok=0.012,
                 base_mem_mb=16000.0, kv_mb_per_ktok=22.0):
        self.rng = rng
        self.model = model
        self.prefill = prefill_s_per_ktok
        self.decode = decode_s_per_tok
        self.base_mem = base_mem_mb
        self.kv_per_ktok = kv_mb_per_ktok
        self._cumulative_tokens = 0

    def reset(self):
        self._cumulative_tokens = 0

    def generate(self, prompt_text, gen_words_hint):
        ptok = approx_tokens(prompt_text)
        gtok = max(1, int(gen_words_hint * 1.3))
        # prefill scales with prompt tokens; decode scales with generated tokens
        noise = self.rng.uniform(0.9, 1.1)
        model_latency = (ptok / 1000.0 * self.prefill +
                         gtok * self.decode) * noise
        # cumulative context drives KV-cache footprint across turns
        self._cumulative_tokens += ptok + gtok
        peak_mem = self.base_mem + (self._cumulative_tokens / 1000.0) * self.kv_per_ktok
        return {
            "prompt_tokens": ptok,
            "gen_tokens": gtok,
            "model_latency_s": model_latency,
            "peak_mem_mb": peak_mem,
            "cumulative_tokens": self._cumulative_tokens,
        }


class MLXBackend:
    """Real Apple Silicon backend. Requires: pip install mlx-lm."""
    name = "mlx"

    def __init__(self, rng, model="mlx-community/Qwen2.5-7B-Instruct-4bit"):
        import mlx.core as mx          # deferred import
        from mlx_lm import load, generate
        self.mx = mx
        self._generate = generate
        self.model_obj, self.tokenizer = load(model)
        self.model = model

    def reset(self):
        self.mx.metal.reset_peak_memory()

    def generate(self, prompt_text, gen_words_hint):
        max_tokens = max(16, int(gen_words_hint * 1.3))
        prompt_tokens = len(self.tokenizer.encode(prompt_text))
        import time
        t0 = time.perf_counter()
        out = self._generate(
            self.model_obj, self.tokenizer,
            prompt=prompt_text, max_tokens=max_tokens, verbose=False,
        )
        model_latency = time.perf_counter() - t0
        gen_tokens = len(self.tokenizer.encode(out))
        peak_mem = self.mx.metal.get_peak_memory() / (1024.0 * 1024.0)
        return {
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
            "model_latency_s": model_latency,
            "peak_mem_mb": peak_mem,
            "cumulative_tokens": None,
        }


class VLLMBackend:
    """Real NVIDIA backend via an OpenAI-compatible vLLM server.

    Start the server first (see the guide), then point this at it. KV-cache
    utilization is scraped from the server /metrics endpoint.
    """
    name = "vllm"

    def __init__(self, rng, model="Qwen/Qwen2.5-7B-Instruct",
                 base_url="http://localhost:8000", api_key=None):
        import os
        import requests  # deferred
        self._requests = requests
        self.base_url = base_url.rstrip("/")
        self.model = model
        # optional bearer token: some served endpoints require auth.
        # falls back to the VLLM_API_KEY environment variable.
        self.api_key = api_key or os.environ.get("VLLM_API_KEY")

    def reset(self):
        pass

    def _headers(self):
        return {"Authorization": "Bearer " + self.api_key} if self.api_key else {}

    def _kv_cache_pct(self):
        # vLLM has used two names for this gauge across versions;
        # accept either so the harness works on old and new servers.
        names = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
        try:
            r = self._requests.get(self.base_url + "/metrics",
                                   headers=self._headers(), timeout=5)
            for line in r.text.splitlines():
                if line.startswith(names):
                    return float(line.split()[-1]) * 100.0
        except Exception:
            return None
        return None

    def generate(self, prompt_text, gen_words_hint):
        import time
        max_tokens = max(16, int(gen_words_hint * 1.3))
        payload = {
            "model": self.model,
            "prompt": prompt_text,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        t0 = time.perf_counter()
        r = self._requests.post(self.base_url + "/v1/completions",
                                json=payload, headers=self._headers(), timeout=120)
        model_latency = time.perf_counter() - t0
        data = r.json()
        usage = data.get("usage", {})
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "gen_tokens": usage.get("completion_tokens"),
            "model_latency_s": model_latency,
            "peak_mem_mb": None,
            "kv_cache_pct": self._kv_cache_pct(),
            "cumulative_tokens": None,
        }


def make_backend(name, rng, model=None, **kw):
    if name == "mock":
        return MockBackend(rng, model=model or "mock-8b")
    if name == "mlx":
        return MLXBackend(rng, model=model or "mlx-community/Qwen2.5-7B-Instruct-4bit")
    if name == "vllm":
        return VLLMBackend(rng, model=model or "Qwen/Qwen2.5-7B-Instruct", **kw)
    raise ValueError("unknown backend: " + name)
