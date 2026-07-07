"""Run the benchmark and write per-turn records to a CSV.

Usage:
  python -m bench.runner --backend mock --repeats 8 --out results/mock.csv
  python -m bench.runner --backend mlx  --repeats 8 --out results/mlx.csv
  python -m bench.runner --backend vllm --repeats 8 --out results/vllm.csv \
        --base-url http://localhost:8000
"""
import argparse
import csv
import os
import random

from .tasks import build_suite
from .mock_tools import ToolRegistry, APPROVAL_PAUSE_SECONDS
from .backends import make_backend

FIELDS = [
    "run_id", "task_type", "turn_idx", "prompt_tokens", "gen_tokens",
    "cumulative_tokens", "model_latency_s", "tool", "tool_latency_s",
    "tool_attempts", "approval_pause_s", "peak_mem_mb", "kv_cache_pct",
]


def synth_prompt(prompt_words):
    # a deterministic filler prompt of about prompt_words words
    return ("context " * prompt_words).strip()


def run(backend_name, repeats, out_path, model=None, seed=7, base_url=None):
    rng = random.Random(seed)
    kw = {}
    if base_url:
        kw["base_url"] = base_url
    backend = make_backend(backend_name, rng, model=model, **kw)
    tools = ToolRegistry(rng)
    suite = build_suite(repeats=repeats)

    rows = []
    for run_id, task in enumerate(suite):
        if hasattr(backend, "reset"):
            backend.reset()
        for turn_idx, turn in enumerate(task.turns):
            prompt_text = synth_prompt(turn.prompt_words)
            gen = backend.generate(prompt_text, turn.gen_words)

            tool_latency, attempts = (0.0, 0)
            if turn.tool:
                tool_latency, attempts = tools.call(turn.tool)

            approval = APPROVAL_PAUSE_SECONDS if turn.approval else 0.0

            rows.append({
                "run_id": run_id,
                "task_type": task.task_type,
                "turn_idx": turn_idx,
                "prompt_tokens": gen.get("prompt_tokens"),
                "gen_tokens": gen.get("gen_tokens"),
                "cumulative_tokens": gen.get("cumulative_tokens"),
                "model_latency_s": round(gen.get("model_latency_s", 0.0), 6),
                "tool": turn.tool or "",
                "tool_latency_s": round(tool_latency, 6),
                "tool_attempts": attempts,
                "approval_pause_s": approval,
                "peak_mem_mb": _round(gen.get("peak_mem_mb")),
                "kv_cache_pct": _round(gen.get("kv_cache_pct")),
            })

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote {} rows to {}".format(len(rows), out_path))


def _round(v):
    return round(v, 4) if isinstance(v, (int, float)) else v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock", choices=["mock", "mlx", "vllm"])
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--out", default="results/mock.csv")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-url", default=None)
    a = ap.parse_args()
    run(a.backend, a.repeats, a.out, model=a.model, seed=a.seed, base_url=a.base_url)
