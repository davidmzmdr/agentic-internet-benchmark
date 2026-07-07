"""Optional: measure serving behavior under concurrent conversations.

This validates the capacity and throughput projection from the performance
model at one or two real operating points. Concurrency contention is a
real-hardware effect, so it is meaningful on the vllm backend running on a
GPU; the mock backend will run the code path but does not model contention.

Usage (cloud GPU, optional, recommended):
  python -m bench.concurrency --backend vllm --base-url http://localhost:8000 \
        --concurrency 1 --out results/conc_c1.csv
  python -m bench.concurrency --backend vllm --base-url http://localhost:8000 \
        --concurrency 8 --out results/conc_c8.csv
"""
import argparse
import csv
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from .tasks import support_resolution
from .mock_tools import ToolRegistry
from .backends import make_backend
from .runner import synth_prompt


def _run_one_task(backend, tools, task):
    total_model, ptok, gtok = 0.0, 0, 0
    for turn in task.turns:
        gen = backend.generate(synth_prompt(turn.prompt_words), turn.gen_words)
        total_model += gen.get("model_latency_s", 0.0)
        ptok += gen.get("prompt_tokens") or 0
        gtok += gen.get("gen_tokens") or 0
        if turn.tool:
            tools.call(turn.tool)
    return total_model, ptok, gtok


def main(backend_name, concurrency, out_path, model=None, seed=7, base_url=None):
    rng = random.Random(seed)
    kw = {"base_url": base_url} if base_url else {}
    backend = make_backend(backend_name, rng, model=model, **kw)
    tools = ToolRegistry(rng)
    tasks = [support_resolution() for _ in range(concurrency)]

    kv_before = backend._kv_cache_pct() if hasattr(backend, "_kv_cache_pct") else None
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(lambda t: _run_one_task(backend, tools, t), tasks))
    makespan = time.perf_counter() - t0
    kv_after = backend._kv_cache_pct() if hasattr(backend, "_kv_cache_pct") else None

    per_task_model = sum(r[0] for r in results) / len(results)
    throughput = concurrency / makespan if makespan > 0 else float("nan")

    row = {
        "backend": backend_name,
        "concurrency": concurrency,
        "makespan_s": round(makespan, 4),
        "throughput_tasks_per_s": round(throughput, 4),
        "avg_per_task_model_s": round(per_task_model, 4),
        "kv_cache_pct_peak": kv_after if kv_after is not None else "",
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader(); w.writerow(row)
    print("concurrency=%d  makespan=%.2fs  throughput=%.3f tasks/s  peak_kv=%s"
          % (concurrency, makespan, throughput, str(kv_after)))
    if backend_name == "mock":
        print("note: mock does not model GPU contention; run this on vllm for a meaningful result.")
    print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["mock", "vllm", "mlx"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="results/conc.csv")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-url", default=None)
    a = ap.parse_args()
    main(a.backend, a.concurrency, a.out, model=a.model, seed=a.seed, base_url=a.base_url)
