# Reproducibility Environment

This file records the exact environment used to produce the results in
"Serving the Agentic Internet: A Reproducible Measurement Study of Multi-Turn
LLM Agent Workloads."

## Determinism (same on every run)
- Random seed: 7 (runner.py / concurrency.py default `--seed 7`)
- Repeats per backend: 12 (`--repeats 12`)
- Task plans: fixed in tasks.py (support_resolution, transaction_flow,
  research_summarize); true tool calls per task = 4, 3, 6 respectively
- Tool latency / failure profiles: mock_tools.py TOOL_PROFILES
- Modeled human approval pause: APPROVAL_PAUSE_SECONDS = 4.0 (a workload
  parameter, not a measured value)

## On-device stack (MLX, Apple Silicon) -> results/mlx.csv
- Model: mlx-community/Qwen2.5-7B-Instruct-4bit
- Framework: MLX / mlx-lm
- Apple Silicon model: Apple M4 Max
- Unified memory (RAM): 64 GB
- macOS version: 26.5.1
- mlx-lm version: 0.31.3
- Memory signal: peak_mem_mb from mx.metal.get_peak_memory()
- Command:
  `python -m bench.runner --backend mlx --repeats 12 --out results/mlx.csv`

## Datacenter stack (vLLM, NVIDIA) -> results/vllm.csv
- Model: Qwen3-8B (pass explicitly with `--model`; the code default is Qwen2.5-7B)
- Serving engine: vLLM 0.24.0
- PyTorch: 2.11.0+cu130
- GPU: NVIDIA A40
- VRAM: 48 GB
- GPU driver version: 570.211.01
- CUDA version: 13.0 (torch 2.11.0+cu130)
- Instance type / provider: RunPod on-demand Pod, 1x NVIDIA A40 (48 GB),
  "vLLM Latest" template (image vllm/vllm-openai:v0.24.0)
- Measured cost: 0.44 USD/hour
- Memory signal: kv_cache_pct scraped from the vLLM /metrics endpoint
  (gauge `vllm:kv_cache_usage_perc` or `vllm:gpu_cache_usage_perc`,
  depending on vLLM version)
- Commands:
  `python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-8B --port 8000 &`
  `python -m bench.runner --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --repeats 12 --out results/vllm.csv`

## Concurrency validation (optional, vLLM) -> results/conc_c1.csv, results/conc_c8.csv
- `python -m bench.concurrency --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --concurrency 1 --out results/conc_c1.csv`
- `python -m bench.concurrency --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --concurrency 8 --out results/conc_c8.csv`

## Performance model and figures
- `python -m bench.model   --csv results/mlx.csv  --label mlx  --outdir figures --free-mem-gb 40 --context-tokens 4000 --detailed`
  - `--free-mem-gb` is GPU memory already free of model weights, used directly; `--context-tokens 4000` projects at the worked-example context. Together they reproduce the paper's worked example, about 29 concurrent conversations on one replica, and match Figure 4. Omitting both flags falls back to `--device-mem-gb` minus `--weight-gb` at the benchmark's measured mean context.
- `python -m bench.analyze --csv results/mock.csv --label mock --outdir figures`
- `python -m bench.analyze --csv results/mlx.csv  --label mlx  --outdir figures`
- `python -m bench.analyze --csv results/vllm.csv --label vllm --outdir figures`

## Result files and their models
- mock.csv : MockBackend (no model; pipeline check and baseline)
- mlx.csv  : Qwen2.5-7B-Instruct-4bit via MLX (on-device)
- vllm.csv : Qwen3-8B via vLLM 0.24.0 on NVIDIA A40 (datacenter)
