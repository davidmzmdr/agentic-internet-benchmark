# Agentic Workload Benchmark (AWB)

A small, reproducible benchmark that measures how multi-turn LLM agents stress
serving infrastructure: tool fan-out, retries, latency by stage, token volume,
cost per task, and memory / KV-cache growth across turns.

It is backend-swappable and replays the same fixed agent plans across backends,
so results are comparable across serving stacks:

- `mock` runs anywhere with no model (pipeline check and baseline)
- `mlx`  real inference on Apple Silicon, on-device peak memory
- `vllm` real inference on an NVIDIA GPU, KV-cache utilization from the engine

## Quick start (mock, runs anywhere)
```
pip install -r requirements.txt
python -m bench.runner  --backend mock --repeats 12 --out results/mock.csv
python -m bench.analyze --csv results/mock.csv --label mock --outdir figures
```

## Apple Silicon (Mac)
```
pip install mlx-lm
python -m bench.runner  --backend mlx --repeats 12 --out results/mlx.csv
python -m bench.analyze --csv results/mlx.csv --label mlx --outdir figures
```

## NVIDIA GPU (cloud), datacenter KV-cache slice
```
pip install vllm requests
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-8B --port 8000  &
python -m bench.runner  --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --repeats 12 --out results/vllm.csv
python -m bench.analyze --csv results/vllm.csv --label vllm --outdir figures
```

Models shown are openly available with no license gate, and any can be swapped
with `--model`. The on-device example uses the code default, Qwen2.5-7B-Instruct
(4-bit); the datacenter slice uses Qwen3-8B to match the study behind the paper.

## Performance model
Fit, validate (on held-out runs), and project to multi-GPU scale:
```
python -m bench.model --csv results/mlx.csv --label mlx --outdir figures --free-mem-gb 40 --context-tokens 4000
```
Reports held-out MAPE for latency and memory, and projects concurrent-conversation
capacity across GPUs from the calibrated memory model. Here `--free-mem-gb` is GPU
memory already free of model weights, used directly, and `--context-tokens` sets the
average context length for the projection; the values shown reproduce the worked
example in the paper, about 29 concurrent conversations on one replica, and match
Figure 4. Omitting both flags falls back to `--device-mem-gb` minus `--weight-gb`
at the benchmark's measured mean context.


Running `bench/model.py` as shown regenerates the projection chart that appears as Figure 4 in the paper (`figures/fig_projection_mlx.png`). The validation panels in the paper's Figure 3 combine the per-stack outputs of `bench/model.py`: the vLLM latency panel, the MLX latency panel, and the MLX memory panel.

## Concurrency validation (optional, run on the GPU)
Validates the capacity projection at real operating points:
```
python -m bench.concurrency --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --concurrency 1 --out results/conc_c1.csv
python -m bench.concurrency --backend vllm --model Qwen/Qwen3-8B --base-url http://localhost:8000 --concurrency 8 --out results/conc_c8.csv
```

Exact versions, hardware, and measured cost for the runs behind the paper are
recorded in `metadata/environment.md`.
