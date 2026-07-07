"""Agentic Workload Benchmark (AWB).

A small, reproducible benchmark that measures how multi-turn LLM agents
generate workload on serving infrastructure. It is backend-swappable:
- mock   : runs anywhere, no model needed (for pipeline checks and baselines)
- mlx    : real inference on Apple Silicon, with on-device memory measurement
- vllm   : real inference on an NVIDIA GPU, with KV-cache / scheduler metrics

The benchmark holds the agent's tool-call plan fixed per task so that the
same workload shape can be replayed across backends, making cross-stack
comparison apples to apples.
"""
__version__ = "0.1.0"
