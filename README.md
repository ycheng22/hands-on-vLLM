# TurboServe-8G

> **SLO-Driven LLM Serving on Consumer GPU (RTX 2060 Super 8GB) with vLLM**

[![CI Check](https://img.shields.io/badge/make-check-brightgreen.svg)](#quick-start)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/engine-vLLM-purple.svg)](https://github.com/vllm-project/vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

**TurboServe-8G** is a production-grade LLM inference and serving benchmark engineered specifically for memory-constrained consumer hardware — the **NVIDIA GeForce RTX 2060 Super (8 GB GDDR6)**.

The project systematically demonstrates how to push serving capacity and goodput to the physical limits of consumer silicon while strictly adhering to production Service Level Objectives (SLOs):
- **Chat SLO (Workload W1)**: TTFT p95 ≤ 500 ms, ITL p95 ≤ 60 ms, E2E p95 ≤ 16 s.
- **RAG / Extraction SLO (Workload W2)**: TTFT p95 ≤ 2000 ms, E2E p95 ≤ 8 s, JSON Validity ≥ 98%.

---

## Key Highlights

- **19 Rigorous Experiments**: Spanning naive baselines (B1), vLLM optimizations (B2, M1), feature ablations (E2.1–E2.6), multi-scheme quantization (Q0–Q4), capacity envelopes (L1, C1, C2), and CI performance gates (G1).
- **Quantization with Accuracy Recovery**: Servicing a 4B parameter model (`Qwen/Qwen3-4B`) in 8 GB VRAM using W4A16 GPTQ and W8A8 INT8 with ≥95% accuracy recovery relative to FP16 cloud baselines.
- **Production Extraction Service**: High-performance FastAPI `/extract` microservice featuring constrained decoding (JSON schema), Prometheus instrumentation, and Grafana monitoring dashboards.
- **Reproducible Harness**: Seeded synthetic dataset generator, GuideLLM benchmark automation, and automated chart generation from stored artifacts.

---

## Experiment Matrix (19 Experiments)

| Tier | Experiments | Description |
|------|-------------|-------------|
| **Core (10)** | `B1`, `B2`, `M1`, `E2.1`, `E2.2`, `E2.5`, `Q0`, `Q1`, `L1`, `G1` | Essential baselines, KV memory allocation, prefix caching, structured outputs, W4A16 GPTQ, capacity envelope, and CI regression gate. |
| **Extension (4)** | `E2.3`, `E2.4`, `Q2`, `C1` | Chunked prefill, CUDA graphs vs. eager ablation, W8A8 INT8 SmoothQuant, and Colab T4 (16GB) cost comparison. |
| **Optional (5)** | `E2.6`, `Q3`, `Q4`, `C2`, `S1` | CPU offloading, AWQ vs. GPTQ, RTN naive rounding, Ada/Hopper FP8 comparison, and 7B model stretch test. |

---

## Quick Start

### Prerequisites
- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv) package manager
- WSL2 with Ubuntu 24.04 (for GPU serving with CUDA 12.1+)

### 1. Installation
Clone the repository and install development dependencies:

```bash
git clone https://github.com/ycheng22/hands-on-vLLM.git
cd hands-on-vLLM

# Install dependencies via uv
uv sync --group dev
```

### 2. Verify Repository Scaffold
Run the automated linting and CPU unit test suite:

```bash
# Using Make (Linux / WSL2):
make check

# Or directly with uv:
uv run ruff check .
uv run ruff format --check .
uv run pytest tests/ -v
```

### 3. Environment Configuration
Copy the environment template and configure your local settings:

```bash
cp .env.example .env
```

---

## Repository Structure

```
.
├── configs/                  # Experiment registry and serving YAML configurations
│   ├── experiments.yaml      # Master registry defining all 19 experiments
│   ├── registry.py           # Pydantic schema and registry loader
│   └── serve/                # Per-experiment vLLM engine configurations
├── app/                      # FastAPI travel document extraction microservice
├── bench/                    # Benchmark runner, GuideLLM wrapper, and results storage
├── data/                     # Seeded synthetic travel document generators and splits
├── eval/                     # Evaluation scorer: JSON validity, per-field and micro F1
├── quantize/                 # GPTQ, AWQ, and SmoothQuant quantization recipes
├── analysis/                 # Result aggregation and automated report chart plotting
├── observability/            # Prometheus scrape configs and Grafana dashboards
├── scripts/                  # Utilities for environment probing and flag checks
├── tests/                    # Pytest test suite
├── docs/                     # Documentation, metrics matrices, and technical report
│   ├── plans/                # Milestone implementation plans (MS0 to MS7)
│   ├── environment.md        # Hardware and software environment details
│   ├── compatibility.md      # vLLM CLI flag compatibility log
│   ├── metrics.md            # Metric definitions and Prometheus mappings
│   ├── changelog.md          # Version changelog
│   └── report.md             # Technical report and findings
├── pyproject.toml            # uv project definition and dependency groups
├── Makefile                  # Project automation commands
└── ruff.toml                 # Ruff linting and formatting configuration
```

---

## Project Milestones

- [x] **MS0**: Repo Scaffold — uv setup, ruff, pytest, experiment registry, docs stubs
- [ ] **MS1**: Environment & Smoke Serving — RTX 2060 Super validation, startup memory parser
- [ ] **MS2**: Data, Schema & Scorer — Seeded travel document generator, Pydantic schema, F1 scorer
- [ ] **MS3**: Benchmark Harness — GuideLLM automation, GPU telemetry, goodput evaluator
- [ ] **MS4**: Baselines & Serving Experiments — Runs for B1, B2, M1, E2.1, E2.2, E2.5
- [ ] **MS5**: Quantization & Accuracy — W4A16 GPTQ on 4B model, accuracy recovery evaluation
- [ ] **MS6**: Capacity, Service & Observability — L1 capacity sweep, FastAPI `/extract`, Grafana dashboard
- [ ] **MS7**: Packaging & Final Report — Production demo recording, headline charts, technical report

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
