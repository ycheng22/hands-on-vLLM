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

## The Story

**How much real traffic can one 8 GB consumer GPU serve, and what does each vLLM feature buy?**
Told as a 5-post blog series ([outline](docs/blog/outline.md)); every experiment gets a short note in [docs/experiments/](docs/experiments/README.md).

```mermaid
flowchart LR
    P1["1 · Why vLLM?"] --> P2["2 · Tuning the engine"] --> P3["3 · 4B in 8 GB"] --> P4["4 · Benchmark → service"] --> P5["5 · Scaling out"]
```

> Targets below are **goals, not results**. Measured numbers will appear here with `run_id` citations.

- **Naive vs vLLM**: PagedAttention + continuous batching vs a Transformers server.
- **Engine tuning**: concurrency and preemption, prefix caching, chunked prefill, CUDA graphs, structured outputs, speculative decoding, offline batch.
- **Quantization**: Qwen3-4B in 8 GB with W4A16 GPTQ / W8A8 INT8; target ≥ 95% accuracy recovery vs an FP16 reference.
- **Production**: `/extract` FastAPI service with JSON-schema decoding, Prometheus + Grafana, CI performance gate.
- **Scaling out**: same workloads on Kaggle T4 16 GB and 2× T4 with tensor parallelism.

---

## Experiment Matrix (20 Experiments)

| Post | Experiments | Topic |
|:----:|-------------|-------|
| 1 | `B1` `B2` `M1` | Naive vs vLLM, KV cache memory |
| 2 | `E2.1` `E2.2` `E2.3` `E2.4` `E2.5` `E2.7` `E2.8` `E2.9` | Engine settings and their trade-offs |
| 3 | `Q0` `Q1` `Q2` `Q3` `S1` | Quantization and accuracy recovery |
| 4 | `L1` `G1` | Capacity at SLO, regression gate |
| 5 | `C1` `C3` | T4 16 GB, tensor parallel 2× T4 |

**Tiers** — Core (11): B1, B2, M1, E2.1, E2.2, E2.5, E2.7, Q0, Q1, L1, G1 · Extension (6): E2.3, E2.4, E2.8, Q2, C1, C3 · Optional (3): E2.9, Q3, S1.
**Hardware** — local RTX 2060 Super for everything except Q0 and C1 (Kaggle T4), C3 (Kaggle 2× T4), and quantization jobs (Kaggle).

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
│   ├── experiments.yaml      # Master registry defining all 20 experiments
│   ├── registry.py           # Pydantic schema and registry loader
│   └── serve/                # Per-experiment vLLM engine configurations
├── app/                      # FastAPI travel document extraction microservice
├── bench/                    # Benchmark runner, GuideLLM wrapper, and results storage
├── data/                     # Seeded synthetic travel document generators and splits
├── eval/                     # Evaluation scorer: JSON validity, per-field and micro F1
├── quantize/                 # GPTQ, AWQ, and SmoothQuant recipes (run on Kaggle)
├── analysis/                 # Result aggregation and automated report chart plotting
├── observability/            # Prometheus scrape configs and Grafana dashboards
├── scripts/                  # Utilities for environment probing and flag checks
├── tests/                    # Pytest test suite
├── docs/                     # Documentation, metrics matrices, and technical report
│   ├── plans/                # Milestone implementation plans (MS0 to MS7)
│   ├── experiments/          # One concise note per experiment (blog raw material)
│   ├── blog/                 # Blog series outline and drafts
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
- [x] **MS1**: Environment & Smoke Serving — RTX 2060 Super validation, startup memory parser
- [ ] **MS2**: Data, Schema & Scorer — Seeded travel document generator, Pydantic schema, F1 scorer
- [ ] **MS3**: Benchmark Harness — GuideLLM automation, GPU telemetry, goodput evaluator
- [ ] **MS4**: Baselines & Serving Experiments — Runs for B1, B2, M1, E2.1, E2.2, E2.5, E2.7
- [ ] **MS5**: Quantization & Accuracy — W4A16 GPTQ on 4B model, accuracy recovery evaluation
- [ ] **MS6**: Capacity, Service & Observability — L1 capacity sweep, FastAPI `/extract`, Grafana dashboard
- [ ] **MS7**: Packaging & Blog — 5-post blog series, headline charts, technical report, Kaggle repro notebook

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
