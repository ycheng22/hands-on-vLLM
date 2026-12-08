# Changelog

All notable changes to the TurboServe-8G project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Changed (plan review, 2026-12-07)
- Experiment registry: 19 → 20 experiments, each mapped to a blog post (`blog_post` field).
  - Added E2.7 speculative decoding (core), E2.8 offline batch (extension), E2.9 multi-LoRA (optional), C3 tensor parallel on Kaggle 2× T4 (extension).
  - Removed E2.6 CPU offload, Q4 RTN, C2 Ada/Hopper.
  - E2.1 adds a preemption run; E2.3 reframed (chunked prefill is V1 default); E2.4 records startup time; Q0/C1 moved to Kaggle T4 in FP16.
- `docs/metrics.md`: metric names corrected to vLLM 0.32 V1 (verified in source).
- `docs/report.md`, `README.md`: restructured around the 5-post story; unmeasured claims marked as targets.
- MS3–MS7 plans: scope-update notes; MS5 cloud work moved from Colab to Kaggle.

### Added
- `docs/experiments/` (workflow, index, note template) and `docs/blog/outline.md`.
- AGENTS.md §4: write an experiment note after every run.

### Added (Milestone MS2)
- `data/generator.py`: seeded generator; 20 template families (4 doc types × 5 layouts), per-sample format variation and OCR noise, negative `other` docs, distractor amounts. `make data` → calibration 256 / dev 50 / test 150.
- `data/splits.py`: layout-level split isolation; SHA-256 split hashes (identical on Windows and WSL).
- `data/schema.py`: `TravelDocument` with validating normalizers; `extraction_json_schema()` for structured outputs.
- `data/scorer.py`: pair-based TP/FP/FN scoring: per-field F1, micro F1, exact match, validity rates, recovery.
- `data/README.md`: dataset and scoring overview.

---

## [0.2.0] - 2026-10-28 (Milestone MS1)

### Added
- **Environment Reporting & Hardware Characterization**:
  - Created `scripts/env_report.py` capturing system CPU, host RAM, disk capacity, WSL2 OS, CUDA runtime, and GPU VRAM topology.
  - Filled `docs/environment.md` with detected specifications (NVIDIA RTX 2060 Super 8GB GDDR6, WSL2 Ubuntu 24.04 LTS, CUDA 13.4 UMD / 13.0 PyTorch, vLLM 0.32.0, PyTorch 2.13.0+cu130).
- **vLLM Compatibility Verification**:
  - Created `scripts/check_flags.py` programmatically verifying serving flags against `vllm.engine.arg_utils.EngineArgs`.
  - Generated `docs/compatibility.md` confirming 12 production flags and documenting Turing CC 7.5 architectural fallbacks (`FlashAttention-2` unsupported -> auto-selected `TRITON_ATTN`, `enforce-eager: true` saving ~1.5 GB VRAM).
- **YAML-Driven Serving Launcher**:
  - Implemented `app/serve.py` supporting configuration parsing, CLI argument forwarding, and unbuffered stdout/stderr log teeing.
  - Added serving configs: `configs/serve/smoke_1_7b.yaml`, `configs/serve/smoke_4b_q.yaml`, `configs/serve/b2.yaml`.
  - Added unit test suite `tests/test_serve.py`.
- **Startup Log Parser**:
  - Implemented `scripts/parse_startup_log.py` extracting model name, precision, weight memory, available KV cache memory, total KV blocks/tokens, block size, max concurrency, attention backend, and theoretical KV cache formulas.
  - Added unit test suite `tests/test_parse_startup_log.py`.
- **Automated Smoke Test Client**:
  - Created `scripts/smoke_test.py` executing OpenAI-compatible `/v1/chat/completions` requests, tracking success/error rates, and recording latency metrics (avg, p95, min, max).
- **Phase 0 Exit Gates Verified**:
  - **Gate 1 (1.7B FP16 Smoke)**: Served `Qwen/Qwen3-1.7B` on port 8000; completed 100/100 requests with 0 errors (avg latency: 2,125.6 ms, p95: 2,719.9 ms). Parsed startup log recorded in `results/m1_startup_1_7b.json` (weight memory: 3.22 GB, KV cache memory: 2.81 GB, 1,641 KV blocks / 26,256 tokens, 6.41x max concurrency).
  - **Gate 2 (4B W4A16 Smoke)**: Served `Qwen/Qwen1.5-4B-Chat-AWQ` with `quantization: "awq"` and Marlin linear kernel; completed 5/5 requests with 0 errors (avg latency: 1,980.9 ms). Parsed startup log recorded in `results/m1_startup_4b_q.json` (weight memory: 2.99 GB, KV cache memory: 2.99 GB, 489 KV blocks / 7,824 tokens, 1.91x max concurrency).
- **Build Targets**:
  - Added Makefile targets `env-report` and `smoke`.

---

## [0.1.0] - 2026-10-28 (Milestone MS0)

### Added
- **Project Scaffold**: Initialized modern Python 3.12 project with `uv` package manager.
- **Dependency Management**: Configured `pyproject.toml` with dependency groups:
  - `dev`: `pytest`, `ruff`, `pydantic`, `pyyaml`
  - `serve`: `vllm`, `fastapi`, `uvicorn`
  - `bench`: `guidellm`, `lm-eval`
  - `quant`: `llmcompressor`
- **Tooling & Linter**: Configured `ruff.toml` with strict linting rules and code formatting (line-length 100, py312 target).
- **Experiment Registry**:
  - Created `configs/experiments.yaml` defining all 19 experiments from Section 6.4 (B1, B2, M1, E2.1–E2.6, Q0–Q4, L1, C1, C2, S1, G1) partitioned across Core (10), Extension (4), and Optional (5) tiers.
  - Implemented schema validation and loader in `configs/registry.py` using Pydantic.
- **Test Suite**:
  - Created `tests/test_registry.py` covering ID integrity, tier classifications, duplicate detection, schema validation, and missing file handling.
- **Build Automation**:
  - Created `Makefile` with targets: `help`, `setup`, `check`, `lint`, `format`, `test`, `serve`, `bench`, `data`, `report`, `clean`.
  - Added cross-platform virtual environment detection (`.venv` for Windows, `.venv-linux` for WSL).
- **Documentation Stubs**:
  - `docs/environment.md`: Hardware & software environment tracking.
  - `docs/compatibility.md`: vLLM CLI flag compatibility log.
  - `docs/metrics.md`: Conceptual-to-Prometheus metric mapping matrix.
  - `docs/report.md`: Technical report outline.
  - `README.md`: Comprehensive project overview, quick-start guide, and roadmap.
