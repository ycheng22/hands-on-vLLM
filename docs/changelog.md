# Changelog

All notable changes to the TurboServe-8G project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Planned (Milestone MS1)
- Automated environment reporting script (`scripts/env_report.py`)
- vLLM smoke serving on RTX 2060 Super 8GB
- Startup log parser for memory, weights, and KV block allocation
- Baseline Phase 0 exit gate verification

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
