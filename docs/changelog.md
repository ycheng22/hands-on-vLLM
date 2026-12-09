# Changelog

All notable changes to the TurboServe-8G project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [1.1.0] - 2026-12-09 (Post 5: C1/C3 on Kaggle, demo)

### Added
- C1 (Kaggle T4 16 GB) and C3 (2× T4, TP=2) results: `bench/results/kaggle_t4`, `bench/results/kaggle_2xt4`, `eval/results/Q0-t4{,-free}`; notes `docs/experiments/C1.md`, `C3.md`; chart `docs/charts/C1_C3_scaleout.png`.
- Kaggle script kernel `notebooks/kaggle/` + `bench/sessions/kaggle.sh`; code and the Q1 checkpoint as private Kaggle datasets. Replaces `notebooks/kaggle_c1_c3_q0.ipynb` (it cloned GitHub, which lacked this branch).
- `bench/run.py --model/--precision/--hardware`; `bench/gpu_logger.py` honours `CUDA_VISIBLE_DEVICES`.
- Demo recording: `docs/demo/` (GIF, asciinema cast, UI screenshots), `scripts/record_demo.py`.
- Post 5 draft; report §5 and lessons; README key result and hardware row.

### Verified
- `make up` (Docker): app, Prometheus and Grafana; 15/15 dashboard queries return data; 80/80 `/extract` through the container (`docs/demo/prometheus_panels.png`, `analysis/prom_snapshot.py`).
- IFEval gap analysed prompt by prompt (`analysis/ifeval_paired.py`, Q1 note).

### Fixed
- `app/ui.html`: output wraps; chat replies shown as text, not a JSON string.
- Post 5 cited 20,304 KV tokens for L1; L1 runs had 24,656 (20,304 was the MS5 Q1 start).

---

## [1.0.0-core] - 2026-12-08 (Milestone MS7)

### Added
- README rewrite: headline chart, key results with run_ids, experiments table, quick start (CPU path + GPU path).
- `docs/charts/headline.png` (`analysis/charts.py --charts headline`, part of `make report`).
- Report summary and sections 4–6; `docs/resume_bullets.md`.
- Blog drafts `docs/blog/post-1..4`, Post 5 skeleton (waits for C1/C3).
- `make demo`; MIT `LICENSE`.

### Verified
- Fresh clone: `uv sync`, `make check` (15 tests), `make report` (12 charts).
## [0.6.0] - 2026-12-08 (Milestone MS6)

### Added
- Production serving config `configs/serve/l1.yaml` (Qwen3-4B W4A16); app, `perf_check.py` and compose default to it.
- L1 sweep and confirmation sessions (`bench/sessions/ms6*.sh`, `l1_w1_confirm.sh`), `scripts/l1_knee.py`.
- G1 regression gate baseline `bench/baselines/g1.json`, negative test `bench/sessions/g1_negative.sh` with
  `configs/serve/g1_regression_eager.yaml`.
- `scripts/extract_smoke.py` (`/extract` end-to-end on dev docs), `scripts/demo.sh`, `docs/demo_script.md`.
- Chart `L1_capacity.png`; notes [L1](experiments/L1.md), [G1](experiments/G1.md).

### Results
- Max rate meeting SLO v1 on every rep: **0.42 req/s** measured (2-min Poisson, 8/8 runs); 0.50 req/s passes 5/8.
- 10-minute Poisson at 0.36 req/s fails (83.2% in SLO): misses cluster in bursts. Constant 0.35 req/s holds 100%.
- G1: PASS 7/7 on re-run; `--enforce-eager` FAILs (p95 E2E 4.07 → 12.3 s, SLO 72.5%), exit 1.
- `/extract`: 20/20 valid on first attempt, p95 7.0 s, F1 0.822.

### Fixed
- Capacity chart crashed when two run groups shared an arrival rate; groups now merge per x.
## [0.5.0] - 2026-12-08 (Milestone MS5)

### Added
- `quantize/build_calibration.py` (256 samples: travel calibration split + UltraChat) and
  `quantize/w4a16_gptq.py` (LLM Compressor GPTQ W4A16, group 128, `lm_head` FP16). Quantized locally in 14.5 min.
- Q1 config (`configs/serve/q1_w4a16_gptq.yaml`, Marlin kernel) and Q0 FP16 reference via CPU offload
  (`configs/serve/q0_reference.yaml`).
- `eval/run_extraction_eval.py` (A1), `eval/run_lm_eval.py` (A2: GSM8K, IFEval via lm-eval `run`),
  `eval/recovery_table.py`; chart `Q1_quantization.png`.
- Notes [Q0](experiments/Q0.md), [Q1](experiments/Q1.md).

### Results
- A1 micro-F1: 1.7B FP16 0.678 · 4B W4A16 0.844 · 4B FP16 0.855 → **98.7% recovery**.
- A2 (first 100): GSM8K strict 0.65 vs 0.57; IFEval prompt-strict 0.67 vs 0.73 (91.8%, below the 95% gate).

### Fixed
- lm-eval request timeout raised to 3600 s (CPU-offloaded decode is ~1 step/s).

## [0.4.0] - 2026-12-08 (Milestone MS4)

### Added
- Naive Transformers server `bench/naive_server.py` (B1) and session scripts `bench/sessions/`.
- Serving configs for M1, E2.1–E2.4, E2.7; `analysis/charts.py` (`make report`).
- Notes and charts: B1, B2, M1, E2.1, E2.2, E2.3, E2.4, E2.5, E2.7, E2.8.

### Results
- vLLM vs naive: 6× at 1 stream, 32× at 16 (`B1-*`, `B2-*`); KV pool = memory math to the token (`M1-*`).
- Prefix caching 1.20 → 2.27 req/s at 75% reuse; CUDA graphs 3× single-stream; JSON schema 74 → 100% valid.

### Fixed
- W3/W5 prompt sizes (travel text is ~2.2–2.4 chars/token); the first W5 pass exceeded `max-model-len`
  and is kept in `bench/results/_invalid/`. Loaders skip `_`-prefixed result folders.
- Bar charts no longer average runs from different load levels.

## [0.3.0] - 2026-12-08 (Milestone MS3)

### Added
- **Benchmark harness** `python -m bench.run` (`make bench EXP=<id> [SMOKE=1] [LAUNCH=1] [LEVELS=...]`):
  registry experiment → one run folder per load level under `bench/results/<hardware>/<date>/<run_id>/`
  with `manifest.json`, `summary.json`, `requests.jsonl`, `gpu.csv`, `metrics_snapshot.json`,
  `metrics_timeseries.csv`, `scenario.json` (+ `outputs.jsonl` for W2).
- GuideLLM 0.8.1 driver via scenario files (`bench/guidellm_runner.py`); per-request records parsed from the JSON report.
- SLO v1 evaluation and goodput (`bench/slo_evaluator.py`); vLLM `/metrics` counter diffs and 1 s gauge polling
  (`bench/metrics_snapshot.py`); nvidia-smi logger (`bench/gpu_logger.py`).
- Workloads W1 (synthetic 256/256), W2 (MS2 travel docs, scored against gold), W3 (shared ~800-token prefix,
  `--prefix-share`), W4 (3000/128), W5 (80/20 short/long mix).
- Options: `--launch` (start/stop the server, record startup), `--server-log` (reuse a running server),
  `--reps`, `--tag` (variant), `--json-schema` (guided JSON), `--mode offline` (vLLM `LLM` class, E2.8).
- `analysis/aggregate.py` (`make aggregate`): one markdown/CSV table from all `summary.json` files.
- `bench/session.sh`: start one server, run many invocations, stop (WSL).

### Verified (real GPU smoke, 2026-12-08)
- `B2-sync-r1-smoke`: 20/20 ok, TTFT p95 120.8 ms, ITL p95 10.5 ms, 92 output tok/s, all `/metrics` fields populated.
- `E2.8-offline-r1-smoke`: 20/20 docs, 100% valid JSON, 70% schema-valid, micro-F1 0.645.

### Changed
- `app/serve.py` runs the `vllm` entry point of the interpreter's venv (works without an activated venv).
- Registry: B2 config → `configs/serve/b2.yaml`.
- HF cache: Qwen3-1.7B and Qwen1.5-4B-AWQ moved from WSL `~/.cache` into `D:/huggingface_cache` (shared blob store copied).

### Deviations from the MS3 plan
- No test files (project rule: no automated tests unless asked); verified with a GuideLLM mock server and real-GPU smoke runs.
- W3/W5 built in MS3 (not MS4) since the builders share the W2 code.
- Warm-up is the harness's own (20 short generic requests), so it never primes the prefix cache.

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
