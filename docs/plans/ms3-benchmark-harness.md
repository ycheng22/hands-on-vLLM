# MS3: Benchmark Harness — Implementation Plan

> **Milestone**: MS3 · Benchmark Harness  
> **Week**: 2  
> **Dependencies**: MS1, MS2  
> **Estimated effort**: ~8 hours

---

> **Scope update (2026-12-07)** — see [implementation-plan.md](../implementation-plan.md#scope-update-2026-12-07).
> - `manifest.json` must hold everything the [experiment note template](../experiments/_TEMPLATE.md) needs: hardware label, vLLM/torch versions, model revision, full flag set.
> - Scrape V1 metrics from [metrics.md](../metrics.md), including preemptions, prefix-cache hits/queries, and spec-decode draft/accepted tokens.
> - Support an offline-batch mode (vLLM `LLM` class) for E2.8 next to the online GuideLLM runs.

---

## 1. Goal and Acceptance Checks

**Goal**: Build a benchmark runner driven by the experiment registry that wraps GuideLLM, logs GPU metrics, captures vLLM `/metrics` snapshots, writes standardized result files (manifest/summary/requests), computes goodput and SLO evaluation, and produces aggregated tables.

**Acceptance checks** (from Section 11.1):
- [ ] `make bench EXP=B2 SMOKE=1` creates a complete run folder in under 2 minutes
- [ ] `analysis/aggregate.py` produces one tidy table from the run results
- [ ] Goodput unit tests pass

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS1 complete — vLLM can serve Qwen3-1.7B | `make smoke` passes |
| MS2 complete — experiment registry loads | `make test` passes |
| GuideLLM is installed | `guidellm --help` |
| `nvidia-smi` is available for GPU logging | `nvidia-smi --query-gpu=...` |
| vLLM `/metrics` endpoint is accessible | `curl http://localhost:8000/metrics` |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `bench/run.py` | Main benchmark runner: reads registry, starts GPU logger, runs GuideLLM, captures metrics, writes results | New |
| `bench/gpu_logger.py` | Background nvidia-smi logger at 1s interval → `gpu.csv` | New |
| `bench/metrics_snapshot.py` | Capture vLLM `/metrics` before and after a run | New |
| `bench/results_writer.py` | Write manifest.json, summary.json, requests.jsonl | New |
| `bench/slo_evaluator.py` | Evaluate per-request SLO compliance, compute goodput | New |
| `bench/config.py` | SLO thresholds, workload definitions, load profile mappings | New |
| `bench/__init__.py` | Package init | Modified |
| `analysis/aggregate.py` | Aggregate multiple run summaries into a single comparison table | New |
| `analysis/__init__.py` | Package init | Modified |
| `tests/test_slo_evaluator.py` | Unit tests for goodput and SLO evaluation | New |
| `tests/test_results_writer.py` | Tests for result file format validation | New |
| `tests/fixtures/bench/` | Sample GuideLLM output for testing | New |
| `Makefile` | Add `bench` target | Modified |
| `docs/changelog.md` | MS3 entry | Modified |
| `docs/metrics.md` | Map vLLM metric names to project definitions | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make bench EXP=B2` | Run full benchmark for experiment B2 |
| `make bench EXP=B2 SMOKE=1` | Run smoke benchmark (<2 min) |
| `make bench EXP=B2 SEED=42` | Explicit seed |
| `make aggregate` | Run `analysis/aggregate.py` on all results |

### CLI — `bench/run.py`

```
python bench/run.py \
  --exp <experiment_id> \      # From configs/experiments.yaml
  --seed 42 \
  --out bench/results/ \
  --smoke \                     # Smoke mode: 20 requests, 60s max
  --server-url http://localhost:8000 \
  --repetition 1                # Which repetition (1, 2, 3)
```

**Output directory** (`bench/results/<hardware>/<date>/<run_id>/`):
```
bench/results/rtx2060s/2024-01-15/B2-conc8-r1/
├── manifest.json       # Code commit, model rev, config hash, etc.
├── summary.json        # Aggregated metrics (ttft_p95_ms, itl_p95_ms, etc.)
├── requests.jsonl      # Per-request: ID, times, tokens, SLO pass/fail
├── gpu.csv             # nvidia-smi snapshots (timestamp, util%, mem_used, power)
└── metrics_snapshot.json  # vLLM /metrics before and after
```

### Result File Schemas

**manifest.json**:
```json
{
  "run_id": "B2-conc8-r1",
  "experiment_id": "B2",
  "timestamp": "2024-01-15T10:30:00Z",
  "git_commit": "abc1234",
  "model_revision": "...",
  "tokenizer_revision": "...",
  "config_hash": "sha256:...",
  "dataset_hash": "sha256:...",
  "attention_backend": "XFORMERS",
  "slo_version": "v1",
  "offered_rate": null,
  "measured_duration_s": 120,
  "software_versions": {
    "vllm": "0.x.y",
    "pytorch": "2.x",
    "cuda": "12.x",
    "guidellm": "0.x"
  }
}
```

**summary.json**:
```json
{
  "run_id": "B2-conc8-r1",
  "experiment_id": "B2",
  "hardware": "RTX 2060 Super 8 GB",
  "model_precision": "Qwen3-1.7B · FP16",
  "workload": "W1",
  "load_level": "concurrent 8",
  "ttft_p50_ms": null,
  "ttft_p95_ms": null,
  "ttft_p99_ms": null,
  "itl_p50_ms": null,
  "itl_p95_ms": null,
  "itl_p99_ms": null,
  "e2e_p50_s": null,
  "e2e_p95_s": null,
  "e2e_p99_s": null,
  "output_tokens_per_s": null,
  "total_tokens_per_s": null,
  "request_throughput_rps": null,
  "goodput_rps": null,
  "max_sustainable_rate_at_slo": null,
  "peak_vram_gb": null,
  "peak_kv_usage_pct": null,
  "preemptions": null,
  "error_rate_pct": null,
  "slo_pass": null,
  "notes": ""
}
```

**requests.jsonl** (one line per request):
```json
{
  "request_id": "req-001",
  "workload": "W1",
  "send_time": "2024-01-15T10:30:01.123Z",
  "first_token_time": "2024-01-15T10:30:01.456Z",
  "last_token_time": "2024-01-15T10:30:03.789Z",
  "input_tokens": 256,
  "output_tokens": 128,
  "status": "success",
  "finish_reason": "stop",
  "attempt_count": 1,
  "ttft_ms": 333.0,
  "itl_ms": 18.3,
  "e2e_s": 2.666,
  "slo_ttft_pass": true,
  "slo_itl_pass": true,
  "slo_e2e_pass": true,
  "slo_all_pass": true
}
```

### Scorer/SLO Evaluator Signatures

```python
# bench/slo_evaluator.py
@dataclass
class SLOConfig:
    workload: str            # "W1" (chat) or "W2" (extraction)
    ttft_p95_ms: float       # 500 for chat, 2000 for extraction
    itl_p95_ms: float | None # 60 for chat, None for extraction
    e2e_p95_s: float         # 16 for chat, 8 for extraction
    error_rate_max_pct: float = 1.0

def evaluate_request_slo(request: dict, slo: SLOConfig) -> dict:
    """Add slo_*_pass fields to a request dict."""

def compute_goodput(requests: list[dict], wall_time_s: float) -> float:
    """Count requests where slo_all_pass=True, divide by wall time."""

def compute_summary(requests: list[dict], slo: SLOConfig, wall_time_s: float) -> dict:
    """Compute all summary.json fields from per-request data."""
```

---

## 5. Step-by-Step Tasks

### Step 1: Verify GuideLLM installation and flags (~30 min)
- [ ] Install GuideLLM: `uv add guidellm --group bench`
- [ ] Run `guidellm --help` and document all available flags
- [ ] Identify key flags: `--target`, `--model`, `--rate`, `--max-requests`, `--max-seconds`, `--data`
- [ ] Check if GuideLLM supports: concurrent mode, Poisson mode, sweep mode, output format
- [ ] Record verified flags in `docs/compatibility.md`
- **Test**: `guidellm --help` runs without error; flags documented

### Step 2: Map vLLM `/metrics` endpoint (~20 min)
- [ ] Start vLLM with Qwen3-1.7B; `curl http://localhost:8000/metrics`
- [ ] Map each project metric (Section 6.1) to the actual Prometheus metric name
- [ ] Document the mapping in `docs/metrics.md`
- [ ] Note any metrics that are named differently or missing
- **Test**: `docs/metrics.md` has a complete mapping table

### Step 3: Build GPU logger (`bench/gpu_logger.py`) (~30 min)
- [ ] Background thread or subprocess running `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv,nounits -l 1`
- [ ] Output to `gpu.csv` with headers
- [ ] Start/stop methods for the run.py to control
- [ ] Handle graceful shutdown
- **Test**: Start logger for 5 seconds → produces a csv with ~5 rows

### Step 4: Build metrics snapshot (`bench/metrics_snapshot.py`) (~20 min)
- [ ] Fetch and parse vLLM `/metrics` (Prometheus text format)
- [ ] Store as JSON with timestamp
- [ ] Capture "before" and "after" snapshots so run values can be derived from counter diffs
- **Test**: Returns a dict of metric names → values

### Step 5: Build SLO evaluator (`bench/slo_evaluator.py`) (~45 min)
- [ ] Implement `SLOConfig` with thresholds from Section 3
- [ ] `evaluate_request_slo()`: check each request against applicable SLOs
  - Chat (W1): check TTFT, ITL, and E2E
  - Extraction (W2): check TTFT and E2E only (ITL recorded but not gated)
- [ ] `compute_goodput()`: count requests where ALL applicable SLOs pass simultaneously
- [ ] `compute_summary()`: calculate percentiles, throughput, goodput, error rate, slo_pass
- **Test**: Unit test with hand-crafted request lists

### Step 6: Write SLO evaluator tests (~30 min)
- [ ] `tests/test_slo_evaluator.py`:
  - All requests pass → goodput = request_throughput
  - Half requests fail TTFT → goodput ≈ 0.5× throughput
  - Zero requests → handle gracefully
  - Chat vs extraction SLO application
  - Edge case: request exactly at threshold
- **Test**: `pytest tests/test_slo_evaluator.py -v` — all pass

### Step 7: Build results writer (`bench/results_writer.py`) (~30 min)
- [ ] `write_manifest()`: git commit, model revision, config hash, software versions
- [ ] `write_summary()`: from `compute_summary()` output
- [ ] `write_requests()`: JSONL format, one line per request
- [ ] Auto-generate `run_id` from experiment_id + load_level + repetition
- [ ] Create output directory: `bench/results/<hardware>/<date>/<run_id>/`
- **Test**: Write to a temp dir → verify files exist and parse correctly

### Step 8: Build the main benchmark runner (`bench/run.py`) (~60 min)
- [ ] Load experiment from registry by ID
- [ ] Resolve config, workload, load profile
- [ ] Warm-up phase: send 20 requests (discard results)
- [ ] Start GPU logger
- [ ] Capture before-metrics snapshot
- [ ] Run GuideLLM with appropriate flags
- [ ] Capture after-metrics snapshot
- [ ] Stop GPU logger
- [ ] Parse GuideLLM output into per-request records
- [ ] Evaluate SLOs on each request
- [ ] Compute summary
- [ ] Write all result files
- [ ] `--smoke` mode: 20 requests, 60s max, skip warm-up
- **Test**: `python bench/run.py --exp B2 --smoke --out /tmp/bench_test` creates all files

### Step 9: Build aggregation script (`analysis/aggregate.py`) (~30 min)
- [ ] Scan `bench/results/` for `summary.json` files
- [ ] Merge into a single DataFrame/table
- [ ] Output as markdown table and/or CSV
- [ ] Support filtering by experiment_id, hardware, date
- **Test**: `python analysis/aggregate.py --results-dir bench/results/` produces a table

### Step 10: Add Makefile targets and final verification (~20 min)
- [ ] Add `bench` target: `python bench/run.py --exp $(EXP) --seed $(SEED) --out bench/results/ $(if $(SMOKE),--smoke)`
- [ ] Add `aggregate` target
- [ ] Run `make bench EXP=B2 SMOKE=1` with vLLM running
- [ ] Verify complete run folder is created in under 2 minutes
- [ ] Run `make aggregate`
- [ ] Run `make check` — all tests pass
- [ ] Update `docs/changelog.md`
- [ ] Commit
- **Test**: All acceptance checks pass

---

## 6. Key Commands and Expected Output

```bash
# Verify GuideLLM
guidellm --help
# Expected: Shows all available CLI options

# Check vLLM metrics
curl -s http://localhost:8000/metrics | head -20
# Expected: Prometheus-formatted metrics

# Smoke benchmark
make bench EXP=B2 SMOKE=1
# Expected: Run folder created at bench/results/rtx2060s/<date>/B2-sync-r1/
# with manifest.json, summary.json, requests.jsonl, gpu.csv, metrics_snapshot.json

# Aggregate
make aggregate
# Expected: Markdown table with summary metrics printed to stdout

# Tests
uv run pytest tests/test_slo_evaluator.py tests/test_results_writer.py -v
# Expected: All PASSED
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| GuideLLM output format is different from expected | Parse actual output first; adapt parser to real format |
| GuideLLM doesn't support all load profiles | Implement unsupported profiles (e.g., Poisson) as wrappers |
| vLLM `/metrics` names differ from plan | Map actual names; update `docs/metrics.md` |
| nvidia-smi not available in WSL2 | Use `nvidia-smi.exe` from Windows path, or vLLM's own memory reporting |
| Smoke run takes >2 minutes | Reduce request count further; optimize warm-up |

---

## 8. Explicitly Out of Scope

- Running actual baseline experiments (B1, B2 full runs — that's MS4)
- Creating workload data files (using GuideLLM synthetic data or the MS2 data)
- Implementing the naive Transformers server (that's MS4)
- Chart generation (that's MS4/MS7)
- Accuracy evaluation with lm-eval-harness (that's MS5)

---

## 9. As Built (2026-12-08)

| Plan | As built | Why |
|---|---|---|
| `tests/test_slo_evaluator.py`, `tests/test_results_writer.py` | Not written | Project rule: no automated tests unless asked. Verified with GuideLLM mock server + real-GPU smoke. |
| GuideLLM CLI flags | Scenario file (`guidellm run -c scenario.json`) | 0.8.1 CLI flags differ from the plan; one JSON spec is reproducible and saved per run. |
| `python bench/run.py` | `python -m bench.run` | Package imports. |
| W1-W3 only | W1-W5 builders | W3/W5 share the W2 file builder. |
| GuideLLM warm-up | Own warm-up (20 generic requests) | Must not prime the prefix cache. |
| — | `--launch`, `--server-log`, `--reps`, `--tag`, `--json-schema`, `--mode offline` | Needed by MS4 sweeps. |
| — | W2 outputs scored against gold in every run | Accuracy and latency from the same requests (E2.5, E2.7, E2.8). |
| Venv on `/mnt/d` | Optional WSL-native venv (`~/.venvs/hands-on-vllm`) used by `bench/session.sh` | Importing vLLM over 9P added ~4.7 min to each server start. |

Acceptance: `B2-sync-r1-smoke` (real GPU, launched by the harness) produced a complete run folder; `make aggregate` prints the tidy table.
The full smoke took longer than 2 min only because of server startup (462 s cold, from `/mnt/d`); the benchmark itself ran 56 s.
