# MS0: Repo Scaffold — Implementation Plan

> **Milestone**: MS0 · Repo Scaffold  
> **Week**: 1 (first half)  
> **Dependencies**: None  
> **Estimated effort**: ~4 hours

---

## 1. Goal and Acceptance Checks

**Goal**: Create a clean, well-structured uv project with all tooling, directory skeleton, experiment registry, and documentation stubs so that all subsequent milestones have a consistent foundation.

**Acceptance checks** (from Section 11.1):
- [ ] `make check` runs lint (ruff) and tests (pytest) on CPU and passes
- [ ] The experiment registry (`configs/experiments.yaml`) loads all Section 6.4 experiment IDs with their tiers

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| Python 3.12 is available in WSL2 | `python3.12 --version` |
| `uv` is installed or installable | `uv --version` or `pip install uv` |
| Git is configured with user/email | `git config user.name && git config user.email` |
| WSL2 Ubuntu 24.04 is running | `lsb_release -a` |
| Sufficient disk space (>50 GB free) | `df -h` |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `pyproject.toml` | uv project config with dependency groups (`serve`, `bench`, `quant`) | New |
| `uv.lock` | Locked dependencies | New |
| `Makefile` | Core targets: `check`, `lint`, `test`, `setup`, `serve`, `bench`, `report` | New |
| `.gitignore` | Python, venv, results, .env exclusions | New |
| `.env.example` | Documented env vars (HF_TOKEN, ports, paths) — no real secrets | New |
| `ruff.toml` | Ruff linter + formatter config | New |
| `configs/experiments.yaml` | Experiment registry: all IDs from Section 6.4 with tier, config, workload, load profile, metrics | New |
| `configs/serve/.gitkeep` | Placeholder for per-experiment vLLM config YAMLs | New |
| `app/__init__.py` | FastAPI extraction service package stub | New |
| `bench/__init__.py` | Benchmark harness package stub | New |
| `bench/results/.gitkeep` | Results directory placeholder | New |
| `data/.gitkeep` | Synthetic travel documents directory | New |
| `eval/__init__.py` | Evaluation package stub | New |
| `quantize/.gitkeep` | Quantization recipes directory | New |
| `analysis/__init__.py` | Analysis scripts package stub | New |
| `observability/.gitkeep` | Docker compose, dashboards directory | New |
| `scripts/__init__.py` | Utility scripts package stub | New |
| `tests/__init__.py` | Test suite root | New |
| `tests/test_registry.py` | Validates experiment registry loads all IDs | New |
| `docs/environment.md` | Environment details stub (filled in MS1) | New |
| `docs/compatibility.md` | CLI flag verification log stub | New |
| `docs/metrics.md` | Metric name mapping stub | New |
| `docs/changelog.md` | Change log | New |
| `docs/report.md` | Technical report stub | New |
| `README.md` | Project README with quick-start | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make setup` | Run `uv sync --all-groups` to install all dependencies |
| `make check` | Run `make lint` + `make test` |
| `make lint` | Run `ruff check . && ruff format --check .` |
| `make test` | Run `pytest tests/ -v` |
| `make serve` | Start vLLM server (requires `CONFIG` variable) |
| `make bench` | Run benchmark (requires `EXP` variable) |
| `make report` | Generate charts from stored results |
| `make data` | Generate synthetic travel documents |

### Config Keys — `configs/experiments.yaml`

```yaml
experiments:
  - id: "B1"
    tier: "core"
    phase: 1
    description: "Naive Transformers baseline"
    hardware: "2060_super"
    model: "Qwen/Qwen3-1.7B"
    precision: "fp16"
    config: "configs/serve/b1_naive.yaml"
    workload: "W1"
    load_profile: "synchronous + concurrent 1-16"
    primary_metrics: ["ttft", "itl", "output_tokens_per_s"]
    slo_version: "v1"
```

### Registry Loader Function Signature

```python
# configs/registry.py
def load_registry(path: str = "configs/experiments.yaml") -> dict[str, Experiment]:
    """Load and validate the experiment registry. Returns dict keyed by experiment ID."""

@dataclass
class Experiment:
    id: str
    tier: str  # "core" | "extension" | "optional"
    phase: int
    description: str
    hardware: str
    model: str
    precision: str
    config: str
    workload: str
    load_profile: str
    primary_metrics: list[str]
    slo_version: str
```

---

## 5. Step-by-Step Tasks

### Step 1: Initialize uv project (~30 min)
- [ ] Run `uv init` in the repo root
- [ ] Configure `pyproject.toml` with project metadata, Python 3.12 requirement
- [ ] Add dependency groups: `serve` (vllm, fastapi, uvicorn), `bench` (guidellm, lm-eval-harness), `quant` (llmcompressor)
- [ ] Add dev dependencies: ruff, pytest
- [ ] Run `uv sync --group serve --group bench` to generate lockfile
- **Test**: `uv run python -c "print('ok')"` succeeds

### Step 2: Create directory skeleton (~20 min)
- [ ] Create all directories with `__init__.py` or `.gitkeep` as listed in File Plan
- [ ] Create `.gitignore` (Python bytecode, `.env`, `*.egg-info`, `bench/results/`, `__pycache__/`, `.venv/`)
- [ ] Create `.env.example` with documented variables
- **Test**: `find . -name '*.py' | head -20` shows the expected tree

### Step 3: Configure linting and formatting (~15 min)
- [ ] Create `ruff.toml` with line-length=100, target Python 3.12, select rules (E, F, I, W)
- [ ] Verify: `uv run ruff check .` passes with 0 errors
- [ ] Verify: `uv run ruff format --check .` passes
- **Test**: Introduce a deliberate lint error → ruff catches it → revert

### Step 4: Create the experiment registry (~45 min)
- [ ] Create `configs/experiments.yaml` with all 19 experiment entries from Section 6.4 (B1, B2, M1, E2.1–E2.6, Q0–Q4, L1, C1, C2, S1, G1)
- [ ] Each entry has: `id`, `tier`, `phase`, `description`, `hardware`, `model`, `precision`, `config`, `workload`, `load_profile`, `primary_metrics`, `slo_version`
- [ ] Mark tier correctly: core/extension/optional per Section 0.1
- **Test**: Manual YAML validation with `python -c "import yaml; yaml.safe_load(open('configs/experiments.yaml'))"`

### Step 5: Build the registry loader (~30 min)
- [ ] Create `configs/__init__.py` and `configs/registry.py`
- [ ] Implement `load_registry()` with Pydantic or dataclass validation
- [ ] Validate that all required fields are present and tier values are valid
- **Test**: `uv run python -c "from configs.registry import load_registry; r = load_registry(); print(len(r))"`

### Step 6: Write registry tests (~20 min)
- [ ] Create `tests/test_registry.py`
- [ ] Test: all 19 experiment IDs are loaded
- [ ] Test: all Core-tier experiments (B1, B2, M1, E2.1, E2.2, E2.5, Q0, Q1, L1, G1) are present
- [ ] Test: no duplicate IDs
- [ ] Test: invalid YAML raises an appropriate error
- **Test**: `uv run pytest tests/test_registry.py -v` — all pass

### Step 7: Create the Makefile (~20 min)
- [ ] Define targets: `setup`, `check`, `lint`, `test`, `serve`, `bench`, `data`, `report`
- [ ] `make check` = `make lint` + `make test`
- [ ] `make serve` requires `CONFIG` env/arg
- [ ] Add `.PHONY` declarations
- **Test**: `make check` passes (lint + tests)

### Step 8: Create documentation stubs (~15 min)
- [ ] `docs/environment.md` — header + "To be filled in MS1"
- [ ] `docs/compatibility.md` — header + table template
- [ ] `docs/metrics.md` — header + metric name mapping template
- [ ] `docs/changelog.md` — header + MS0 entry
- [ ] `docs/report.md` — header + section outline
- [ ] Update `README.md` with project title, description, quick-start (make setup, make check)
- **Test**: All files exist and are non-empty

### Step 9: Initial commit and verify (~10 min)
- [ ] `git add -A && git commit -m "MS0: repo scaffold with uv, ruff, pytest, experiment registry"`
- [ ] Run `make check` one final time from a clean state
- **Test**: `make check` passes; `git status` is clean

---

## 6. Key Commands and Expected Output

```bash
# Step 1: Initialize
uv init
uv sync --group serve --group bench
# Expected: .venv created, dependencies installed

# Step 4: Validate YAML
python -c "import yaml; d = yaml.safe_load(open('configs/experiments.yaml')); print(f'{len(d[\"experiments\"])} experiments loaded')"
# Expected: 19 experiments loaded

# Step 6: Run tests
uv run pytest tests/test_registry.py -v
# Expected:
# tests/test_registry.py::test_all_ids_loaded PASSED
# tests/test_registry.py::test_core_experiments_present PASSED
# tests/test_registry.py::test_no_duplicate_ids PASSED

# Step 7: Full check
make check
# Expected:
# ruff check . → All checks passed!
# ruff format --check . → 0 files would be reformatted
# pytest tests/ -v → X passed
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| `uv` not available in WSL2 | Install via `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| vLLM wheel not available for Python 3.12 on this CUDA version | Check PyPI first; fall back to 3.11 or Docker |
| YAML schema for experiments might evolve | Design the registry loader to be forward-compatible (ignore unknown fields) |
| Makefile syntax differences between GNU Make versions | Use simple POSIX-compatible syntax |

---

## 8. Explicitly Out of Scope

- Installing or starting vLLM (that's MS1)
- Creating synthetic data or the scorer (that's MS2)
- Any GPU work or model downloads
- Filling in documentation content (stubs only)
- CI/CD pipeline setup
