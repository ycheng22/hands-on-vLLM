# MS1: Environment and Smoke Serving — Implementation Plan

> **Milestone**: MS1 · Environment and Smoke Serving  
> **Week**: 1 (second half)  
> **Dependencies**: MS0  
> **Estimated effort**: ~6 hours

---

## 1. Goal and Acceptance Checks

**Goal**: Establish a fully verified vLLM environment on Windows/WSL2 with the RTX 2060 Super, serve two models (Qwen3-1.7B FP16 and a pre-quantized Qwen3-4B W4A16), parse startup logs to extract memory metrics, and document everything for reproducibility.

**Acceptance checks** (from Section 11.1):
- [ ] Phase 0 exit gate passes:
  - Qwen3-1.7B in FP16 handles 100 requests with 0 errors
  - A pre-quantized Qwen3-4B W4A16 checkpoint answers 5 requests
- [ ] `docs/environment.md` is filled from real output (OS, driver, CUDA, vLLM, PyTorch versions, attention backend, free disk, cloud GPU availability)
- [ ] `docs/compatibility.md` is filled with verified CLI flags from `vllm serve --help`

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS0 is complete and `make check` passes | Run `make check` |
| Windows NVIDIA driver is up to date | `nvidia-smi` on Windows |
| WSL2 + Ubuntu is installed and working | `wsl --list --verbose` |
| GPU is visible inside WSL2 | `nvidia-smi` inside WSL2 |
| Monitor connected to iGPU (UHD 630) to free VRAM | Check display settings |
| ~20 GB free disk for model weights | `df -h` |
| `.wslconfig` has `memory=40GB` for RAM availability | Check `C:\Users\<user>\.wslconfig` |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `scripts/env_report.py` | Automated environment report (OS, GPU, CUDA, vLLM, PyTorch, driver, disk, RAM) | New |
| `scripts/parse_startup_log.py` | Parse vLLM startup log to extract: weight memory, KV cache memory, KV blocks, max concurrency | New |
| `configs/serve/smoke_1_7b.yaml` | vLLM config for Qwen3-1.7B FP16 smoke test | New |
| `configs/serve/smoke_4b_q.yaml` | vLLM config for pre-quantized Qwen3-4B W4A16 | New |
| `configs/serve/b2.yaml` | vLLM config for experiment B2 (1.7B FP16 defaults) | New |
| `scripts/smoke_test.py` | Send N requests via OpenAI client, report success/failure counts | New |
| `docs/environment.md` | Filled with real version info | Modified |
| `docs/compatibility.md` | Filled with verified vLLM CLI flags | Modified |
| `docs/changelog.md` | MS1 entry added | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make env-report` | Run `scripts/env_report.py`, print environment summary |
| `make serve CONFIG=configs/serve/smoke_1_7b.yaml` | Start vLLM with specified config |
| `make smoke` | Run `scripts/smoke_test.py` against the running vLLM server |

### CLI — `scripts/env_report.py`

```
python scripts/env_report.py [--out docs/environment.md]
```

Outputs: OS version, kernel, GPU name/VRAM, driver version, CUDA version, vLLM version, PyTorch version, Python version, available disk, system RAM, WSL2 memory config.

### CLI — `scripts/parse_startup_log.py`

```
python scripts/parse_startup_log.py --log <path_or_stdin> [--out <json_path>]
```

Outputs JSON:
```json
{
  "model": "Qwen/Qwen3-1.7B",
  "dtype": "float16",
  "weight_memory_gb": 3.4,
  "kv_cache_memory_gb": 2.8,
  "kv_blocks": 1200,
  "max_model_len": 4096,
  "gpu_memory_utilization": 0.85,
  "attention_backend": "XFORMERS",
  "max_concurrency": 8
}
```

### CLI — `scripts/smoke_test.py`

```
python scripts/smoke_test.py --url http://localhost:8000 --model <model_name> --num-requests 100 [--seed 42] [--out <json_path>]
```

### vLLM Serve Config Schema (`configs/serve/*.yaml`)

```yaml
# configs/serve/smoke_1_7b.yaml
model: "Qwen/Qwen3-1.7B"
dtype: "half"
max-model-len: 4096
gpu-memory-utilization: 0.85
# chat_template_kwargs:
#   enable_thinking: false
```

---

## 5. Step-by-Step Tasks

### Step 1: Verify GPU and WSL2 environment (~30 min)
- [ ] Update Windows NVIDIA driver if needed
- [ ] Inside WSL2, run `nvidia-smi` — confirm RTX 2060 Super is visible with 8 GB VRAM
- [ ] Check `.wslconfig` memory setting
- [ ] Verify Python 3.12 is available in WSL2
- [ ] Confirm monitor is on iGPU (no VRAM used by display)
- **Test**: `nvidia-smi` shows RTX 2060 Super with ~8 GB total memory

### Step 2: Install vLLM and record versions (~30 min)
- [ ] `uv sync --group serve` (or pip install vllm in the serve venv)
- [ ] Record exact versions: `python -c "import vllm; print(vllm.__version__)"`
- [ ] Record PyTorch: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
- [ ] Record CUDA: `python -c "import torch; print(torch.version.cuda)"`
- [ ] Run `vllm serve --help` and save output for compatibility verification
- **Test**: `python -c "import vllm"` succeeds without error

### Step 3: Create `scripts/env_report.py` (~30 min)
- [ ] Collect all environment info programmatically
- [ ] Output formatted markdown to stdout and optionally to `--out` file
- [ ] Run it and save to `docs/environment.md`
- **Test**: `python scripts/env_report.py` outputs valid markdown with all fields filled

### Step 4: First model serve — Qwen3-1.7B FP16 (~45 min)
- [ ] Create `configs/serve/smoke_1_7b.yaml` with defaults from Section 0.2
- [ ] Start: `vllm serve Qwen/Qwen3-1.7B --config configs/serve/smoke_1_7b.yaml`
- [ ] Capture startup log to a file
- [ ] Test with curl:
  ```bash
  curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"Qwen/Qwen3-1.7B","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":50}'
  ```
- [ ] Test with OpenAI Python client
- **Test**: Model responds with valid JSON; no errors in server log

### Step 5: Create `scripts/parse_startup_log.py` (~30 min)
- [ ] Parse vLLM startup log for: weight memory, KV cache size, KV blocks, max concurrency, attention backend
- [ ] Output structured JSON
- [ ] Compare parsed KV cache with formula: `2 × layers × KV_heads × head_dim × dtype_bytes`
  - Qwen3-1.7B: 2 × 28 × 8 × 128 × 2 = 114,688 bytes = 112 KiB per token
- [ ] Document the formula vs. actual comparison in the startup log parse output
- **Test**: `python scripts/parse_startup_log.py --log startup.log` produces valid JSON with all fields

### Step 6: Create `scripts/smoke_test.py` and run 100 requests (~30 min)
- [ ] Implement OpenAI client-based smoke test with configurable request count
- [ ] Track success/failure/error counts
- [ ] Measure basic TTFT for sanity
- [ ] Run: `python scripts/smoke_test.py --url http://localhost:8000 --model Qwen/Qwen3-1.7B --num-requests 100 --seed 42`
- **Test**: 100/100 requests succeed with 0 errors

### Step 7: Serve pre-quantized Qwen3-4B W4A16 (~30 min)
- [ ] Find a suitable pre-quantized Qwen3-4B W4A16 checkpoint on Hugging Face
- [ ] Create `configs/serve/smoke_4b_q.yaml`
- [ ] Start vLLM with the quantized checkpoint
- [ ] Parse the startup log (KV cache, weight memory — should be ~2.5–3 GB)
- [ ] Send 5 test requests
- **Test**: 5/5 requests succeed; startup log shows significantly less weight memory than FP16

### Step 8: Create B2 config and verify (~15 min)
- [ ] Create `configs/serve/b2.yaml` (Qwen3-1.7B FP16, vLLM defaults from Section 0.2)
- [ ] Verify it loads correctly: `vllm serve --config configs/serve/b2.yaml`
- **Test**: Server starts and responds to requests

### Step 9: Fill documentation and verify flags (~30 min)
- [ ] Fill `docs/environment.md` with real data from env_report
- [ ] Fill `docs/compatibility.md` by cross-checking vLLM flags from `--help` against the plan:
  - `--dtype`, `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs`
  - prefix caching flags, chunked prefill flags, CUDA graph flags
  - `--cpu-offload-gb`, structured output / guided decoding flags
- [ ] Record which flags exist, which have changed names, which are missing
- [ ] Update `docs/changelog.md` with MS1 entry
- **Test**: `docs/compatibility.md` has at least 10 verified flag entries

### Step 10: Final acceptance and commit (~15 min)
- [ ] Run `make check` — passes
- [ ] Run `make smoke` — 100 requests pass
- [ ] Verify docs are complete
- [ ] Commit: `git commit -m "MS1: environment setup, smoke serving, startup-log parser"`
- **Test**: All acceptance checks pass

---

## 6. Key Commands and Expected Output

```bash
# GPU check
nvidia-smi
# Expected: RTX 2060 Super | 8192MiB

# Install vLLM
uv sync --group serve
# Expected: Dependencies installed successfully

# Serve 1.7B
vllm serve Qwen/Qwen3-1.7B --dtype half --max-model-len 4096 --gpu-memory-utilization 0.85
# Expected: Server starts, reports KV cache allocation, listening on port 8000

# Smoke test
python scripts/smoke_test.py --num-requests 100 --model Qwen/Qwen3-1.7B
# Expected: 100/100 succeeded, 0 errors

# 4B quantized test
vllm serve <pre-quantized-4B-checkpoint> --dtype half --max-model-len 4096 --gpu-memory-utilization 0.85
python scripts/smoke_test.py --num-requests 5 --model <model-name>
# Expected: 5/5 succeeded
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| vLLM doesn't install cleanly on this CUDA/driver combo | Try Docker image `vllm/vllm-openai` as fallback |
| Qwen3-1.7B doesn't fit with 0.85 utilization | Lower to 0.80, reduce `max-model-len` to 2048 |
| No pre-quantized Qwen3-4B W4A16 on HF | Search for alternatives (Qwen2.5-4B, or Qwen3-4B-AWQ); document the choice |
| Attention backend selection on Turing | Document which backend vLLM auto-selects; don't force FlashAttention |
| WSL2 networking issues | Bind to `0.0.0.0`, test from inside WSL first |
| Startup log format differs from expected | Make parser robust with regex patterns; test against actual output |

---

## 8. Explicitly Out of Scope

- Running benchmarks (that's MS3/MS4)
- Creating synthetic data or scorer (that's MS2)
- Quantizing models yourself (that's MS5)
- Docker compose setup (that's MS6)
- Cross-hardware comparisons
- Optimizing any vLLM settings beyond defaults
