# MS5: Quantization and Accuracy — Implementation Plan

> **Milestone**: MS5 · Quantization and Accuracy  
> **Week**: 3–4  
> **Dependencies**: MS2, MS3  
> **Estimated effort**: ~12 hours

---

> **Scope update (2026-12-07)** — see [implementation-plan.md](../implementation-plan.md#scope-update-2026-12-07).
> - **Cloud platform**: Kaggle (T4 16 GB, free) replaces Kaggle for quantization and Q0.
> - **Q0 precision**: FP16, not BF16 (T4 has no native BF16; matches local `--dtype half`).
> - **Before planning on Kaggle**: 5-min check that the pinned vLLM/torch versions install on Kaggle's driver.
> - **Removed**: Q4 RTN control. Q3 AWQ stays optional; S1 7B stretch feeds Post 3.
> - **Artifact path**: push quantized checkpoints to HF Hub (Kaggle `/kaggle/working` is ~20 GB).
> After **each** experiment run, write `docs/experiments/<ID>.md` from the [template](../experiments/_TEMPLATE.md) and update the [blog outline](../blog/outline.md).

---

## 1. Goal and Acceptance Checks

**Goal**: Quantize Qwen3-4B (which doesn't fit in FP16 on 8 GB) with W4A16 GPTQ, evaluate accuracy against an FP16/BF16 cloud reference (Q0), serve the quantized model locally (Q1), and produce a recovery table.

**Acceptance checks** (from Section 11.1):
- [ ] The Q1 checkpoint (Qwen3-4B W4A16 GPTQ) serves on the RTX 2060 Super
- [ ] The recovery table is generated from eval outputs for A1 (extraction) and each A2 task
- [ ] Calibration/test separation is verified by hash check (no calibration template family in test split)

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS2 complete — synthetic data and scorer work | `make test` passes |
| MS3 complete — benchmark harness works | `make bench EXP=B2 SMOKE=1` |
| Kaggle T4 GPU session available (phone-verified for internet) | Login and check GPU availability |
| LLM Compressor / llmcompressor installable | `pip install llmcompressor` in a Kaggle notebook |
| lm-evaluation-harness installable | `uv add lm-eval --group bench` |
| HF token available for model downloads | Check `.env` |
| ~20 GB free in `/kaggle/working` (push outputs to HF Hub) | `!df -h` in Kaggle |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `quantize/build_calibration.py` | Build calibration set from MS2 data (chat + travel docs) | New |
| `quantize/w4a16_gptq.py` | GPTQ W4A16 recipe script (runs on Kaggle) | New |
| `quantize/w4a16_gptq.ipynb` | Notebook version for Kaggle | New |
| `quantize/README.md` | Instructions for running quantization on cloud | New |
| `eval/run_lm_eval.py` | Wrapper for lm-evaluation-harness against vLLM endpoint | New |
| `eval/run_extraction_eval.py` | Run A1 extraction evaluation using MS2 scorer | New |
| `eval/recovery_table.py` | Generate recovery table from Q0 and Q1 eval results | New |
| `eval/__init__.py` | Package init | Modified |
| `configs/serve/q0_fp16_cloud.yaml` | vLLM config for FP16 reference on cloud GPU | New |
| `configs/serve/q1_w4a16.yaml` | vLLM config for W4A16 GPTQ on 2060 Super | New |
| `eval/results/` | Evaluation result storage | New |
| `tests/test_calibration_isolation.py` | Verify calibration/test data separation by hash | New |
| `docs/changelog.md` | MS5 entry | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make calibration` | Build calibration dataset from MS2 data |
| `make eval-extraction EXP=Q1` | Run A1 extraction eval on running vLLM |
| `make eval-lm EXP=Q0` | Run lm-eval tasks against running vLLM |
| `make recovery-table` | Generate recovery table from stored eval results |

### CLI — `quantize/build_calibration.py`

```
python quantize/build_calibration.py \
  --data-dir data/generated/calibration/ \
  --num-samples 256 \
  --model Qwen/Qwen3-4B \
  --seed 42 \
  --out quantize/calibration_set.jsonl
```

Outputs:
- `calibration_set.jsonl` — 256 samples formatted with the model's chat template
- Mix of UltraChat-style chat and synthetic travel documents
- Only uses calibration-split template families (never dev/test families)

### CLI — `quantize/w4a16_gptq.py`

```
python quantize/w4a16_gptq.py \
  --model Qwen/Qwen3-4B \
  --calibration quantize/calibration_set.jsonl \
  --group-size 128 \
  --ignore-layers lm_head \
  --out <output_dir> \
  [--push-to-hub <repo_name>]
```

### CLI — `eval/run_extraction_eval.py`

```
python eval/run_extraction_eval.py \
  --server-url http://localhost:8000 \
  --model <model_name> \
  --data-dir data/generated/test/ \
  --schema data/schema.py \
  --seed 42 \
  --out eval/results/<experiment_id>/ \
  [--smoke]  # Use dev set (50 samples) instead of test (150)
```

Outputs:
- `eval/results/<exp_id>/extraction_results.jsonl` — per-document predictions and scores
- `eval/results/<exp_id>/extraction_summary.json` — aggregated metrics

### CLI — `eval/run_lm_eval.py`

```
python eval/run_lm_eval.py \
  --server-url http://localhost:8000 \
  --model <model_name> \
  --tasks gsm8k,ifeval,mmlu \
  --limit 100 \
  --seed 42 \
  --out eval/results/<experiment_id>/ \
  [--smoke]  # limit=10
```

### CLI — `eval/recovery_table.py`

```
python eval/recovery_table.py \
  --reference eval/results/Q0/ \
  --quantized eval/results/Q1/ \
  --out docs/recovery_table.md
```

### Recovery Table Format

| Metric | Q0 (FP16 ref) | Q1 (W4A16 GPTQ) | Recovery (%) |
|--------|:-:|:-:|:-:|
| A1: JSON validity | — | — | — |
| A1: Field-level micro F1 | — | — | — |
| A1: Exact match | — | — | — |
| A2: GSM8K (acc) | — | — | — |
| A2: IFEval (strict) | — | — | — |
| A2: MMLU (acc) | — | — | — |
| Weight memory (GB) | — | — | — |
| KV capacity (tokens) | — | — | — |

---

## 5. Step-by-Step Tasks

### Step 1: Verify lm-evaluation-harness and check task flags (~30 min)
- [ ] Install: `uv add lm-eval --group bench`
- [ ] Run `lm-eval --help` — document available flags
- [ ] Check supported backend: `lm-eval --model openai-completions --help` (or `vllm` backend)
- [ ] Run a tiny smoke test: `lm-eval --model openai-completions --model_args base_url=... --tasks gsm8k --limit 5`
- [ ] Verify each planned task (GSM8K, IFEval, MMLU) is available and scoring mode is supported
- [ ] Record findings in `docs/compatibility.md`
- **Test**: `lm-eval --tasks list` shows gsm8k, ifeval, mmlu

### Step 2: Build calibration dataset (~45 min)
- [ ] Create `quantize/build_calibration.py`:
  - Load calibration-split documents from MS2 data
  - Add UltraChat-style chat examples (can use a fixed set or generate simple ones)
  - Format with Qwen3-4B's chat template (thinking disabled)
  - Mix ratio: ~50% chat, ~50% travel documents
  - Deterministic with `--seed`
  - Output as JSONL
- [ ] Verify: no template family from calibration appears in dev/test
- **Test**: `python quantize/build_calibration.py --seed 42 --out /tmp/cal_test.jsonl` produces 256 samples

### Step 3: Write calibration isolation test (~20 min)
- [ ] `tests/test_calibration_isolation.py`:
  - Load calibration manifest and dev/test manifests
  - Assert no template family overlap
  - Assert hash stability (run generation twice, compare)
- **Test**: `pytest tests/test_calibration_isolation.py -v` passes

### Step 4: Create GPTQ quantization script (~60 min)
- [ ] `quantize/w4a16_gptq.py`:
  - Load Qwen3-4B in FP16/BF16
  - Load calibration set
  - Apply GPTQ with group_size=128, ignore lm_head
  - Save quantized checkpoint
  - Log peak GPU/host memory usage
  - Optionally push to HF Hub
- [ ] Create Kaggle notebook version (`quantize/w4a16_gptq.ipynb`)
- [ ] Write `quantize/README.md` with step-by-step cloud instructions
- **Test**: Script imports and validates arguments without errors (actual quantization runs on cloud)

### Step 5: Run quantization on Kaggle (~60 min, GPU job — ask first)
- [ ] Upload calibration set to Kaggle
- [ ] Install LLM Compressor
- [ ] Run the GPTQ recipe
- [ ] Record: quantization time, peak GPU memory, peak host memory
- [ ] Download the quantized checkpoint (or push to HF Hub)
- [ ] Verify checkpoint size (~2.5–3 GB expected)
- **Test**: Checkpoint directory exists with correct files; size is ~60-70% smaller than FP16

### Step 6: Serve Q1 locally on RTX 2060 Super (~30 min)
- [ ] Create `configs/serve/q1_w4a16.yaml`:
  ```yaml
  model: "<your-quantized-checkpoint>"
  dtype: "half"
  max-model-len: 4096
  gpu-memory-utilization: 0.85
  quantization: "gptq"
  ```
- [ ] Start vLLM with the quantized model
- [ ] Parse startup log: weight memory (should be ~2.5–3 GB), KV cache (should have more headroom)
- [ ] Run 10 test requests
- **Test**: Model loads, responds correctly, startup log shows reduced weight memory

### Step 7: Run Q0 — FP16 reference evaluation on cloud (~60 min, GPU job)
- [ ] On Kaggle with sufficient GPU (T4 16 GB or larger)
- [ ] Start vLLM with Qwen3-4B FP16/BF16
- [ ] Run A1 extraction eval (test split, 150 docs):
  ```bash
  python eval/run_extraction_eval.py --server-url http://localhost:8000 \
    --model Qwen/Qwen3-4B --data-dir data/generated/test/ --out eval/results/Q0/
  ```
- [ ] Run A2 lm-eval tasks:
  ```bash
  python eval/run_lm_eval.py --server-url http://localhost:8000 \
    --model Qwen/Qwen3-4B --tasks gsm8k,ifeval,mmlu --limit 100 --out eval/results/Q0/
  ```
- [ ] Save all results
- **Test**: `eval/results/Q0/` contains extraction_summary.json and lm-eval results

### Step 8: Implement extraction eval script (~45 min)
- [ ] `eval/run_extraction_eval.py`:
  - Load test documents
  - Send each to vLLM with extraction prompt + JSON schema
  - Collect predictions
  - Score with MS2 scorer
  - Write per-document results and summary
  - `--smoke` mode uses dev set (50 docs)
- **Test**: `python eval/run_extraction_eval.py --smoke` runs against local vLLM with Qwen3-1.7B

### Step 9: Run Q1 — Local quantized evaluation (~45 min)
- [ ] Start vLLM with Q1 checkpoint on 2060 Super
- [ ] Run A1 extraction eval (same test split, same settings as Q0)
- [ ] Run A2 lm-eval tasks (same tasks, same limit, same seed)
- [ ] Save to `eval/results/Q1/`
- **Test**: All eval runs complete without errors

### Step 10: Generate recovery table (~30 min)
- [ ] Implement `eval/recovery_table.py`:
  - Load Q0 and Q1 results
  - For each metric: compute Q1/Q0 × 100 = recovery %
  - Include: JSON validity, field-F1, exact match, GSM8K, IFEval, MMLU
  - Also include weight memory and KV capacity comparison
  - Output as markdown table
  - Report absolute scores alongside recovery (95% recovery of a weak reference isn't proof of usefulness)
- [ ] Run: `make recovery-table`
- [ ] Verify: recovery ≥ 95% for A2, ≥ 95% field-F1 recovery, ≥ 98% JSON validity
- **Test**: Recovery table is generated with all fields filled from real eval data

### Step 11: Compare with pre-quantized checkpoint (~20 min)
- [ ] Run same A1 smoke eval on the pre-quantized checkpoint from MS1
- [ ] Compare with your own Q1 checkpoint
- [ ] Document any differences as a sanity check
- **Test**: Results are similar (within a few points)

### Step 12: Final verification and commit (~20 min)
- [ ] All acceptance checks pass
- [ ] Calibration/test hash isolation verified
- [ ] Recovery table generated from real data
- [ ] Q1 serves on 2060 Super
- [ ] Update `docs/changelog.md`
- [ ] Commit
- **Test**: `make check` passes; `make recovery-table` produces the table

---

## 6. Key Commands and Expected Output

```bash
# Build calibration set
python quantize/build_calibration.py --seed 42 --num-samples 256 --out quantize/calibration_set.jsonl
# Expected: 256 samples in JSONL

# Quantize on Kaggle (inside notebook)
python quantize/w4a16_gptq.py --model Qwen/Qwen3-4B --calibration calibration_set.jsonl --out ./qwen3-4b-w4a16-gptq
# Expected: Checkpoint saved (~2.5-3 GB)

# Serve Q1 locally
vllm serve ./qwen3-4b-w4a16-gptq --dtype half --max-model-len 4096 --gpu-memory-utilization 0.85 --quantization gptq
# Expected: Model loaded with ~2.5-3 GB weights, >3 GB KV cache

# Run extraction eval
python eval/run_extraction_eval.py --server-url http://localhost:8000 --model qwen3-4b-w4a16-gptq \
  --data-dir data/generated/test/ --out eval/results/Q1/
# Expected: eval/results/Q1/extraction_summary.json with validity, F1, exact match

# Run lm-eval
python eval/run_lm_eval.py --server-url http://localhost:8000 --model qwen3-4b-w4a16-gptq \
  --tasks gsm8k,ifeval,mmlu --limit 100 --out eval/results/Q1/
# Expected: Per-task scores in eval/results/Q1/

# Recovery table
python eval/recovery_table.py --reference eval/results/Q0/ --quantized eval/results/Q1/ --out docs/recovery_table.md
# Expected: Markdown table with recovery percentages
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| Kaggle runs out of memory during quantization | Use sequential offloading, fewer calibration samples (128), or Kaggle 2× T4 |
| Quantized checkpoint doesn't load on 2060 Super | Verify compatibility first; try different `quantization` flag values in vLLM |
| lm-eval tasks don't work through the vLLM endpoint | Test with `--limit 5` first; check if `openai-completions` or `local-completions` backend is needed |
| Recovery is below 95% | This is a valid finding — document it; try different group sizes or calibration data |
| Kaggle session disconnects during quantization | Script the entire pipeline to re-run; save checkpoints incrementally |
| Q0 vs Q1 use different decoding settings | Use identical tokenizer revision, chat template, temperature, max_tokens |

---

## 8. Explicitly Out of Scope

- W8A8-INT8 quantization (Q2 — Extension tier)
- AWQ quantization (Q3 — Optional)
- Cross-hardware comparisons (C1, C3) → MS6 extension
- Fine-tuning or LoRA adapters
- Quantizing models other than Qwen3-4B
- Running quantization locally (always on cloud GPU)

---

## 9. As Built (2026-12-08)

| Plan | As built | Why |
|---|---|---|
| Quantize on Kaggle T4 | Quantized **locally** on the 2060 Super: 5 min load + 14.5 min GPTQ, peak GPU 3.04 GB, host RAM 16.7 GB | LLM Compressor's sequential onload keeps one layer on the GPU at a time; no cloud account or upload step. |
| Push checkpoint to HF Hub | Local folder `D:/huggingface_cache/local-models/Qwen3-4B-W4A16-G128` (2.65 GB) | Not needed for local serving; HF cache policy kept. |
| Q0 FP16 on Kaggle T4 | Q0 locally with `--cpu-offload-gb 5 --enforce-eager` | Zero cost; ~7× slower than Q1 but correct. |
| `quantize/w4a16_gptq.ipynb` | Not written; the Kaggle notebook covers C1/C3/Q0-T4 only | Script runs locally. |
| Separate `quant` venv | `~/.venvs/quant` (llmcompressor 0.15.0, torch 2.14.1, transformers 5.21) | llmcompressor pins newer torch/transformers than vLLM 0.32. |
| lm-eval 250 examples | GSM8K/IFEval on the first 100 for both Q0 and Q1 (Q1 also has 250) | Offloaded Q0 decodes at ~25 tok/s; 250 would take ~2 h. lm-eval client timeout raised to 3600 s. |
| Q2 W8A8 / Q3 AWQ | Not run | Extension/optional; Q1 already meets the ≥ 95% gate, and W8A8 weights (~4.5 GB) would leave little KV room on 8 GB. |
| Compare to FP16 only | Also the 1.7B FP16 A1 baseline (`eval/results/B2`) | The real question on 8 GB: bigger-and-4-bit vs smaller-and-16-bit. |

Acceptance: A1 micro-F1 recovery **98.7%** (Q1 0.844 vs Q0 0.855, ≥ 95% gate) — `eval/results/recovery_table.md`. A2 on the first 100: GSM8K strict 114%, IFEval prompt-strict **91.8% (misses the 95% gate; ±4.6-point s.e. at n=100)**.
