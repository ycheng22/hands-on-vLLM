# vLLM CLI Flag Compatibility Matrix

> **Status**: Verified against vLLM 0.32.0 on NVIDIA GeForce RTX 2060 Super (WSL2 Ubuntu 24.04).

This matrix tracks the compatibility, syntax, and behavior of vLLM command-line flags on the RTX 2060 Super (Turing architecture CC 7.5, 8 GB VRAM).

---

## Verified Flags Log

| Flag | Category | Intended Value | Supported | Turing 8GB Caveats | Verified Date |
|------|----------|----------------|:---------:|--------------------|:-------------:|
| `--gpu-memory-utilization` | Memory | `0.70 / 0.80 / 0.85 / 0.90` | **Yes** | 0.85 safe on 2060 Super; 0.90 risks OOM with CUDA graphs | 2026-10-28 |
| `--max-model-len` | Memory / Context | `2048 / 4096 / 8192` | **Yes** | 4096 is baseline; 8192 limits KV cache concurrency on 8GB | 2026-10-28 |
| `--max-num-seqs` | Concurrency | `4 / 8 / 16 / 32` | **Yes** | Concurrency limit to prevent preemptions under burst traffic | 2026-10-28 |
| `--enable-prefix-caching` | Cache | `true / false` | **Yes** | Slight hash table memory overhead; high speedup for shared prefixes | 2026-10-28 |
| `--enable-chunked-prefill` | Scheduling | `true / false` | **Yes** | **Default on in V1.** `--no-enable-chunked-prefill` requires `max-num-batched-tokens ≥ max-model-len` | 2026-12-07 |
| `--max-num-batched-tokens` | Scheduling | `512 / 1024 / 2048` | **Yes** | Tuning knob alongside chunked prefill for batch scheduling | 2026-10-28 |
| `--enforce-eager` | CUDA Graphs | `true / false` | **Yes** | Eager mode frees ~1-1.5 GB VRAM for KV cache at cost of latency | 2026-10-28 |
| `--cpu-offload-gb` | Offload | `0 / 2 / 4` | **Yes** | PCIe 3.0 x16 bandwidth bottleneck severely limits offload throughput | 2026-10-28 |
| `--kv-cache-dtype` | KV Cache | `auto / fp8` | **Yes** | FP8 KV cache requires compatible GPU; Turing CC 7.5 uses auto/fp16 | 2026-10-28 |
| `--dtype` | Model Precision | `half / float16 / auto` | **Yes** | FP16 is native precision for Turing tensor cores; BF16 is emulated | 2026-10-28 |
| `--quantization` | Quantization | `awq / gptq / compressed-tensors` | **Yes** | W4A16 GPTQ and AWQ supported natively on Turing architecture | 2026-10-28 |
| `--tensor-parallel-size` | Distributed | `1` (local) / `2` (Kaggle 2× T4, C3) | **Yes** | Single GPU locally; TP=2 only on Kaggle | 2026-12-07 |
| `--speculative-config` | Spec decode | `{"method": "ngram", ...}` | **Yes** (arg present) | Run-time behavior on Turing still to verify in E2.7 | 2026-12-07 |
| `--enable-lora` | LoRA | `true` | **Yes** (arg present) | Adapter memory comes out of the KV budget; verify in E2.9 | 2026-12-07 |

---

## GuideLLM 0.8.1 (benchmark driver, MS3)

Installed into `.venv-linux` only (`uv pip install guidellm==0.8.1`); verified 2026-12-08.

| Item | Verified behavior |
|---|---|
| CLI | `guidellm run -c scenario.json --disable-console-interactive` |
| Scenario file | Must be `{"metadata": {...}, "spec": {...}}`; top-level fields are rejected |
| Profiles | `synchronous`, `concurrent` (`streams: [N]`), `constant` / `poisson` (`rate: [r]`) |
| Constraints | `{"kind": "max_requests", "count": N}`, `{"kind": "max_duration", "seconds": S}` (not `max_num`) |
| Synthetic data | `synthetic_text` with `prompt_tokens` / `output_tokens`; sets `max_completion_tokens` + `ignore_eos` |
| File data | `json_file`; column `system` → system message, `prompt` → user message |
| Backend | `openai_http`, `request_format: /v1/chat/completions`, `extras.body` merged into every request; `max_tokens` caps without `ignore_eos` |
| Report | Per-request stats in `benchmarks[0].requests.{successful,errored,incomplete}`, incl. generated `output` text |
| Mock server | `guidellm mock-server --port 8100 --model ...` works; **`--processor` crashes** (NotImplementedError). No `/metrics`. |
| Poisson rate | **Offered ~1.5–1.7× the nominal rate** in 2-minute runs (0.25 → 0.43, 1.0 → 1.54 req/s incl. in-flight; `L1-W1-poisson*-r1`). Draws use a fixed `random_seed` (42). L1 plots the *measured* arrival rate. |
| `requests_total` | Counts finished requests only; in-flight ones at the cutoff are `incomplete`. Arrivals = total + incomplete. |

---

## Key Configuration Findings for RTX 2060 Super (8GB)

1. **Precision**: Turing Tensor Cores (CC 7.5) natively support FP16 and INT8/INT4 (via GPTQ/AWQ). BF16 is not supported in hardware and falls back to software emulation or fails. Serving must use `--dtype half` or `--dtype float16`.
2. **Memory Utilization**: Setting `--gpu-memory-utilization 0.85` reserves ~6.96 GB VRAM, leaving ~1.2 GB for the Windows display driver and CUDA runtime. This prevents out-of-memory errors.
3. **Context Length**: `--max-model-len 4096` provides a comfortable context window while leaving sufficient KV blocks (approx 1,000–1,200 blocks) to support concurrency 4–8.
4. **CUDA Graphs**: measured in E2.4, `--enforce-eager` frees ~0.33 GiB (+3,088 KV tokens) and saves 14 s of startup, but makes decode ~2.8× slower (ITL p50 10.7 → 29.6 ms; `E2.4-*`). Keep graphs on unless the model does not fit otherwise.
