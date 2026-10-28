# vLLM CLI Flag Compatibility Matrix

> **Status**: Stub — to be populated during Milestone MS1 verification runs.

This matrix tracks the compatibility and behavior of specific vLLM command-line flags on the RTX 2060 Super (Turing architecture, 8 GB VRAM) under WSL2.

---

## Flag Compatibility Log

| Flag | Category | Intended Value | Supported (Yes/No) | Turing 8GB Caveats | Verified Date |
|------|----------|----------------|:------------------:|--------------------|:-------------:|
| `--gpu-memory-utilization` | Memory | `0.70` / `0.80` / `0.85` / `0.90` | Pending | Default 0.90 may cause OOM with CUDA graphs | Pending |
| `--max-model-len` | Memory / Context | `2048` / `4096` / `8192` | Pending | 8192 limits KV cache on 8GB | Pending |
| `--max-num-seqs` | Concurrency | `4` / `8` / `16` / `32` | Pending | Tuning required to avoid preemptions | Pending |
| `--enable-prefix-caching` | Cache | `true` / `false` | Pending | Requires hash table memory overhead | Pending |
| `--enable-chunked-prefill` | Scheduling | `true` / `false` | Pending | Mitigates ITL spikes in mixed traffic | Pending |
| `--max-num-batched-tokens` | Scheduling | `512` / `1024` / `2048` | Pending | Used alongside chunked prefill | Pending |
| `--enforce-eager` | CUDA Graphs | `true` / `false` | Pending | Eager saves ~1-1.5 GB VRAM at cost of latency | Pending |
| `--cpu-offload-gb` | Offload | `0` / `2` / `4` | Pending | High latency impact over PCIe 3.0 | Pending |
| `--kv-cache-dtype` | Quantization | `auto` / `fp8` | Pending | FP8 KV cache support on Turing CC 7.5 | Pending |

---

## Testing Procedure (MS1)

For each flag, run a minimal smoke invocation:

```bash
uv run python -m scripts.check_flags --smoke
```
