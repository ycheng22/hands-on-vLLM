# Resume bullets (measured)

Every number comes from a stored run. Sources are listed under each bullet.

- **Built an SLO-driven LLM serving benchmark for an 8 GB consumer GPU using vLLM, GuideLLM, Prometheus and FastAPI**, covering 16 experiments on local and free cloud GPUs (Kaggle T4, 2× T4) with every number traceable to a stored run.
- **Raised serving throughput 32×** (14.9 → 478 output tok/s at 16 concurrent streams) by replacing a naive Transformers server with vLLM continuous batching and PagedAttention.
  *Source: `B1-conc16-r1`, `B2-conc16-r*`.*
- **Quantized Qwen3-4B to W4A16 with GPTQ on the 8 GB card itself (14.5 min).** It kept **98.7%** of FP16 extraction F1 (0.844 vs 0.855) using ~3× less weight memory (2.50 GiB vs ~7.5 GiB). It also beat the 1.7B FP16 model (F1 0.678).
  *Source: `eval/results/{Q1,Q0,B2}`, `eval/results/recovery_table.md`.*
- **Measured the capacity envelope at production SLOs.** It reaches 0.42 req/s with p95 TTFT ≤ 339 ms (chat) on every 2-minute Poisson rep. It also showed that 10-minute bursty traffic at 0.36 req/s breaks the SLO, a burst-tolerance limit that average-rate tests miss.
  *Source: `L1-W1-{knee-,}poisson0.25-r*`, `L1-W2-long-poisson0.25-r1`.*
- **Shipped a JSON-schema-constrained `/extract` API**, 100% schema-valid on the first attempt (p95 7.0 s, F1 0.822). Schema decoding alone lifted validity from 74.3% to 100%.
  *Source: `eval/results/extract_service/summary.json`, `E2.5-*`.*
- **Built a CI performance gate** (`make perf-check`) that checks latency, goodput and accuracy against a committed baseline. It caught a one-flag regression (`--enforce-eager`: p95 E2E 4.1 → 12.3 s) that a TTFT-only check would have passed.
  *Source: `bench/baselines/g1.json`, `bench/results/_gate_negative/`.*
- **Quantified vLLM tuning trade-offs in KV-cache tokens:** prefix caching +89% req/s at 75% shared prefix. CUDA graphs cut ITL 2.8× (29.6 → 10.7 ms) and cost 3,088 KV tokens.
  *Source: `E2.2-*`, `E2.4-*`.*
- **Ran tensor-parallel and cross-hardware tests on free Kaggle GPUs** with the same harness and seeded traffic. A 16 GB T4 gave 2.5× the KV pool but failed the extraction SLO at 0.42 req/s, where the 8 GB card passed, because decode was 1.5× slower. TP=2 on 2× T4 halved per-token latency (40.8 → 20.9 ms) and matched the chat capacity of one T4 at 4 bits.
  *Source: `C1-W2-poisson0.25-r*`, `C1-fp16-sync-r1`, `C3-tp2-*`.*
