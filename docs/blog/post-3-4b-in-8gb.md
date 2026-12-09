# Fitting a 4B model into 8 GB

*One 8 GB GPU, Real Traffic — part 3 of 5*

**A 4B model at 4 bits beats a 1.7B model at 16 bits, in less memory. You pay in KV cache, not accuracy.**

The tuned 1.7B model extracts travel documents at micro-F1 0.678. Qwen3-4B should do better, but its FP16 weights take 7.5 GiB, and this card has 6.98 GiB free. Quantization is the way in.

![Q1 quantization](../charts/Q1_quantization.png)

| | 1.7B FP16 | **4B W4A16 (GPTQ)** | 4B FP16 (reference) |
|---|---|---|---|
| Extraction micro-F1 (test, n=150) | 0.678 | **0.844** | 0.855 |
| Recovery vs FP16 4B | — | **98.7%** | 100% |
| Weights on GPU | 3.22 GiB | **2.50 GiB** | 2.49 GiB + 5 GB on CPU |
| KV pool (util 0.85) | 26,912 tok | 20,304 tok ¹ | 28,336 tok |
| Single-stream tok/s | 91.7 | 78.9 | — |
| Chat SLO holds up to | 8 streams | 4 streams | — |

*Sources: `eval/results/{B2,Q1,Q0}`, `B2-*`, `Q1-*` runs. ¹ The same config started with 24,656 tokens in the Part 4 runs and 12,992 in the demo: vLLM's CUDA-graph memory estimate varies by start, so read the startup log every time.*

## Step 1 · A reference you can trust

Recovery needs an FP16 baseline on the same documents. I planned to run it on a Kaggle T4, but ran it on the 2060 instead: `--cpu-offload-gb 5` streams 5 GB of weights from host RAM on every step. It is about 7× slower, which is fine for accuracy and useless for latency. Its F1 is the reference, and its latency is ignored.

## Step 2 · GPTQ on the gaming card

```mermaid
flowchart LR
    C["256 calibration prompts<br/>(travel + chat)"] --> G["GPTQ, layer by layer<br/>(model on CPU, 1 layer on GPU)"]
    M["Qwen3-4B FP16<br/>7.5 GiB"] --> G
    G --> Q["INT4 weights + FP16 scale<br/>per 128 columns"]
    Q --> V["vLLM Marlin kernel<br/>dequantize in registers"]
```

LLM Compressor's `oneshot` with a `GPTQModifier` (W4A16, group 128, `lm_head` kept FP16) ran in **14.5 minutes** on the 2060 itself. Peak GPU was 3.04 GB; host RAM (16.7 GB) was the real limit. GPTQ quantizes each layer's columns in order and pushes each rounding error onto the columns not yet quantized, guided by the calibration activations. Half the calibration set came from the target task (travel documents).

## Step 3 · Why it's barely slower

Decode is memory-bound: each step reads every weight once. Marlin reads 4-bit weights and dequantizes them in registers, so a 4B model at 4 bits reads fewer bytes than a 1.7B model at 16 bits. Single-stream ITL was 12.3 ms vs 10.8 ms for the 2.4× smaller model.

## The real cost: KV cache

Qwen3-4B has 36 layers instead of 28, so each token's KV takes **144 KiB instead of 112**. Weights shrank, but the pool holds 20–25k tokens instead of 27k. The chat SLO now breaks at 8 streams instead of 16.

## The honest part: general skills

On the first 100 prompts of each benchmark (A2, lm-eval):

| | 4B FP16 | 4B W4A16 |
|---|---|---|
| GSM8K strict | 0.57 | 0.65 |
| IFEval prompt-strict | 0.73 | 0.67 (91.8%) |

IFEval misses my 95% recovery gate, so I compared the two models prompt by prompt. 12 of the 100 prompts flipped: Q1 lost 9 and gained 3. Of the 9, three were cut off at the 768-token generation cap before writing the closing quote or the "P.S.". Four were one-token slips: a single comma in 575 words, a capital "I", "Allah" capitalized in an all-lowercase post, "forest" for "forests". Two used a different format convention ("PARAGRAPH ONE" for "PARAGRAPH 1"). None misread an instruction. GSM8K flipped the same amount in the *other* direction (7 lost, 15 gained), and neither direction is statistically significant (McNemar p ≈ 0.15). So 4-bit noise tips near-misses both ways; 100 prompts can't tell a 0-point loss from a 10-point one. On the task I actually serve, recovery is 98.7%.

## Takeaways

1. On a small GPU, **parameters beat precision**: W4A16 4B > FP16 1.7B on the task.
2. Quantization moves the cost from weights to KV: count KV bytes per token before picking a model.
3. Measure recovery on your task *and* on general benchmarks. They can disagree.

**Next:** we have the best model that fits. How much real traffic can it take before the SLO breaks? → *Part 4: From benchmark to service.*

---
*Series:* [1 · Why vLLM?](post-1-why-vllm.md) · [2 · Tuning the engine](post-2-tuning.md) · **3 · 4B in 8 GB** · [4 · From benchmark to service](post-4-service.md) · [5 · Scaling out](post-5-scaling-out.md) · [code and data](../../README.md)
