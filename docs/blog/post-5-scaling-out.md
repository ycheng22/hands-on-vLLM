# Scaling out: what more hardware buys

*One 8 GB GPU, Real Traffic — part 5 of 5 · skeleton, waiting for C1/C3*

**Status:** C1 and C3 are not run yet. They need Kaggle T4s: [notebooks/kaggle_c1_c3_q0.ipynb](../../notebooks/kaggle_c1_c3_q0.ipynb). Every `TBD` stays until a stored run fills it.

## Question
How do 16 GB (one T4) and two GPUs (2× T4, tensor parallel) change the capacity from Part 4?

| Setup | KV pool | Max rate at SLO | run_ids |
|---|---|---|---|
| RTX 2060 Super 8 GB | 20,304 tok | 0.42 req/s (2-min Poisson) · 0.35 steady | `L1-*`, G1 |
| Kaggle T4 16 GB | TBD | TBD | C1 |
| Kaggle 2× T4, TP=2 | TBD | TBD | C3 |

## What to look for
- **Memory vs compute.** A T4 has twice the memory but *less* memory bandwidth than the 2060 Super (spec: 320 vs 448 GB/s). Expect a bigger KV pool and per-token decode that is no faster, likely slower. Part 4 showed the limit was per-token latency under bursts, not KV.
- **Tensor parallel cost.** TP=2 splits every layer across two GPUs and all-reduces activations over PCIe each step.

```mermaid
flowchart LR
    X["Activations"] --> A["GPU 0: half the heads / columns"]
    X --> B["GPU 1: other half"]
    A --> R["all-reduce over PCIe"]
    B --> R
    R --> N["next layer"]
```

## Closing (draft)
Lessons that transfer to any GPU:
1. KV memory is the budget; price every feature in KV tokens.
2. Goodput at an SLO, measured with realistic bursts, is the only capacity number worth quoting.
3. Gate latency and accuracy together, against a committed baseline.
