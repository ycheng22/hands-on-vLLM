# Environment Details

> **Status**: Stub — to be populated dynamically in Milestone MS1 via `scripts/env_report.py`.

This document records the exact hardware and software environment used for the TurboServe-8G benchmark suite.

---

## Hardware Specification

| Component | Specification | Verified in MS1 |
|-----------|---------------|:---------------:|
| **GPU** | NVIDIA GeForce RTX 2060 Super (8 GB GDDR6) | [ ] |
| **CUDA Compute Capability** | 7.5 (Turing) | [ ] |
| **PCIe Interface** | PCIe 3.0 x16 | [ ] |
| **CPU** | Host CPU (WSL2 virtualized) | [ ] |
| **System RAM** | Host RAM allocated to WSL2 (>= 16 GB recommended) | [ ] |
| **Storage** | NVMe SSD | [ ] |

---

## Software & Driver Stack

| Software Component | Target Version | Actual Version (MS1) |
|--------------------|----------------|----------------------|
| **OS** | Ubuntu 24.04 LTS (WSL2) | To be recorded |
| **Kernel** | Linux 5.15+ / 6.x | To be recorded |
| **NVIDIA Driver** | >= 535.x | To be recorded |
| **CUDA Toolkit** | 12.1+ / 12.4 | To be recorded |
| **Python** | 3.12.x | To be recorded |
| **uv** | >= 0.4.0 | To be recorded |
| **PyTorch** | >= 2.4.0 | To be recorded |
| **vLLM** | >= 0.8.0 | To be recorded |

---

## Verification Command

In MS1, run the automated environment probe:

```bash
uv run python -m scripts.env_report --out docs/environment.md
```
