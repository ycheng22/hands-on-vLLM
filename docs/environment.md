# Environment Details

> **Status**: Verified via `scripts/env_report.py`

This document records the exact hardware and software environment used for the TurboServe-8G benchmark suite.

---

## Hardware Specification

| Component | Specification | Verified Status |
|-----------|---------------|:---------------:|
| **GPU Model** | NVIDIA GeForce RTX 2060 SUPER | [x] Verified |
| **VRAM Total** | 8192 MiB (~8.0 GB) | [x] Verified |
| **CUDA Compute Capability** | 7.5 | [x] Verified |
| **System RAM** | 23.34 GB (Free: 22.69 GB) | [x] Verified |
| **Swap Space** | 6.0 GB | [x] Verified |
| **Available Disk** | 653.89 GB free / 1862.89 GB total | [x] Verified (>50GB) |

---

## Software & Driver Stack

| Software Component | Target Version | Actual Detected Version |
|--------------------|----------------|-------------------------|
| **Operating System** | Ubuntu 24.04 LTS (WSL2) | Ubuntu 24.04.3 LTS (Yes (WSL2)) |
| **Linux Kernel** | 5.15+ / 6.x | 6.6.87.2-microsoft-standard-WSL2 |
| **NVIDIA Driver** | >= 535.x | 616.92 |
| **CUDA Driver Version** | 12.x / 13.x | 13.4 |
| **PyTorch Version** | >= 2.4.0 | 2.13.0+cu130 |
| **PyTorch CUDA Build** | CUDA 12.1+ | 13.0 (CUDA Available: True) |
| **vLLM Engine** | >= 0.8.0 | 0.32.0 |
| **Python** | 3.12.x | 3.12.3 |
| **uv Package Manager** | >= 0.4.0 | uv 0.13.6 (x86_64-unknown-linux-gnu) |

---

## Reproduction Command

To refresh this environment report dynamically:

```bash
uv run python -m scripts.env_report --out docs/environment.md
```
