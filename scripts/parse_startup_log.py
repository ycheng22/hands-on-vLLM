"""Parse vLLM server startup logs to extract memory, model, and KV cache metrics.

Extracts:
- Model name and dtype
- Weights memory (GB)
- KV cache memory (GB) and GPU KV block count
- Context window (max_model_len) and GPU memory utilization
- Max concurrency for full context
- Attention backend detected
- Theoretical KV cache size per token vs. actual allocation
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def compute_theoretical_kv_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Compute theoretical KV cache bytes per token: 2 * layers * kv_heads * head_dim * dtype_bytes."""
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


# Known model architectures for KV cache theoretical formula
MODEL_ARCH_SPECS: dict[str, dict[str, int]] = {
    # Qwen3-1.7B / Qwen2.5-1.5B class (28 layers, 8 KV heads, head_dim 128)
    "1.7b": {"num_layers": 28, "num_kv_heads": 8, "head_dim": 128, "dtype_bytes": 2},
    "1.5b": {"num_layers": 28, "num_kv_heads": 8, "head_dim": 128, "dtype_bytes": 2},
    # Qwen3-4B / Qwen2.5-3B class (36 layers, 8 KV heads, head_dim 128)
    "4b": {"num_layers": 36, "num_kv_heads": 8, "head_dim": 128, "dtype_bytes": 2},
    "3b": {"num_layers": 36, "num_kv_heads": 8, "head_dim": 128, "dtype_bytes": 2},
    # Qwen2.5-7B (28 layers, 4 KV heads, head_dim 128)
    "7b": {"num_layers": 28, "num_kv_heads": 4, "head_dim": 128, "dtype_bytes": 2},
}


def parse_vllm_startup_log(log_text: str) -> dict[str, Any]:
    """Parse vLLM startup log string into a structured dictionary."""
    metrics: dict[str, Any] = {
        "model": None,
        "dtype": None,
        "weight_memory_gb": None,
        "kv_cache_memory_gb": None,
        "kv_blocks": None,
        "block_size": 16,
        "max_model_len": None,
        "gpu_memory_utilization": None,
        "attention_backend": None,
        "max_concurrency": None,
        "theoretical_kv_bytes_per_token": None,
        "theoretical_kv_kib_per_token": None,
    }

    # Model name
    model_match = re.search(
        r"(?:Model:\s*['\"]?|model\s*['\"]?:\s*['\"]?|Loading model weights from\s*['\"]?)([\w\-./]+)",
        log_text,
        re.IGNORECASE,
    )
    if model_match:
        metrics["model"] = model_match.group(1).rstrip("'\"")

    # Dtype
    dtype_match = re.search(r"dtype=([\w\.]+)|'dtype':\s*'([\w\.]+)'", log_text)
    if dtype_match:
        metrics["dtype"] = dtype_match.group(1) or dtype_match.group(2)

    # Max model len
    len_match = re.search(
        r"(?:max_model_len['\"]?\s*[:=]\s*(\d+)|Using max model len\s+(\d+)|max_seq_len[=\s:]+(\d+))",
        log_text,
    )
    if len_match:
        for g in len_match.groups():
            if g is not None:
                metrics["max_model_len"] = int(g)
                break

    # GPU memory utilization
    util_match = re.search(
        r"(?:gpu_memory_utilization['\"]?\s*[:=]\s*([0-9.]+)|Desired GPU memory utilization is\s*\(([0-9.]+))",
        log_text,
    )
    if util_match:
        for g in util_match.groups():
            if g is not None:
                metrics["gpu_memory_utilization"] = float(g)
                break

    # Weight memory
    # Matches patterns like "Model loading took 3.42 GB" or "weights_memory=3.40GB" or "Model loading took 3420 MB"
    weight_match = re.search(
        r"(?:weights_memory[=:]\s*([0-9.]+)\s*GB|Model loading took ([0-9.]+)\s*Gi?B|Loading model weights took ([0-9.]+)\s*GB|Loading model weights took ([0-9.]+)\s*GiB)",
        log_text,
        re.IGNORECASE,
    )
    if weight_match:
        for g in weight_match.groups():
            if g is not None:
                metrics["weight_memory_gb"] = round(float(g), 2)
                break

    # Block size
    block_size_match = re.search(r"block_size[=\s:]+(\d+)", log_text)
    if block_size_match:
        metrics["block_size"] = int(block_size_match.group(1))

    # KV Blocks and tokens
    # Matches "# GPU blocks: 1200", "GPU blocks: (\d+)", or "GPU KV cache size: 26,256 tokens"
    blocks_match = re.search(
        r"#\s*GPU blocks:\s*(\d+)|gpu_blocks[=:\s]+(\d+)|GPU KV cache size:\s*([0-9,]+)\s*tokens",
        log_text,
    )
    if blocks_match:
        if blocks_match.group(1):
            metrics["kv_blocks"] = int(blocks_match.group(1))
        elif blocks_match.group(2):
            metrics["kv_blocks"] = int(blocks_match.group(2))
        elif blocks_match.group(3):
            toks = int(blocks_match.group(3).replace(",", ""))
            metrics["kv_tokens"] = toks
            bs = metrics.get("block_size") or 16
            metrics["kv_blocks"] = toks // bs

    # KV Cache memory
    # Matches "kv_cache_memory=2.80GB" or "Available KV cache memory: 2.80 GB"
    kv_match = re.search(
        r"(?:kv_cache_memory[=:]\s*([0-9.]+)\s*GB|Available KV cache memory:\s*([0-9.]+)\s*Gi?B|KV cache space:\s*([0-9.]+)\s*Gi?B)",
        log_text,
        re.IGNORECASE,
    )
    if kv_match:
        for g in kv_match.groups():
            if g is not None:
                metrics["kv_cache_memory_gb"] = round(float(g), 2)
                break

    # Max concurrency
    # Matches "Maximum concurrency for 4,096 tokens per request: 8.5x"
    conc_match = re.search(
        r"Maximum concurrency for [\d,]+ tokens per request:\s*([0-9.]+)\s*x?",
        log_text,
        re.IGNORECASE,
    )
    if conc_match:
        metrics["max_concurrency"] = round(float(conc_match.group(1)), 2)
    elif metrics.get("kv_blocks") and metrics.get("max_model_len"):
        # Calculated concurrency: (kv_blocks * block_size) / max_model_len
        bs = metrics.get("block_size") or 16
        metrics["max_concurrency"] = round(
            (metrics["kv_blocks"] * bs) / metrics["max_model_len"], 2
        )

    # Attention backend
    # Matches "Using TRITON_ATTN attention backend", "Using FlashAttention-2 backend", etc.
    backend_match = re.search(
        r"Using\s+([\w\-]+)(?:\s+attention)?\s+backend|attention_backend[=:\s]+([\w\-]+)",
        log_text,
        re.IGNORECASE,
    )
    if backend_match:
        metrics["attention_backend"] = (backend_match.group(1) or backend_match.group(2)).upper()

    # Compute theoretical KV cache if model name matches known specs
    if metrics["model"]:
        model_lower = metrics["model"].lower()
        for key, spec in MODEL_ARCH_SPECS.items():
            if key in model_lower:
                bytes_per_tok = compute_theoretical_kv_bytes(
                    num_layers=spec["num_layers"],
                    num_kv_heads=spec["num_kv_heads"],
                    head_dim=spec["head_dim"],
                    dtype_bytes=spec["dtype_bytes"],
                )
                metrics["theoretical_kv_bytes_per_token"] = bytes_per_tok
                metrics["theoretical_kv_kib_per_token"] = round(bytes_per_tok / 1024, 2)
                break

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM Startup Log Memory Parser")
    parser.add_argument(
        "--log", type=str, default=None, help="Path to vLLM startup log file (or reads stdin)"
    )
    parser.add_argument("--out", type=str, default=None, help="Output path for JSON result")
    args = parser.parse_args()

    if args.log:
        log_path = Path(args.log)
        if not log_path.exists():
            print(f"Error: log file not found: {log_path}", file=sys.stderr)
            sys.exit(1)
        log_text = log_path.read_text(encoding="utf-8")
    else:
        log_text = sys.stdin.read()

    result = parse_vllm_startup_log(log_text)
    output_json = json.dumps(result, indent=2)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json, encoding="utf-8")
        print(f"Parsed startup metrics saved to: {out_path}")
    else:
        print(output_json)


if __name__ == "__main__":
    main()
