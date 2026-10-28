"""Hugging Face cache configuration and model resolution adhering to repository rule.

Repository Rule:
    DEFAULT_HF_HOME = Path("D:/huggingface_cache")
    HF_HOME = Path(os.environ.get("HF_HOME", str(DEFAULT_HF_HOME)))
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repository default Hugging Face cache location
DEFAULT_HF_HOME = Path("D:/huggingface_cache")

# In Linux / WSL2 environments where D: is mounted at /mnt/d, resolve mount if D:/ is not directly present
if (
    sys.platform != "win32"
    and not DEFAULT_HF_HOME.exists()
    and Path("/mnt/d/huggingface_cache").exists()
):
    DEFAULT_HF_HOME = Path("/mnt/d/huggingface_cache")

HF_HOME = Path(os.environ.get("HF_HOME", str(DEFAULT_HF_HOME)))


def get_hf_home() -> Path:
    """Return the configured HF_HOME path and ensure the environment variable is exported."""
    env_val = os.environ.get("HF_HOME")
    path = Path(env_val) if env_val else HF_HOME
    os.environ.setdefault("HF_HOME", str(path))
    return path


def get_cached_model_path(model_id: str, hf_home: Path | None = None) -> Path | None:
    """Find local snapshot or directory for a model in the HF cache to avoid re-downloading.

    Args:
        model_id: Hugging Face model identifier (e.g. 'Qwen/Qwen3-1.7B' or local path).
        hf_home: Optional cache root override, defaults to HF_HOME.

    Returns:
        Path to the local snapshot directory or model directory if already present, else None.
    """
    path_obj = Path(model_id)
    if path_obj.is_dir() and (path_obj / "config.json").exists():
        return path_obj

    cache_dir = hf_home or HF_HOME
    repo_folder = f"models--{model_id.replace('/', '--')}"

    candidates = [
        cache_dir / "hub" / repo_folder,
        cache_dir / repo_folder,
    ]

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        snapshots_dir = candidate / "snapshots"
        if snapshots_dir.is_dir():
            snapshots = sorted(
                [p for p in snapshots_dir.iterdir() if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for snapshot in snapshots:
                if (
                    (snapshot / "config.json").exists()
                    or any(snapshot.glob("*.bin"))
                    or any(snapshot.glob("*.safetensors"))
                ):
                    return snapshot
        if (candidate / "config.json").exists():
            return candidate

    return None


def is_model_cached(model_id: str, hf_home: Path | None = None) -> bool:
    """Check if model exists locally in the Hugging Face cache."""
    return get_cached_model_path(model_id, hf_home=hf_home) is not None
