"""Run folders and result files: manifest.json, summary.json, requests.jsonl.

Layout: bench/results/<hardware>/<date>/<run_id>/ (see docs/plans/ms3-benchmark-harness.md).
The manifest carries everything an experiment note needs to cite the run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import importlib.util
import json
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.hf_config import get_hf_home
from scripts.env_report import get_gpu_info

PACKAGES = ("vllm", "torch", "transformers", "guidellm", "xgrammar")


def make_run_id(exp_id: str, level_label: str, repetition: int, smoke: bool = False) -> str:
    return f"{exp_id}-{level_label}-r{repetition}" + ("-smoke" if smoke else "")


def run_dir_for(out_root: Path, hardware: str, run_id: str, when: datetime) -> Path:
    path = out_root / hardware / when.strftime("%Y-%m-%d") / run_id
    if path.exists():
        # never overwrite evidence: suffix a counter
        i = 2
        while (path.parent / f"{run_id}.{i}").exists():
            i += 1
        path = path.parent / f"{run_id}.{i}"
    path.mkdir(parents=True)
    return path


def _git(*args: str) -> str | None:
    try:
        res = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return res.stdout.strip() if res.returncode == 0 else None
    except FileNotFoundError:
        return None


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def software_versions() -> dict[str, str | None]:
    """Package versions from metadata (no heavy imports) + torch's CUDA build."""
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    out["torch_cuda"] = None
    spec = importlib.util.find_spec("torch")
    if spec and spec.submodule_search_locations:
        vfile = Path(next(iter(spec.submodule_search_locations))) / "version.py"
        if vfile.exists():
            m = re.search(r"^cuda\s*(?::\s*\S+)?\s*=\s*'([^']*)'", vfile.read_text(), re.M)
            out["torch_cuda"] = m.group(1) if m else None
    return out


def model_revision(model: str) -> str | None:
    """Snapshot commit from the HF cache refs/main (the revision vLLM actually loads)."""
    folder = f"models--{model.replace('/', '--')}"
    for root in (get_hf_home() / "hub", get_hf_home()):
        ref = root / folder / "refs" / "main"
        if ref.is_file():
            return ref.read_text(encoding="utf-8").strip()
    return None


def build_manifest(**fields: Any) -> dict[str, Any]:
    gpu = get_gpu_info()
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    model = fields.get("model")
    manifest = {
        "run_id": fields.pop("run_id"),
        "experiment_id": fields.pop("experiment_id"),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "model_revision": model_revision(model) if model else None,
        "tokenizer_revision": model_revision(model) if model else None,
        "gpu": {
            "name": gpu.get("name"),
            "total_memory_mib": gpu.get("total_memory_mb"),
            "driver_version": gpu.get("driver_version"),
            "cuda_driver": gpu.get("cuda_version_driver"),
            "compute_capability": gpu.get("compute_capability"),
        },
        "os": platform.platform(),
        "software_versions": software_versions(),
        "lock_hash": sha256_file(Path("uv.lock")),
    }
    manifest.update(fields)
    return manifest


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_requests(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
