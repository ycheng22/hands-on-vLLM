"""Kaggle driver (GPU T4 x2, internet on): C1 cross-hardware, C3 tensor parallel, Q0 cross-check.

Pushed with `kaggle kernels push -p notebooks/kaggle --accelerator NvidiaTeslaT4`. Inputs are two
private datasets: the repo code with data/generated (turboserve-8g-code) and the local Q1
checkpoint (qwen3-4b-w4a16-g128). Installs the same pinned stack as the local WSL venv into its own
venv, then runs bench/sessions/kaggle.sh. Results land in /kaggle/working/{bench,eval}_results.

The two datasets were deleted after the 2026-12-09 run. To re-run, recreate them (private), then push:
  1. turboserve-8g-code: a zip of `git ls-files` (minus bench/results, eval/results, docs) plus
     data/generated/, with dataset-metadata.json {"id": "<user>/turboserve-8g-code", ...}.
  2. qwen3-4b-w4a16-g128: the files of the local Q1 checkpoint (`make quantize` output).
  `kaggle datasets create -p <dir>` for each (use Windows paths from PowerShell on Windows), then
  `kaggle kernels output <user>/turboserve-8g-c1-c3 -p <dir>` after the run.
"""

import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

T0 = time.time()
W = Path("/kaggle/working")
INP = Path("/kaggle/input")
REPO, VENV, HF = Path("/tmp/repo"), Path("/tmp/venv"), Path("/tmp/hf")
PKGS = [
    "vllm==0.32.0",
    "torch==2.13.0",
    "guidellm==0.8.1",
    "transformers==5.19.0",
    "xgrammar==0.2.8",
    "fastapi",
    "uvicorn",
    "pyyaml",
    "pydantic",
    "huggingface_hub",
]
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]


def sh(cmd: str, check: bool = True, env: dict | None = None) -> int:
    print(f"\n+ {cmd}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    rc = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env).returncode
    if check and rc:
        raise SystemExit(f"failed ({rc}): {cmd}")
    return rc


def find(name: str) -> Path | None:
    hits = sorted(INP.rglob(name))
    return hits[0] if hits else None


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; df -h /tmp | tail -1")

# Code: the dataset is either extracted (bench/session.sh present) or a single repo.zip.
session = find("session.sh")
if session:
    shutil.copytree(session.parent.parent, REPO, dirs_exist_ok=True)
else:
    with zipfile.ZipFile(find("repo.zip")) as z:
        z.extractall(REPO)
sh(f"chmod -R u+w {REPO}")
for sub, dst in (("bench/results", W / "bench_results"), ("eval/results", W / "eval_results")):
    dst.mkdir(parents=True, exist_ok=True)
    link = REPO / sub
    if link.is_dir() and not link.is_symlink():
        shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(dst)
Path("/tmp/q1-w4a16").symlink_to(find("quant_meta.json").parent)

sh("pip install -q uv")
sh(f"uv venv -q -p 3.12 {VENV}")
sh(f"uv pip install -q -p {VENV}/bin/python " + " ".join(f'"{p}"' for p in PKGS))
env = {
    **os.environ,
    "HF_HOME": str(HF),
    "BENCH_PY": f"{VENV}/bin/python",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
    "STEPS": os.environ.get("STEPS", "S1 S2 S3 S4"),
}
dl = "from huggingface_hub import snapshot_download as s; " + "; ".join(
    f"print(s('{m}'))" for m in MODELS
)
sh(f'{VENV}/bin/python -c "{dl}"', env=env)
sh(
    f"{VENV}/bin/python -m pip list 2>/dev/null | grep -iE '^(vllm|torch|guidellm|transformers|xgrammar) '"
    f" > {W}/env.txt; uv pip list -p {VENV}/bin/python >> {W}/env.txt; nvidia-smi >> {W}/env.txt",
    check=False,
)
sh(
    f"cd {REPO} && bash bench/sessions/kaggle.sh 2>&1 | tee {W}/kaggle_session.log",
    env=env,
    check=False,
)
print(f"total {(time.time() - T0) / 3600:.2f} h", flush=True)
