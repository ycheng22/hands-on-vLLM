"""Background nvidia-smi logger (1 s interval) -> gpu.csv, plus peak/idle VRAM helpers."""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path
from typing import Any

QUERY = "timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
HEADER = "timestamp,util_pct,mem_used_mib,mem_total_mib,power_w,temp_c"


def _smi() -> str | None:
    return shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")


def vram_used_mib() -> float | None:
    """Current VRAM use of GPU 0 (idle baseline before a run)."""
    exe = _smi()
    if not exe:
        return None
    res = subprocess.run(
        [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return float(res.stdout.splitlines()[0])
    except (IndexError, ValueError):
        return None


class GPULogger:
    def __init__(self, out_csv: Path, interval_ms: int = 1000) -> None:
        self.out_csv, self.interval_ms = out_csv, interval_ms
        self._proc: subprocess.Popen | None = None
        self._fh = None

    def start(self) -> GPULogger:
        exe = _smi()
        if not exe:
            return self
        self._fh = self.out_csv.open("w", encoding="utf-8", newline="\n")
        self._fh.write(HEADER + "\n")
        self._fh.flush()
        self._proc = subprocess.Popen(
            [
                exe,
                f"--query-gpu={QUERY}",
                "--format=csv,noheader,nounits",
                f"-lms={self.interval_ms}",
            ],
            stdout=self._fh,
            stderr=subprocess.DEVNULL,
        )
        return self

    def stop(self) -> dict[str, Any]:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._fh is not None:
            self._fh.close()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        res: dict[str, Any] = {"peak_vram_mib": None, "mean_gpu_util_pct": None, "gpu_samples": 0}
        if not self.out_csv.exists():
            return res
        rows = []
        with self.out_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                try:
                    rows.append((float(row["mem_used_mib"]), float(row["util_pct"])))
                except (KeyError, TypeError, ValueError):
                    continue
        if rows:
            res["peak_vram_mib"] = max(r[0] for r in rows)
            res["mean_gpu_util_pct"] = round(sum(r[1] for r in rows) / len(rows), 1)
            res["gpu_samples"] = len(rows)
        return res
