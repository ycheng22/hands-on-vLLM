"""Start/stop a vLLM server for one experiment config and wait until it is ready."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from app.hf_config import get_cached_model_path, get_hf_home


def http_json(url: str, timeout_s: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as r:
            body = r.read().decode("utf-8")
        return json.loads(body) if body.strip() else {}
    except Exception:
        return None


def is_ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=3.0) as r:
            return r.status == 200
    except Exception:
        return False


def served_models(base_url: str) -> list[str]:
    data = http_json(f"{base_url.rstrip('/')}/v1/models") or {}
    return [m.get("id") for m in data.get("data", [])]


def hf_env(model: str) -> dict[str, str]:
    """HF_HOME for child processes; offline mode when the model is already cached."""
    env = {"HF_HOME": str(get_hf_home())}
    if get_cached_model_path(model):
        env["HF_HUB_OFFLINE"] = "1"
    return env


class VLLMServer:
    """`python -m app.serve --config X` in its own process group, log -> server.log."""

    def __init__(
        self,
        config: str,
        log_path: Path,
        base_url: str,
        model: str,
        cmd: list[str] | None = None,
    ) -> None:
        self.config, self.log_path, self.base_url, self.model = config, log_path, base_url, model
        self.cmd = cmd  # override, e.g. the naive Transformers server for B1
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def start(self, timeout_s: float = 600.0) -> VLLMServer:
        if is_ready(self.base_url):
            raise RuntimeError(f"A server already answers at {self.base_url}; stop it first")
        cmd = self.cmd or [sys.executable, "-m", "app.serve", "--config", self.config]
        self._log = self.log_path.open("w", encoding="utf-8")
        t0 = time.time()
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **hf_env(self.model), "PYTHONUNBUFFERED": "1"},
            start_new_session=True,
        )
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup; see {self.log_path}")
            if is_ready(self.base_url):
                self.startup_s = round(time.time() - t0, 1)
                return self
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"vLLM not ready after {timeout_s}s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        if getattr(self, "_log", None):
            self._log.close()
