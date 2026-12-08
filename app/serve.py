"""Serving launcher for vLLM driven by YAML configuration files."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from app.hf_config import get_cached_model_path, get_hf_home


def load_serve_config(config_path: str | Path) -> dict:
    """Load vLLM serving configuration from YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Serving config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid serving config format in {path}: expected dict")
    return data


def build_vllm_cli_args(config: dict) -> list[str]:
    """Convert YAML config dictionary into vllm serve command line arguments."""
    model = config.get("model")
    if not model:
        raise ValueError("Serving config must specify 'model'")

    cmd = ["vllm", "serve", str(model)]

    for key, val in config.items():
        if key == "model":
            continue
        # Normalize key to CLI flag format (--key-name)
        flag = f"--{key.replace('_', '-')}"
        if isinstance(val, bool):
            if val:
                cmd.append(flag)
        elif val is not None:
            cmd.extend([flag, str(val)])

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="TurboServe-8G vLLM Serving Launcher")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to serving YAML configuration"
    )
    parser.add_argument(
        "--log-file", type=str, default=None, help="Optional path to tee/save server stdout/stderr"
    )
    args, extra_args = parser.parse_known_args()

    config = load_serve_config(args.config)
    cmd = build_vllm_cli_args(config) + extra_args

    hf_home = get_hf_home()
    model_name = str(config.get("model", ""))
    cached_path = get_cached_model_path(model_name)
    if cached_path:
        print(
            f"HF Cache: Model '{model_name}' found locally at {cached_path} (skipping re-download)"
        )
    else:
        print(f"HF Cache: Using cache root {hf_home} for model '{model_name}'")

    print(f"Launching vLLM command: {' '.join(cmd)}")
    sys.stdout.flush()

    env = os.environ.copy()
    # Run the `vllm` entry point of this interpreter's venv even when it is not activated.
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    local_vllm = Path(venv_bin) / "vllm"
    if local_vllm.exists():
        cmd[0] = str(local_vllm)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = str(hf_home)

    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                sys.stdout.write(line)
                log_f.write(line)
                sys.stdout.flush()
                log_f.flush()
            sys.exit(proc.wait())
    else:
        # Direct execution
        res = subprocess.run(cmd, env=env, check=False)
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
