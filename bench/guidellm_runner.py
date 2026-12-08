"""Run one GuideLLM 0.8 sub-benchmark from a scenario file and parse per-request records.

Verified against guidellm 0.8.1 (`guidellm run -c scenario.json`, JSON report v2).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.config import LoadLevel

STATUS = {"successful": "success", "errored": "error", "incomplete": "incomplete"}


def guidellm_exe() -> str:
    local = Path(sys.executable).parent / "guidellm"
    if local.exists():
        return str(local)
    found = shutil.which("guidellm")
    if not found:
        raise FileNotFoundError("guidellm not found: install it into the bench venv")
    return found


def build_scenario(
    *,
    target: str,
    model: str,
    level: LoadLevel,
    data: list[dict[str, Any]],
    backend_overrides: dict[str, Any],
    seed: int,
    max_requests: int,
    max_seconds: float,
    report_path: Path,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "temperature": 0.0,
        # Qwen3: thinking off everywhere (implementation-plan serving defaults).
        "chat_template_kwargs": {"enable_thinking": False},
        **(extra_body or {}),
    }
    backend = {
        "kind": "openai_http",
        "target": target,
        "model": model,
        "request_format": "/v1/chat/completions",
        "stream": True,
        "extras": {"body": body},
        **backend_overrides,
    }
    return {
        "backend": backend,
        "profile": level.guidellm_profile(),
        "constraints": [
            {"kind": "max_requests", "count": max_requests},
            {"kind": "max_duration", "seconds": max_seconds},
        ],
        "tokenizer": {"kind": "hf_auto", "model": model},
        "data": data,
        "seed": {"kind": "static", "value": seed},
        "outputs": [{"kind": "json", "path": str(report_path)}],
    }


def run_guidellm(scenario: dict[str, Any], run_dir: Path, env: dict[str, str]) -> Path:
    """Write scenario.json, run GuideLLM, return the report path. Console goes to guidellm.log."""
    scenario_path = run_dir / "scenario.json"
    wrapped = {"metadata": {"name": run_dir.name}, "spec": scenario}
    scenario_path.write_text(json.dumps(wrapped, indent=2) + "\n", encoding="utf-8", newline="\n")
    cmd = [guidellm_exe(), "run", "-c", str(scenario_path), "--disable-console-interactive"]
    with (run_dir / "guidellm.log").open("w", encoding="utf-8") as log:
        res = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **env})
    report = Path(scenario["outputs"][0]["path"])
    if res.returncode != 0 or not report.exists():
        tail = (run_dir / "guidellm.log").read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"guidellm failed (exit {res.returncode}):\n{tail}")
    return report


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="milliseconds")


def _user_prompt(request_args: Any) -> str | None:
    """Last user message of the chat request GuideLLM sent (used to map W2 docs to gold)."""
    try:
        args = json.loads(request_args) if isinstance(request_args, str) else request_args
        messages = (args or {}).get("body", {}).get("messages") or []
        users = [m for m in messages if m.get("role") == "user"]
        content = users[-1]["content"] if users else None
        if isinstance(content, list):  # [{"type": "text", "text": ...}]
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        return content
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def parse_report(report_path: Path, workload_id: str) -> tuple[list[dict], dict[str, Any]]:
    """Return (per-request records, benchmark-level info) from a GuideLLM JSON report."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    bench = report["benchmarks"][0]
    records: list[dict[str, Any]] = []
    for bucket, status in STATUS.items():
        for r in bench["requests"].get(bucket) or []:
            info = r.get("info") or {}
            timings = info.get("timings") or {}
            records.append(
                {
                    "request_id": r.get("request_id"),
                    "workload": workload_id,
                    "status": status,
                    "send_time": _iso(r.get("request_start_time")),
                    "first_token_time": _iso(timings.get("first_token_iteration")),
                    "last_token_time": _iso(timings.get("last_token_iteration")),
                    "input_tokens": r.get("prompt_tokens"),
                    "output_tokens": r.get("output_tokens"),
                    "finish_reason": None,  # not exposed by GuideLLM 0.8 stats
                    "attempt_count": 1,
                    "ttft_ms": r.get("time_to_first_token_ms"),
                    "itl_ms": r.get("inter_token_latency_ms"),
                    "e2e_s": r.get("request_latency"),
                    "error": info.get("error"),
                    "output_text": r.get("output"),
                    "_prompt": _user_prompt(r.get("request_args")),
                    "_start_epoch": r.get("request_start_time"),
                }
            )
    records.sort(key=lambda x: x["_start_epoch"] or 0)
    for rec in records:
        rec.pop("_start_epoch")
    meta = {
        "guidellm_version": report.get("metadata", {}).get("guidellm_version"),
        "start_time": bench.get("start_time"),
        "end_time": bench.get("end_time"),
        "duration_s": bench.get("duration"),
        "warnings": [w.get("code") for w in bench.get("warnings") or [] if isinstance(w, dict)],
    }
    return records, meta
