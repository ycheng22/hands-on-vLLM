"""Offline batch mode (E2.8): vLLM `LLM` class on the same W2 prompts, no HTTP server.

One `llm.chat()` call over all prompts; the engine schedules them as one big batch.
There is no per-request TTFT offline, so requests.jsonl carries token counts only and
the summary reports throughput (wall time includes no server/HTTP overhead).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# Server/frontend flags that the LLM constructor does not take.
SERVER_ONLY = {
    "host",
    "port",
    "disable-log-requests",
    "enable-log-requests",
    "api-key",
    "served-model-name",
    "uvicorn-log-level",
    "chat-template",
}


def engine_kwargs(serve_config: dict[str, Any]) -> dict[str, Any]:
    return {
        k.replace("-", "_"): v
        for k, v in serve_config.items()
        if k not in SERVER_ONLY and v is not None
    }


def run_offline(
    serve_config: dict[str, Any],
    workload_file: Path,
    max_requests: int,
    max_tokens: int,
    json_schema: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from vllm import LLM, SamplingParams  # heavy import, only in offline mode

    rows = [json.loads(x) for x in workload_file.read_text(encoding="utf-8").splitlines()]
    rows = rows[:max_requests]
    convs = [
        [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
        for r in rows
    ]
    t_load = time.time()
    llm = LLM(**engine_kwargs(serve_config))
    load_s = time.time() - t_load
    extra: dict[str, Any] = {}
    if json_schema:
        from vllm.sampling_params import StructuredOutputsParams

        from data.schema import extraction_json_schema

        extra["structured_outputs"] = StructuredOutputsParams(json=extraction_json_schema())
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, **extra)
    t0 = time.time()
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    wall = time.time() - t0
    records = []
    for i, o in enumerate(outs):
        comp = o.outputs[0]
        records.append(
            {
                "request_id": f"offline-{i:05d}",
                "workload": "W2",
                "status": "success",
                "input_tokens": len(o.prompt_token_ids or []),
                "output_tokens": len(comp.token_ids),
                "finish_reason": comp.finish_reason,
                "ttft_ms": None,
                "itl_ms": None,
                "e2e_s": None,
                "output_text": comp.text,
                "_prompt": rows[i]["prompt"],
            }
        )
    return records, {"duration_s": wall, "engine_load_s": round(load_s, 1)}
