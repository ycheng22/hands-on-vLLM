"""TurboServe-8G extraction service: POST /extract -> validated TravelDocument JSON.

    uvicorn app.main:app --port 8080          # VLLM_URL, VLLM_MODEL, API_KEY from env

Flow: document -> vLLM chat completion with JSON-schema guided decoding (thinking off,
temperature 0) -> Pydantic validation -> one retry on invalid output -> response.
Prometheus metrics on /metrics; a minimal Chat + Extract UI on /.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, ValidationError

from data.prompts import extraction_messages
from data.schema import TravelDocument, extraction_json_schema

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000").rstrip("/")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-1.7B")
API_KEY = os.environ.get("API_KEY", "")  # empty = no auth (local demo)
MAX_DOC_CHARS = int(os.environ.get("MAX_DOC_CHARS", "20000"))
MAX_RETRIES = int(os.environ.get("EXTRACT_RETRIES", "1"))
TIMEOUT_S = float(os.environ.get("VLLM_TIMEOUT_S", "60"))

REQUESTS = Counter("extract_requests_total", "Extraction requests", ["outcome"])
ATTEMPTS = Counter("extract_attempts_total", "vLLM calls made by /extract")
LATENCY = Histogram(
    "extract_latency_seconds",
    "End-to-end /extract latency",
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32),
)

app = FastAPI(title="TurboServe-8G", version="0.1.0")
_client = httpx.Client(timeout=TIMEOUT_S)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw travel document text")


class ExtractResponse(BaseModel):
    document: TravelDocument
    attempts: int
    latency_s: float
    model: str
    output_tokens: int | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    max_tokens: int = Field(256, ge=1, le=1024)


def require_key(authorization: str | None = Header(default=None)) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _chat(messages: list[dict], max_tokens: int, schema: dict | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": VLLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "travel_document", "schema": schema},
        }
    r = _client.post(f"{VLLM_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()


@app.get("/health")
def health() -> dict:
    try:
        ok = _client.get(f"{VLLM_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        ok = False
    return {"status": "ok" if ok else "degraded", "vllm": ok, "model": VLLM_MODEL}


@app.post("/extract", response_model=ExtractResponse, dependencies=[Depends(require_key)])
def extract(req: ExtractRequest) -> ExtractResponse:
    if len(req.text) > MAX_DOC_CHARS:
        REQUESTS.labels("rejected").inc()
        raise HTTPException(status_code=413, detail=f"document longer than {MAX_DOC_CHARS} chars")
    t0 = time.time()
    schema = extraction_json_schema()
    last_error = ""
    for attempt in range(1, MAX_RETRIES + 2):
        ATTEMPTS.inc()
        try:
            out = _chat(extraction_messages(req.text), 512, schema)
        except httpx.HTTPError as exc:
            REQUESTS.labels("upstream_error").inc()
            raise HTTPException(status_code=502, detail=f"vLLM error: {exc}") from exc
        content = out["choices"][0]["message"]["content"] or ""
        try:
            doc = TravelDocument.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:300]
            continue
        latency = time.time() - t0
        LATENCY.observe(latency)
        REQUESTS.labels("ok").inc()
        return ExtractResponse(
            document=doc,
            attempts=attempt,
            latency_s=round(latency, 3),
            model=VLLM_MODEL,
            output_tokens=(out.get("usage") or {}).get("completion_tokens"),
        )
    REQUESTS.labels("invalid").inc()
    raise HTTPException(status_code=422, detail=f"model output failed validation: {last_error}")


@app.post("/chat", dependencies=[Depends(require_key)])
def chat(req: ChatRequest) -> dict:
    try:
        out = _chat([{"role": "user", "content": req.message}], req.max_tokens)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"vLLM error: {exc}") from exc
    return {"reply": out["choices"][0]["message"]["content"], "usage": out.get("usage")}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return (Path(__file__).parent / "ui.html").read_text(encoding="utf-8")
