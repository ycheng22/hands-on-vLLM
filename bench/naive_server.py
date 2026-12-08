"""B1 baseline: a naive OpenAI-compatible server on plain HF Transformers.

One request at a time (global lock), no batching, no paged KV cache, eager PyTorch.
Same model revision, chat template and decoding as vLLM (fp16, temperature 0,
thinking off), so B1 vs B2 isolates what the serving engine adds.

    python -m bench.naive_server --model Qwen/Qwen3-1.7B --port 8001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from app.hf_config import get_cached_model_path, get_hf_home

app = FastAPI(title="naive-transformers")
STATE: dict[str, Any] = {}
LOCK = asyncio.Lock()  # strictly sequential: the defining property of the baseline


def load(model_id: str, default_max_tokens: int) -> None:
    os.environ.setdefault("HF_HOME", str(get_hf_home()))
    local = get_cached_model_path(model_id) is not None
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, local_files_only=local, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    STATE.update(model_id=model_id, tok=tok, model=model, default_max_tokens=default_max_tokens)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict:
    return {"object": "list", "data": [{"id": STATE["model_id"], "object": "model"}]}


def _prepare(body: dict) -> tuple[torch.Tensor, dict[str, Any]]:
    tok = STATE["tok"]
    kwargs = body.get("chat_template_kwargs") or {"enable_thinking": False}
    ids = tok.apply_chat_template(
        body["messages"], add_generation_prompt=True, return_tensors="pt", **kwargs
    )
    if not isinstance(ids, torch.Tensor):  # transformers 5 may return a BatchEncoding
        ids = ids["input_ids"]
    max_new = (
        body.get("max_completion_tokens") or body.get("max_tokens") or STATE["default_max_tokens"]
    )
    gen = {"max_new_tokens": int(max_new), "do_sample": False, "pad_token_id": tok.eos_token_id}
    if body.get("ignore_eos"):
        gen["min_new_tokens"] = int(max_new)
    return ids.to("cuda"), gen


def _chunk(rid: str, created: int, delta: dict, finish: str | None = None, usage=None) -> str:
    payload = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": STATE["model_id"],
        "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    ids, gen = _prepare(body)
    tok, model = STATE["tok"], STATE["model"]

    if not body.get("stream"):
        async with LOCK:
            out = await asyncio.to_thread(_generate, model, ids, gen)
        new = out[0, ids.shape[1] :]
        text = tok.decode(new, skip_special_tokens=True)
        return JSONResponse(
            {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": STATE["model_id"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "length" if len(new) >= gen["max_new_tokens"] else "stop",
                    }
                ],
                "usage": _usage(ids.shape[1], len(new)),
            }
        )

    async def stream():
        async with LOCK:
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            counter = _TokenCounter()
            thread = threading.Thread(
                target=_generate, args=(model, ids, gen, [streamer, counter]), daemon=True
            )
            thread.start()
            yield _chunk(rid, created, {"role": "assistant", "content": ""})
            it = iter(streamer)
            while True:
                piece = await asyncio.to_thread(next, it, None)
                if piece is None:
                    break
                if piece:
                    yield _chunk(rid, created, {"content": piece})
            thread.join()
            n = counter.n
            finish = "length" if n >= gen["max_new_tokens"] else "stop"
            yield _chunk(rid, created, {}, finish)
            yield _chunk(rid, created, {}, usage=_usage(ids.shape[1], n))
            yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def _usage(prompt: int, completion: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


class _TokenCounter:
    """Streamer that counts generated tokens (first `put` is the prompt)."""

    def __init__(self) -> None:
        self.n = 0
        self._prompt_seen = False

    def put(self, value: torch.Tensor) -> None:
        if not self._prompt_seen:
            self._prompt_seen = True
            return
        self.n += value.numel()

    def end(self) -> None:
        pass


class _Fanout:
    def __init__(self, streamers: list) -> None:
        self.streamers = streamers

    def put(self, value: torch.Tensor) -> None:
        for s in self.streamers:
            s.put(value)

    def end(self) -> None:
        for s in self.streamers:
            s.end()


@torch.inference_mode()
def _generate(model, ids: torch.Tensor, gen: dict, streamers: list | None = None):
    mask = torch.ones_like(ids)
    streamer = _Fanout(streamers) if streamers else None
    return model.generate(ids, attention_mask=mask, streamer=streamer, **gen)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()
    load(args.model, args.max_tokens)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
