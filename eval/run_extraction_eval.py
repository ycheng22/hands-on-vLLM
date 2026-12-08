"""A1 extraction accuracy against any OpenAI-compatible endpoint (vLLM, Q0/Q1/...).

    python -m eval.run_extraction_eval --exp Q1 --model <served model> \
        --server-url http://localhost:8000 --split test [--json-schema] [--smoke]

Writes eval/results/<exp>/extraction_results.jsonl (per document) and
extraction_summary.json. Same prompts, decoding (temperature 0, thinking off) and
scorer as the benchmark harness, so numbers are comparable across experiments.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from data.prompts import extraction_messages
from data.scorer import score_batch
from data.splits import hash_split

MAX_TOKENS = 512


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def complete(base_url: str, model: str, text: str, json_schema: bool) -> dict:
    body: dict = {
        "model": model,
        "messages": extraction_messages(text),
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_schema:
        from data.schema import extraction_json_schema

        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "travel_document", "schema": extraction_json_schema()},
        }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read())
    choice = out["choices"][0]
    return {
        "output": choice["message"]["content"] or "",
        "finish_reason": choice.get("finish_reason"),
        "output_tokens": (out.get("usage") or {}).get("completion_tokens"),
        "latency_s": round(time.time() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", required=True, help="Result folder name, e.g. Q0, Q1, B2")
    p.add_argument("--model", required=True, help="Model name as served")
    p.add_argument("--server-url", default="http://localhost:8000")
    p.add_argument("--data-dir", default="data/generated")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--json-schema", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="First 10 documents only")
    p.add_argument("--out", default="eval/results")
    p.add_argument("--tag", default="", help="Suffix for the output folder, e.g. json")
    args = p.parse_args(argv)

    split_dir = Path(args.data_dir) / args.split
    rows = [json.loads(x) for x in (split_dir / "data.jsonl").read_text("utf-8").splitlines()]
    if args.smoke:
        rows = rows[:10]
    t0 = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        outs = list(
            pool.map(
                lambda r: complete(args.server_url, args.model, r["text"], args.json_schema), rows
            )
        )
    wall = time.time() - t0
    batch = score_batch([_strip_fences(o["output"]) for o in outs], [r["label"] for r in rows])

    name = args.exp + (f"-{args.tag}" if args.tag else "") + ("-smoke" if args.smoke else "")
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "extraction_results.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r, o, s in zip(rows, outs, batch.individual, strict=True):
            rec = {
                "doc_id": r["id"],
                "template_family": r.get("template_family"),
                **o,
                "json_valid": s.json_valid,
                "schema_valid": s.schema_valid,
                "micro_f1": round(s.micro_f1, 4),
                "exact_match": s.exact_match,
                "error": s.error,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "experiment_id": args.exp,
        "model": args.model,
        "split": args.split,
        "split_hash": hash_split(split_dir),
        "json_schema": args.json_schema,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "wall_time_s": round(wall, 1),
        "fenced_pct": round(
            100 * sum(o["output"].lstrip().startswith("```") for o in outs) / len(outs), 2
        ),
        "truncated_pct": round(
            100 * sum(o["finish_reason"] == "length" for o in outs) / len(outs), 2
        ),
        **{
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in batch.summary().items()
            if k != "per_field_f1"
        },
        "per_field_f1": {k: round(v, 4) for k, v in batch.per_field_f1.items()},
    }
    (out_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"[eval] {name}: n={summary['n']} json={summary['json_validity_rate']:.3f} "
        f"schema={summary['schema_validity_rate']:.3f} micro_f1={summary['micro_f1']:.4f} "
        f"exact={summary['exact_match_rate']:.3f} ({wall:.0f}s) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
