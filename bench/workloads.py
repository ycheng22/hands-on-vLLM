"""Build GuideLLM data sources for each workload and hash them for the manifest."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from bench.config import Workload
from data.prompts import extraction_system_prompt

TRAVEL_SPLITS = ("calibration", "dev", "test")
W2_MAX_TOKENS = 512  # natural stop; budget well above the largest gold JSON


def _sha256_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def _travel_docs(data_dir: Path) -> list[str]:
    docs: list[str] = []
    for split in TRAVEL_SPLITS:
        path = data_dir / split / "data.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `make data` first")
        docs += [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]
    return docs


def _pack(rng: random.Random, docs: list[str], chars: int) -> str:
    """Concatenate random documents up to ~`chars` characters (~4 chars per token)."""
    parts, n = [], 0
    while n < chars:
        d = rng.choice(docs)
        parts.append(d)
        n += len(d) + 2
    return "\n\n".join(parts)[:chars]


QUESTIONS = [
    "Which booking in the pack is the most expensive, and why?",
    "List every traveler name you can find.",
    "Summarize the hotel stays in two sentences.",
    "Which cities appear most often?",
    "Are there any flights that depart before 08:00?",
    "Give the earliest date mentioned.",
    "Which providers appear more than once?",
    "Describe one car rental in one sentence.",
]
W3_PREFIX_CHARS = 3200  # ~1.3k tokens of shared context (travel text is ~2.4 chars/token)
W3_OUTPUT_TOKENS = 64
W5_SHORT_CHARS, W5_LONG_CHARS, W5_LONG_SHARE = 560, 6600, 0.2  # ~256 / ~3000 tok (~2.2 ch/tok)
W5_OUTPUT_TOKENS = 128


def _write_rows(out_path: Path, rows: list[dict[str, str]]) -> str:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return _sha256_bytes(payload)


def build_prefix_file(
    out_path: Path, data_dir: Path, seed: int, num_rows: int, share: float
) -> str:
    """W3: a `share` of requests reuse one ~800-token system context; the rest get a
    unique context of the same length (unique from the first block, so no partial hits)."""
    docs = _travel_docs(data_dir)
    rng = random.Random(f"{seed}:W3")
    shared = "Reference pack (shared).\n" + _pack(rng, docs, W3_PREFIX_CHARS)
    n_shared = round(share * num_rows)
    flags = [True] * n_shared + [False] * (num_rows - n_shared)
    rng.shuffle(flags)
    rows = []
    for i, is_shared in enumerate(flags):
        system = (
            shared
            if is_shared
            else f"Reference pack #{i:05d}.\n" + _pack(rng, docs, W3_PREFIX_CHARS)
        )
        rows.append({"system": system, "prompt": f"Q{i}: {rng.choice(QUESTIONS)}"})
    return _write_rows(out_path, rows)


def build_mixed_file(out_path: Path, data_dir: Path, seed: int, num_rows: int) -> str:
    """W5: 80% short chat-like prompts (~256 tok) mixed with 20% long ones (~3000 tok)."""
    docs = _travel_docs(data_dir)
    rng = random.Random(f"{seed}:W5")
    rows = []
    for i in range(num_rows):
        chars = W5_LONG_CHARS if rng.random() < W5_LONG_SHARE else W5_SHORT_CHARS
        rows.append({"prompt": f"R{i}. " + _pack(rng, docs, chars) + "\n\n" + QUESTIONS[i % 8]})
    return _write_rows(out_path, rows)


def build_travel_file(out_path: Path, data_dir: Path, seed: int, num_rows: int) -> str:
    """Write a JSONL of {system, prompt} rows from the MS2 documents; return its hash.

    All splits are used (456 unique docs at the default sizes), shuffled with `seed`,
    and cycled if more rows are needed. The shared system prompt is a realistic
    prefix-cache hit for an extraction service; documents differ.
    """
    docs = _travel_docs(data_dir)
    random.Random(f"{seed}:W2").shuffle(docs)
    system = extraction_system_prompt()
    rows = [docs[i % len(docs)] for i in range(max(num_rows, 1))]
    lines = [
        json.dumps({"system": system, "prompt": f"Document:\n{d}"}, ensure_ascii=False)
        for d in rows
    ]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return _sha256_bytes(payload)


def guidellm_data(
    workload: Workload,
    run_dir: Path,
    data_dir: Path,
    seed: int,
    num_rows: int,
    prefix_share: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], str]:
    """Return (data args, backend overrides, extra request body, dataset hash)."""
    if workload.source == "synthetic":
        data = [
            {
                "kind": "synthetic_text",
                "prompt_tokens": workload.prompt_tokens,
                "output_tokens": workload.output_tokens,  # GuideLLM then sets ignore_eos
            }
        ]
        spec = json.dumps({"data": data, "seed": seed}, sort_keys=True).encode()
        return data, {}, {}, _sha256_bytes(spec)
    path = run_dir / "workload.jsonl"
    file_data = [{"kind": "json_file", "path": str(path)}]
    if workload.source == "travel":
        digest = build_travel_file(path, data_dir, seed, num_rows)
        return file_data, {"max_tokens": W2_MAX_TOKENS}, {}, digest
    fixed = {"ignore_eos": True}  # equal output length across configs
    if workload.source == "prefix":
        digest = build_prefix_file(path, data_dir, seed, num_rows, prefix_share)
        return file_data, {"max_tokens": W3_OUTPUT_TOKENS}, fixed, digest
    if workload.source == "mixed":
        digest = build_mixed_file(path, data_dir, seed, num_rows)
        return file_data, {"max_tokens": W5_OUTPUT_TOKENS}, fixed, digest
    raise ValueError(f"Workload {workload.id}: unsupported source '{workload.source}'")


def travel_gold(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Map the user prompt sent for a document to {doc_id, split, label}."""
    gold: dict[str, dict[str, Any]] = {}
    for split in TRAVEL_SPLITS:
        path = data_dir / split / "data.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            gold[f"Document:\n{row['text']}"] = {
                "doc_id": row["id"],
                "split": split,
                "label": row["label"],
            }
    return gold


def score_travel(records: list[dict[str, Any]], data_dir: Path) -> dict[str, Any]:
    """Score successful W2 outputs against gold labels.

    Each record needs `_prompt` (user message) and `output_text`. Adds doc_id,
    json_valid, schema_valid and micro_f1 to each record; returns summary fields.
    """
    from data.scorer import score_batch

    gold = travel_gold(data_dir)
    preds, golds, scored = [], [], []
    for rec in records:
        g = gold.get(rec.get("_prompt") or "")
        if rec["status"] != "success" or g is None or rec.get("output_text") is None:
            continue
        rec["doc_id"] = g["doc_id"]
        rec["fenced"] = rec["output_text"].lstrip().startswith("```")
        preds.append(_strip_fences(rec["output_text"]))
        golds.append(g["label"])
        scored.append(rec)
    if not scored:
        return {"accuracy_n": 0}
    batch = score_batch(preds, golds)
    for rec, res in zip(scored, batch.individual, strict=True):
        rec["json_valid"] = res.json_valid
        rec["schema_valid"] = res.schema_valid
        rec["micro_f1"] = round(res.micro_f1, 4)
    return {
        "accuracy_n": len(scored),
        "fenced_pct": round(100 * sum(r["fenced"] for r in scored) / len(scored), 2),
        "json_validity_pct": round(100 * batch.json_validity_rate, 2),
        "schema_validity_pct": round(100 * batch.schema_validity_rate, 2),
        "micro_f1": round(batch.micro_f1, 4),
        "exact_match_pct": round(100 * batch.exact_match_rate, 2),
        "per_field_f1": {k: round(v, 4) for k, v in batch.per_field_f1.items()},
    }


def _strip_fences(text: str) -> str:
    """Accept ```json fenced output; the scorer then judges the JSON itself."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()
