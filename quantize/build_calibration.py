"""Build the GPTQ calibration set: travel extraction (calibration split only) + general chat.

    python -m quantize.build_calibration --model Qwen/Qwen3-4B --num-samples 256 \
        --out quantize/calibration_set.jsonl

Half the samples are extraction conversations (system prompt, document, gold JSON
answer) from the *calibration* split; half are UltraChat conversations so general
skills (A2 tasks) are also represented. The split isolation check runs first: no
calibration template family may appear in dev/test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from app.hf_config import get_hf_home
from data.prompts import extraction_messages
from data.splits import check_isolation, families_for


def travel_samples(data_dir: Path, n: int, rng: random.Random) -> list[list[dict]]:
    rows = [
        json.loads(x)
        for x in (data_dir / "calibration" / "data.jsonl").read_text("utf-8").splitlines()
    ]
    allowed = set(families_for("calibration"))
    bad = [r["id"] for r in rows if r["template_family"] not in allowed]
    if bad:
        raise SystemExit(f"calibration rows from non-calibration families: {bad[:5]}")
    rng.shuffle(rows)
    convs = []
    for r in rows[:n]:
        answer = json.dumps(r["label"], ensure_ascii=False, separators=(",", ":"))
        convs.append(extraction_messages(r["text"]) + [{"role": "assistant", "content": answer}])
    return convs


def chat_samples(n: int, seed: int) -> list[list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").shuffle(seed=seed)
    return [list(ds[i]["messages"]) for i in range(n)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data-dir", default="data/generated")
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--travel-share", type=float, default=0.5)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="quantize/calibration_set.jsonl")
    args = p.parse_args(argv)

    os.environ.setdefault("HF_HOME", str(get_hf_home()))
    from transformers import AutoTokenizer

    check_isolation()
    rng = random.Random(args.seed)
    n_travel = round(args.num_samples * args.travel_share)
    convs = [("travel", c) for c in travel_samples(Path(args.data_dir), n_travel, rng)]
    convs += [("ultrachat", c) for c in chat_samples(args.num_samples - n_travel, args.seed)]
    rng.shuffle(convs)

    tok = AutoTokenizer.from_pretrained(args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lengths = []
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for source, conv in convs:
            text = tok.apply_chat_template(conv, tokenize=False, enable_thinking=False)
            n_tok = len(tok(text)["input_ids"])
            lengths.append(min(n_tok, args.max_tokens))
            fh.write(json.dumps({"source": source, "text": text}, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "samples": len(convs),
        "travel": n_travel,
        "ultrachat": len(convs) - n_travel,
        "mean_tokens": round(sum(lengths) / len(lengths), 1),
        "max_tokens": args.max_tokens,
        "sha256": digest,
        "calibration_families": families_for("calibration"),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[calibration] {meta['samples']} samples, mean {meta['mean_tokens']} tokens -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
