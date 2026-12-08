"""Recovery table: quantized model vs the FP16 reference, from stored eval results only.

    python -m eval.recovery_table --ref Q0 --cand Q1 [--cand Q2 ...]

Reads eval/results/<exp>/{extraction_summary.json, lm_eval_summary.json, serving.json}
and writes eval/results/recovery_table.{md,json}. Recovery = candidate / reference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROWS = [
    # label, file, key, scale, gate (min recovery %, or None)
    ("A1 JSON validity (%)", "extraction", "json_validity_rate", 100, None),
    ("A1 schema validity (%)", "extraction", "schema_validity_rate", 100, None),
    ("A1 field micro-F1", "extraction", "micro_f1", 1, 95.0),
    ("A1 exact match (%)", "extraction", "exact_match_rate", 100, None),
    ("A2 GSM8K strict", "lm_eval", "gsm8k_strict", 1, 95.0),
    ("A2 GSM8K flexible", "lm_eval", "gsm8k_flex", 1, None),
    ("A2 IFEval prompt-strict", "lm_eval", "ifeval_prompt_strict", 1, 95.0),
    ("A2 MMLU acc", "lm_eval", "mmlu_acc", 1, 95.0),
    ("Weight memory (GiB)", "serving", "weight_memory_gb", 1, None),
    ("KV capacity (tokens)", "serving", "kv_tokens", 1, None),
]
FILES = {
    "extraction": "extraction_summary.json",
    "lm_eval": "lm_eval_summary.json",
    "serving": "serving.json",
}


def load(results: Path, exp: str) -> dict[str, dict]:
    out = {}
    for kind, name in FILES.items():
        path = results / exp / name
        out[kind] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return out


def fmt(v) -> str:
    if v is None:
        return "TBD"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("eval/results"))
    p.add_argument("--ref", default="Q0")
    p.add_argument("--cand", action="append", default=None)
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ✅/❌ on Windows consoles
    cands = args.cand or ["Q1"]
    ref = load(args.results, args.ref)
    cand = {c: load(args.results, c) for c in cands}

    header = f"| Metric | {args.ref} (reference) | " + " | ".join(
        f"{c} | {c} recovery" for c in cands
    )
    lines = [header + " |", "|---" * (2 + 2 * len(cands)) + "|"]
    table = []
    for label, kind, key, scale, gate in ROWS:
        rv = ref[kind].get(key)
        rv = rv * scale if isinstance(rv, (int, float)) else None
        cells = [label, fmt(rv)]
        row = {"metric": label, args.ref: rv}
        for c in cands:
            cv = cand[c][kind].get(key)
            cv = cv * scale if isinstance(cv, (int, float)) else None
            rec = 100 * cv / rv if cv is not None and rv else None
            mark = "" if rec is None or gate is None else (" ✅" if rec >= gate else " ❌")
            cells += [fmt(cv), "TBD" if rec is None else f"{rec:.1f}%{mark}"]
            row |= {c: cv, f"{c}_recovery_pct": rec, "gate_pct": gate}
        lines.append("| " + " | ".join(cells) + " |")
        table.append(row)
    md = "\n".join(lines)
    (args.results / "recovery_table.md").write_text(md + "\n", encoding="utf-8", newline="\n")
    (args.results / "recovery_table.json").write_text(
        json.dumps(table, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
