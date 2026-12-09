"""Paired Q0-vs-Q1 comparison of lm-eval samples (IFEval, GSM8K): which prompts flipped, and why.

    uv run python -m analysis.ifeval_paired            # prints tables, writes eval/results/ifeval_paired.json

Both runs used the same prompts in the same order (limit 100, greedy, max_gen_toks 768), so a
prompt-level comparison is exact. McNemar's exact test asks whether the flips lean one way more
than chance would.
"""

from __future__ import annotations

import json
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path("eval/results")


def load(exp: str, task: str) -> dict[int, dict]:
    files = sorted((ROOT / exp / "lm_eval" / task).glob("*/samples_*.jsonl"))
    rows = [json.loads(x) for x in files[-1].read_text(encoding="utf-8").splitlines() if x]
    # GSM8K stores one row per filter; keep strict-match, the reported headline metric.
    rows = [r for r in rows if r.get("filter") in ("none", "strict-match")]
    return {r["doc_id"]: r for r in rows}


def mcnemar_exact(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def ok(row: dict, task: str) -> bool:
    return bool(row["prompt_level_strict_acc"] if task == "ifeval" else row["exact_match"])


def text(row: dict) -> str:
    return row["filtered_resps"][0] if isinstance(row["filtered_resps"][0], str) else ""


def main() -> int:
    out: dict = {}
    for task in ("ifeval", "gsm8k"):
        q0, q1 = load("Q0", task), load("Q1", task)
        ids = sorted(set(q0) & set(q1))
        both = sum(ok(q0[i], task) and ok(q1[i], task) for i in ids)
        lost = [i for i in ids if ok(q0[i], task) and not ok(q1[i], task)]
        gained = [i for i in ids if not ok(q0[i], task) and ok(q1[i], task)]
        res = {
            "n": len(ids),
            "q0": sum(ok(q0[i], task) for i in ids),
            "q1": sum(ok(q1[i], task) for i in ids),
            "both_pass": both,
            "lost": len(lost),
            "gained": len(gained),
            "mcnemar_p": round(mcnemar_exact(len(lost), len(gained)), 3),
            "lost_ids": lost,
            "gained_ids": gained,
        }
        if task == "ifeval":
            # Which instruction failed on the flipped prompts, and was the answer truncated?
            fail_types: Counter = Counter()
            for i in lost:
                for inst, passed in zip(
                    q1[i]["doc"]["instruction_id_list"], q1[i]["inst_level_strict_acc"], strict=True
                ):
                    if not passed:
                        fail_types[inst] += 1
            gain_types: Counter = Counter()
            for i in gained:
                for inst, passed in zip(
                    q0[i]["doc"]["instruction_id_list"], q0[i]["inst_level_strict_acc"], strict=True
                ):
                    if not passed:
                        gain_types[inst] += 1
            inst_q0 = sum(sum(q0[i]["inst_level_strict_acc"]) for i in ids)
            inst_q1 = sum(sum(q1[i]["inst_level_strict_acc"]) for i in ids)
            inst_n = sum(len(q0[i]["inst_level_strict_acc"]) for i in ids)
            loose_q0 = sum(q0[i]["prompt_level_loose_acc"] for i in ids)
            loose_q1 = sum(q1[i]["prompt_level_loose_acc"] for i in ids)
            res.update(
                {
                    "q1_failed_instructions_on_lost": dict(fail_types.most_common()),
                    "q0_failed_instructions_on_gained": dict(gain_types.most_common()),
                    "instructions_n": inst_n,
                    "inst_pass_q0": inst_q0,
                    "inst_pass_q1": inst_q1,
                    "prompt_loose_q0": loose_q0,
                    "prompt_loose_q1": loose_q1,
                    "mean_words_q0": round(sum(len(text(q0[i]).split()) for i in ids) / len(ids)),
                    "mean_words_q1": round(sum(len(text(q1[i]).split()) for i in ids) / len(ids)),
                }
            )
        out[task] = res
        print(f"\n== {task}")
        for k, v in res.items():
            print(f"  {k}: {v}")
    (ROOT / "ifeval_paired.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
