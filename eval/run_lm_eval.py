"""A2 general-capability tasks via lm-evaluation-harness against a running vLLM server.

    python -m eval.run_lm_eval --exp Q1 --model <served model> --tasks gsm8k,ifeval --limit 250

Generative tasks (gsm8k, ifeval) use `local-chat-completions` with the chat template;
loglikelihood tasks (mmlu) use `local-completions`. Thinking must be disabled on the
server (`default-chat-template-kwargs: '{"enable_thinking": false}'`) because lm-eval
cannot send chat_template_kwargs. Output: eval/results/<exp>/lm_eval_summary.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

LOGLIKELIHOOD_TASKS = {"mmlu", "arc_challenge", "hellaswag"}
# (task, metric key in lm-eval results) -> project metric name
METRICS = {
    "gsm8k": [
        ("exact_match,strict-match", "gsm8k_strict"),
        ("exact_match,flexible-extract", "gsm8k_flex"),
    ],
    "ifeval": [
        ("prompt_level_strict_acc,none", "ifeval_prompt_strict"),
        ("inst_level_strict_acc,none", "ifeval_inst_strict"),
    ],
    "mmlu": [("acc,none", "mmlu_acc")],
}


def lm_eval_exe() -> str:
    local = Path(sys.executable).parent / "lm_eval"
    return str(local) if local.exists() else (shutil.which("lm_eval") or "lm_eval")


def run_task(task: str, args: argparse.Namespace, out_dir: Path) -> dict:
    base = args.server_url.rstrip("/")
    if task in LOGLIKELIHOOD_TASKS:
        model, endpoint, extra = "local-completions", f"{base}/v1/completions", []
        model_args = f"tokenizer={args.tokenizer},tokenized_requests=False"
    else:
        model, endpoint, extra = (
            "local-chat-completions",
            f"{base}/v1/chat/completions",
            [
                "--apply_chat_template",
                "--gen_kwargs",
                f"temperature=0,max_gen_toks={args.max_gen_toks}",
            ],
        )
        model_args = "tokenized_requests=False"
    cmd = [
        lm_eval_exe(),
        "run",
        "--model",
        model,
        "--model_args",
        f"model={args.model},base_url={endpoint},num_concurrent={args.concurrency},"
        f"max_retries=3,timeout={args.timeout},{model_args}",
        "--tasks",
        task,
        "--seed",
        str(args.seed),
        "--output_path",
        str(out_dir / task),
        "--log_samples",
        *extra,
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print("[lm-eval]", " ".join(cmd), flush=True)
    log = (out_dir / f"{task}.log").open("w", encoding="utf-8")
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    results = sorted((out_dir / task).rglob("results_*.json"))[-1]
    data = json.loads(results.read_text(encoding="utf-8"))["results"]
    row = data.get(task) or next(iter(data.values()))
    return {name: row.get(key) for key, name in METRICS.get(task, [])}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--model", required=True, help="Served model name")
    p.add_argument("--tokenizer", help="HF tokenizer id for loglikelihood tasks (default: model)")
    p.add_argument("--server-url", default="http://localhost:8000")
    p.add_argument("--tasks", default="gsm8k,ifeval")
    p.add_argument("--limit", type=int, default=250, help="Examples per task (0 = all)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-gen-toks", type=int, default=768)
    p.add_argument(
        "--timeout", type=int, default=3600, help="Per-request seconds (CPU offload is slow)"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="eval/results")
    args = p.parse_args(argv)
    args.tokenizer = args.tokenizer or args.model

    out_dir = Path(args.out) / args.exp / "lm_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"experiment_id": args.exp, "model": args.model, "limit": args.limit}
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        summary.update(run_task(task, args, out_dir))
        print(f"[lm-eval] {args.exp} {task}: {summary}", flush=True)
    path = Path(args.out) / args.exp / "lm_eval_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
