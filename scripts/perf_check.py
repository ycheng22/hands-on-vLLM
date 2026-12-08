"""G1 regression gate: 2-minute constant-rate W2 run + 50 dev-split A1 docs vs a stored baseline.

    python -m scripts.perf_check                       # against bench/baselines/g1.json
    python -m scripts.perf_check --update-baseline     # accept the current numbers

Needs the serving config already running (`make serve CONFIG=configs/serve/l1.yaml`).
Exit 0 = pass, 1 = regression. Each check compares one number with a tolerance:
latency may rise ≤ 20 %, goodput may fall ≤ 10 %, micro-F1 may fall ≤ 2 points,
and the absolute SLO / validity floors must still hold.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = [
    # metric, kind, tolerance; kinds: max_rel_increase | max_rel_decrease | max_abs_decrease | floor | ceiling
    ("ttft_p95_ms", "max_rel_increase", 0.20),
    ("e2e_p95_s", "max_rel_increase", 0.20),
    ("goodput_rps", "max_rel_decrease", 0.10),
    ("micro_f1", "max_abs_decrease", 0.02),
    ("json_validity_pct", "floor", 98.0),
    ("error_rate_pct", "ceiling", 1.0),
    ("slo_attainment_pct", "floor", 95.0),
]


def run(cmd: list[str]) -> None:
    print("[perf-check]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def measure(args: argparse.Namespace) -> dict:
    out = Path(args.work_dir)
    run(
        [
            sys.executable, "-m", "bench.run", "--exp", "G1", "--config", args.config,
            "--workload", "W2", "--levels", f"constant:{args.rate}", "--json-schema",
            "--max-seconds", "120", "--max-requests", "100000", "--tag", "gate",
            "--server-url", args.server_url, "--out", str(out),
        ]
    )  # fmt: skip
    summary = sorted(out.rglob("G1-gate-*/summary.json"), key=lambda p: p.stat().st_mtime)[-1]
    s = json.loads(summary.read_text(encoding="utf-8"))
    run(
        [
            sys.executable, "-m", "eval.run_extraction_eval", "--exp", "G1", "--tag", "gate",
            "--model", args.model, "--server-url", args.server_url, "--split", "dev",
            "--json-schema", "--out", str(out / "eval"),
        ]
    )  # fmt: skip
    a = json.loads((out / "eval" / "G1-gate" / "extraction_summary.json").read_text("utf-8"))
    return {
        "run_dir": str(summary.parent),
        "config": args.config,
        "rate": args.rate,
        "ttft_p95_ms": s.get("ttft_p95_ms"),
        "e2e_p95_s": s.get("e2e_p95_s"),
        "goodput_rps": s.get("goodput_rps"),
        "slo_attainment_pct": s.get("slo_attainment_pct"),
        "error_rate_pct": s.get("error_rate_pct"),
        "micro_f1": a["micro_f1"],
        "json_validity_pct": round(100 * a["json_validity_rate"], 2),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def compare(cur: dict, base: dict) -> list[tuple[str, str, object, object, bool]]:
    rows = []
    for metric, kind, tol in CHECKS:
        c, b = cur.get(metric), base.get(metric)
        if c is None:
            rows.append((metric, kind, b, c, False))
            continue
        if kind == "max_rel_increase":
            ok = b is None or c <= b * (1 + tol)
        elif kind == "max_rel_decrease":
            ok = b is None or c >= b * (1 - tol)
        elif kind == "max_abs_decrease":
            ok = b is None or c >= b - tol
        elif kind == "floor":
            ok = c >= tol
        else:
            ok = c <= tol
        rows.append((metric, f"{kind} {tol:g}", b, c, ok))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--baseline", default="bench/baselines/g1.json")
    p.add_argument("--config", default="configs/serve/l1.yaml")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--rate", type=float, default=1.0, help="Constant request rate (req/s)")
    p.add_argument("--server-url", default="http://localhost:8000")
    p.add_argument("--work-dir", default="bench/results/_gate")
    p.add_argument("--update-baseline", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ✅/❌ on Windows consoles

    cur = measure(args)
    base_path = ROOT / args.baseline
    if args.update_baseline or not base_path.exists():
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[perf-check] baseline written: {base_path}")
        return 0
    base = json.loads(base_path.read_text(encoding="utf-8"))
    rows = compare(cur, base)
    print("\n| metric | rule | baseline | current | pass |\n|---|---|---|---|---|")
    for m, rule, b, c, ok in rows:
        print(f"| {m} | {rule} | {b} | {c} | {'✅' if ok else '❌'} |")
    failed = [r for r in rows if not r[4]]
    print(f"\n[perf-check] {'PASS' if not failed else 'FAIL: ' + ', '.join(r[0] for r in failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
