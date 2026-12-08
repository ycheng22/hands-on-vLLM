"""Aggregate benchmark run summaries into one tidy table.

Scans ``<results-dir>/<hardware>/<date>/<run_id>/summary.json`` and prints a
markdown table (and optionally writes CSV). Stdlib only.

    python -m analysis.aggregate --results-dir bench/results --exp B2 --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

DEFAULT_COLUMNS = [
    "run_id",
    "workload",
    "load_level",
    "requests_ok",
    "requests_total",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "e2e_p95_s",
    "output_tokens_per_s",
    "request_throughput_rps",
    "goodput_rps",
    "slo_attainment_pct",
    "peak_vram_mib",
    "peak_kv_usage_pct",
    "preemptions",
    "slo_pass",
]


def load_summaries(results_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(results_dir.rglob("summary.json")):
        if any(part.startswith("_") for part in path.relative_to(results_dir).parts):
            continue  # _invalid/, _gate/, _logs/
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aggregate] skip {path}: {exc}", file=sys.stderr)
            continue
        rel = path.parent.relative_to(results_dir).parts
        data.setdefault("hardware_dir", rel[0] if len(rel) >= 3 else "")
        data["date"] = rel[1] if len(rel) >= 3 else ""
        data["run_dir"] = str(path.parent)
        rows.append(data)
    return rows


def filter_rows(
    rows: list[dict], exp: list[str] | None, hardware: str | None, date: str | None
) -> list[dict]:
    out = []
    for r in rows:
        if exp and r.get("experiment_id") not in exp:
            continue
        if hardware and hardware not in (r.get("hardware_dir", ""), r.get("hardware", "")):
            continue
        if date and r.get("date") != date:
            continue
        out.append(r)
    return out


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "✅" if value else "❌"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:.0f}"
        if abs(value) >= 10:
            return f"{value:.1f}"
        return f"{value:.3g}" if value else "0"
    return str(value)


def to_markdown(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and not isinstance(v, (dict, list)):
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", default="bench/results", type=Path)
    p.add_argument("--exp", action="append", help="Experiment id filter (repeatable)")
    p.add_argument("--hardware", help="Hardware dir/label filter, e.g. rtx2060s")
    p.add_argument("--date", help="Run date filter, YYYY-MM-DD")
    p.add_argument("--columns", help="Comma-separated column list for the markdown table")
    p.add_argument("--csv", type=Path, help="Also write all scalar fields to this CSV")
    p.add_argument("--include-smoke", action="store_true", help="Keep *-smoke runs")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ✅/❌ on Windows consoles

    rows = filter_rows(load_summaries(args.results_dir), args.exp, args.hardware, args.date)
    if not args.include_smoke:
        rows = [r for r in rows if not str(r.get("run_id", "")).endswith("-smoke")]
    rows.sort(key=lambda r: (r.get("experiment_id", ""), r.get("date", ""), r.get("run_id", "")))
    if not rows:
        print("[aggregate] no matching summary.json files", file=sys.stderr)
        return 1

    columns = args.columns.split(",") if args.columns else DEFAULT_COLUMNS
    print(to_markdown(rows, columns))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\n[aggregate] wrote {len(rows)} rows to {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
