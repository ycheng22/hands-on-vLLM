"""End-to-end check of the /extract service: N dev documents through the app, scored vs gold.

    python -m scripts.extract_smoke --app-url http://localhost:8080 --num 20

Needs the app (`make app`) and vLLM running. Writes eval/results/extract_service/summary.json
with HTTP status counts, first-attempt validity, latency percentiles and micro-F1, and checks
that /health is ok and /metrics exposes the app counters.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from data.scorer import score_batch


def post(url: str, payload: dict, api_key: str | None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, {"detail": exc.read().decode(errors="replace")[:300]}


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--app-url", default="http://localhost:8080")
    p.add_argument("--data-dir", default="data/generated")
    p.add_argument("--split", default="dev")
    p.add_argument("--num", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--api-key")
    p.add_argument("--out", default="eval/results/extract_service")
    args = p.parse_args(argv)

    base = args.app_url.rstrip("/")
    with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
        health = json.loads(resp.read())
    rows = [
        json.loads(x)
        for x in (Path(args.data_dir) / args.split / "data.jsonl").read_text("utf-8").splitlines()
    ][: args.num]

    t0 = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(
            pool.map(lambda r: post(f"{base}/extract", {"text": r["text"]}, args.api_key), rows)
        )
    wall = time.time() - t0

    ok = [(r, body) for r, (code, body) in zip(rows, results, strict=True) if code == 200]
    batch = score_batch([json.dumps(b["document"]) for _, b in ok], [r["label"] for r, _ in ok])
    latencies = [b["latency_s"] for _, b in ok]
    codes: dict[str, int] = {}
    for code, _ in results:
        codes[str(code)] = codes.get(str(code), 0) + 1
    with urllib.request.urlopen(f"{base}/metrics", timeout=10) as resp:
        metrics_text = resp.read().decode()

    summary = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "app_url": base,
        "health": health,
        "split": args.split,
        "n": len(rows),
        "status_counts": codes,
        "success_rate": round(len(ok) / len(rows), 4) if rows else None,
        "first_attempt_valid_rate": round(sum(b["attempts"] == 1 for _, b in ok) / len(rows), 4),
        "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_s": pct(latencies, 0.95),
        "micro_f1": round(batch.micro_f1, 4) if ok else None,
        "wall_time_s": round(wall, 1),
        "metrics_exposed": all(
            m in metrics_text for m in ("extract_requests_total", "extract_attempts_total")
        ),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[extract-smoke]", json.dumps(summary))
    return 0 if summary["success_rate"] == 1.0 and health.get("vllm") else 1


if __name__ == "__main__":
    raise SystemExit(main())
