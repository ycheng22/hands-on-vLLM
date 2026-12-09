"""Render the Grafana dashboard's key queries from Prometheus to a PNG (no browser needed).

    uv run --group analysis python -m analysis.prom_snapshot --minutes 15 --out docs/demo/prometheus_panels.png

Uses the same PromQL as observability/grafana/dashboards/vllm.json, via /api/v1/query_range.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"]
Q = "histogram_quantile({q}, sum by (le) (rate({m}_bucket[1m])))"
PANELS = [
    (
        "Requests running / waiting",
        "",
        [("running", "vllm:num_requests_running"), ("waiting", "vllm:num_requests_waiting")],
    ),
    ("KV cache usage", "%", [("KV used", "vllm:kv_cache_usage_perc * 100")]),
    (
        "Latency p95",
        "s",
        [
            ("TTFT", Q.format(q=0.95, m="vllm:time_to_first_token_seconds")),
            ("E2E", Q.format(q=0.95, m="vllm:e2e_request_latency_seconds")),
        ],
    ),
    (
        "ITL p50 / p95",
        "ms",
        [
            ("p50", Q.format(q=0.5, m="vllm:inter_token_latency_seconds") + " * 1000"),
            ("p95", Q.format(q=0.95, m="vllm:inter_token_latency_seconds") + " * 1000"),
        ],
    ),
    ("Generated tokens / s", "tok/s", [("output", "rate(vllm:generation_tokens_total[1m])")]),
    (
        "/extract outcomes / min",
        "req/min",
        [("ok", 'sum(rate(extract_requests_total{outcome="ok"}[1m])) * 60')],
    ),
]


def query_range(base: str, expr: str, start: float, end: float, step: int) -> list:
    qs = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{base}/api/v1/query_range?{qs}", timeout=10) as r:
        res = json.load(r)["data"]["result"]
    if not res:
        return []
    return [(datetime.fromtimestamp(float(t)), float(v)) for t, v in res[0]["values"] if v != "NaN"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prometheus", default="http://localhost:9090")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--end-ago", type=float, default=0, help="End the window N minutes ago")
    p.add_argument("--out", type=Path, default=Path("docs/demo/prometheus_panels.png"))
    args = p.parse_args(argv)
    end = time.time() - args.end_ago * 60
    start = end - args.minutes * 60
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for ax, (title, unit, series) in zip(axes.flat, PANELS, strict=True):
        for i, (label, expr) in enumerate(series):
            pts = query_range(args.prometheus, expr, start, end, args.step)
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(xs, ys, lw=2, color=COLORS[i], label=label)
        ax.set_title(title + (f" ({unit})" if unit else ""), fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        if len(series) > 1:
            ax.legend(fontsize=8, frameon=False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle(
        "make up: Prometheus scraping vLLM + /extract (dashboard queries, 80 /extract requests through the container)"
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
