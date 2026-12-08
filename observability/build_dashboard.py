"""Generate observability/grafana/dashboards/vllm.json (V1 metric names, docs/metrics.md)."""

from __future__ import annotations

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prom"}
PANELS = [
    # title, unit, [(expr, legend)], (w, h)
    ("KV cache usage", "percentunit", [("vllm:kv_cache_usage_perc", "KV used")]),
    (
        "Requests running / waiting",
        "short",
        [("vllm:num_requests_running", "running"), ("vllm:num_requests_waiting", "waiting")],
    ),
    (
        "TTFT p50 / p95",
        "s",
        [
            (
                "histogram_quantile(0.5, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))",
                "p50",
            ),
            (
                "histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))",
                "p95",
            ),
        ],
    ),
    (
        "ITL p50 / p95",
        "s",
        [
            (
                "histogram_quantile(0.5, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[1m])))",
                "p50",
            ),
            (
                "histogram_quantile(0.95, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[1m])))",
                "p95",
            ),
        ],
    ),
    (
        "Token throughput",
        "short",
        [
            ("rate(vllm:generation_tokens_total[1m])", "output tok/s"),
            ("rate(vllm:prompt_tokens_total[1m])", "prompt tok/s"),
        ],
    ),
    (
        "E2E latency p95 / queue time p95",
        "s",
        [
            (
                "histogram_quantile(0.95, sum by (le) (rate(vllm:e2e_request_latency_seconds_bucket[1m])))",
                "e2e p95",
            ),
            (
                "histogram_quantile(0.95, sum by (le) (rate(vllm:request_queue_time_seconds_bucket[1m])))",
                "queue p95",
            ),
        ],
    ),
    ("Preemptions / min", "short", [("rate(vllm:num_preemptions_total[1m]) * 60", "preemptions")]),
    (
        "Prefix-cache hit rate",
        "percentunit",
        [
            (
                "rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])",
                "hit rate",
            )
        ],
    ),
    (
        "/extract outcomes / min",
        "short",
        [("sum by (outcome) (rate(extract_requests_total[1m])) * 60", "{{outcome}}")],
    ),
    (
        "/extract latency p95",
        "s",
        [
            (
                "histogram_quantile(0.95, sum by (le) (rate(extract_latency_seconds_bucket[5m])))",
                "p95",
            )
        ],
    ),
]


def panel(i: int, title: str, unit: str, targets: list[tuple[str, str]]) -> dict:
    return {
        "id": i + 1,
        "type": "timeseries",
        "title": title,
        "datasource": DS,
        "gridPos": {"x": (i % 2) * 12, "y": (i // 2) * 8, "w": 12, "h": 8},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "targets": [
            {"refId": chr(65 + j), "datasource": DS, "expr": e, "legendFormat": leg}
            for j, (e, leg) in enumerate(targets)
        ],
    }


dash = {
    "uid": "turboserve-vllm",
    "title": "TurboServe-8G · vLLM on RTX 2060 Super",
    "schemaVersion": 39,
    "time": {"from": "now-30m", "to": "now"},
    "refresh": "5s",
    "panels": [panel(i, *p) for i, p in enumerate(PANELS)],
}
out = Path(__file__).parent / "grafana" / "dashboards" / "vllm.json"
out.write_text(json.dumps(dash, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {out} ({len(PANELS)} panels)")
