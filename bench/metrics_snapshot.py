"""vLLM /metrics capture: before/after snapshots for counter diffs, plus a 1 s gauge poller.

Run values come from counter differences (after - before), never lifetime totals.
Gauges (KV usage, running/waiting) need a time series to find peaks and queue growth.
Metric names: docs/metrics.md (vLLM 0.32 V1).
"""

from __future__ import annotations

import csv
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")

# Counters / histogram parts diffed per run -> summary field.
COUNTERS = {
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits",
    "vllm:spec_decode_num_drafts_total": "spec_drafts",
    "vllm:spec_decode_num_draft_tokens_total": "spec_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "spec_accepted_tokens",
    "vllm:prompt_tokens_total": "server_prompt_tokens",
    "vllm:generation_tokens_total": "server_generation_tokens",
    "vllm:request_success_total": "server_requests_ok",
    "vllm:request_queue_time_seconds_sum": "queue_time_sum_s",
    "vllm:request_queue_time_seconds_count": "queue_time_count",
}
GAUGES = {
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
}


def fetch_metrics(base_url: str, timeout_s: float = 5.0) -> dict[str, float] | None:
    """Return {metric_name: value summed over label sets}, or None if unavailable."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=timeout_s) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m or not m.group(1).startswith("vllm:"):
            continue
        name, labels, raw = m.groups()
        if name.endswith("_bucket"):
            continue  # buckets are not needed for run diffs; keeps snapshots small
        try:
            value = float(raw)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + value
    return out


def diff_counters(before: dict[str, float] | None, after: dict[str, float] | None) -> dict:
    """Per-run counter deltas plus derived rates. Missing metrics stay None."""
    res: dict[str, Any] = dict.fromkeys(COUNTERS.values())
    if before is None or after is None:
        return res
    for name, key in COUNTERS.items():
        if name in after:
            res[key] = after[name] - before.get(name, 0.0)
    q, h = res["prefix_cache_queries"], res["prefix_cache_hits"]
    res["prefix_cache_hit_rate"] = round(h / q, 4) if q else None
    drafts, dt, acc = res["spec_drafts"], res["spec_draft_tokens"], res["spec_accepted_tokens"]
    res["spec_acceptance_rate"] = round(acc / dt, 4) if dt else None
    res["spec_mean_accepted_len"] = round(acc / drafts + 1, 3) if drafts else None
    n = res["queue_time_count"]
    res["mean_queue_time_ms"] = round(1000 * res["queue_time_sum_s"] / n, 2) if n else None
    return res


class MetricsPoller:
    """Background thread sampling vLLM gauges every `interval_s` into a CSV."""

    def __init__(self, base_url: str, out_csv: Path, interval_s: float = 1.0) -> None:
        self.base_url, self.out_csv, self.interval_s = base_url, out_csv, interval_s
        self.rows: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            snap = fetch_metrics(self.base_url, timeout_s=2.0)
            if snap is not None:
                row = {"t_s": round(time.time() - t0, 2)}
                row.update({k: snap.get(n) for n, k in GAUGES.items()})
                self.rows.append(row)
            self._stop.wait(self.interval_s)

    def start(self) -> MetricsPoller:
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5)
        fields = ["t_s", *GAUGES.values()]
        with self.out_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        def peak(key: str) -> float | None:
            xs = [r[key] for r in self.rows if r.get(key) is not None]
            return max(xs) if xs else None

        kv = peak("kv_cache_usage")
        return {
            "peak_kv_usage_pct": round(100 * kv, 2) if kv is not None else None,
            "peak_running": peak("running"),
            "peak_waiting": peak("waiting"),
            "waiting_slope_per_s": self._waiting_slope(),
            "metrics_samples": len(self.rows),
        }

    def _waiting_slope(self) -> float | None:
        """Least-squares slope of the waiting queue; > 0 over a long run means overload."""
        pts = [(r["t_s"], r["waiting"]) for r in self.rows if r.get("waiting") is not None]
        if len(pts) < 3:
            return None
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        den = sum((p[0] - mx) ** 2 for p in pts)
        if den == 0:
            return None
        return round(sum((p[0] - mx) * (p[1] - my) for p in pts) / den, 4)
