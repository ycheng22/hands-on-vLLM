"""Per-request SLO checks, goodput, and the summary.json statistics.

Conventions (GuideLLM's, see docs/metrics.md):
  ITL  = (E2E - TTFT) / (output_tokens - 1)
  Goodput = requests meeting every applicable deadline at once / measured wall time.
Thresholds are compared with <=, so a request exactly at the limit passes.
"""

from __future__ import annotations

import math
from typing import Any

from bench.config import SLOConfig


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (same as numpy's default). q in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _le(value: float | None, limit: float | None) -> bool | None:
    if limit is None:
        return None  # not gated for this workload
    if value is None:
        return False
    return value <= limit


def evaluate_request_slo(request: dict[str, Any], slo: SLOConfig) -> dict[str, Any]:
    """Add slo_*_pass fields to a request record (in place) and return it."""
    ok = request.get("status") == "success"
    ttft = _le(request.get("ttft_ms"), slo.ttft_ms) if ok else False
    itl = _le(request.get("itl_ms"), slo.itl_ms) if ok else (None if slo.itl_ms is None else False)
    e2e = _le(request.get("e2e_s"), slo.e2e_s) if ok else False
    request["slo_ttft_pass"] = ttft
    request["slo_itl_pass"] = itl
    request["slo_e2e_pass"] = e2e
    request["slo_all_pass"] = ok and all(x is not False for x in (ttft, itl, e2e))
    return request


def compute_goodput(requests: list[dict[str, Any]], wall_time_s: float) -> float | None:
    if wall_time_s <= 0:
        return None
    return sum(1 for r in requests if r.get("slo_all_pass")) / wall_time_s


def _round(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(x, nd)


def compute_summary(
    requests: list[dict[str, Any]], slo: SLOConfig, wall_time_s: float
) -> dict[str, Any]:
    """Latency percentiles, throughput, goodput, error rate, and the SLO verdict."""
    for r in requests:
        evaluate_request_slo(r, slo)
    ok = [r for r in requests if r.get("status") == "success"]
    total = len(requests)

    def col(key: str) -> list[float]:
        return [r[key] for r in ok if r.get(key) is not None]

    ttft, itl, e2e = col("ttft_ms"), col("itl_ms"), col("e2e_s")
    out_tokens = sum(r.get("output_tokens") or 0 for r in ok)
    in_tokens = sum(r.get("input_tokens") or 0 for r in ok)
    error_rate = 100.0 * (total - len(ok)) / total if total else None

    s: dict[str, Any] = {"requests_total": total, "requests_ok": len(ok)}
    for name, xs, nd in (("ttft", ttft, "ms"), ("itl", itl, "ms"), ("e2e", e2e, "s")):
        for q in (50, 95, 99):
            s[f"{name}_p{q}_{nd}"] = _round(percentile(xs, q), 3 if nd == "s" else 2)
    s["mean_output_tokens"] = _round(out_tokens / len(ok), 1) if ok else None
    s["mean_input_tokens"] = _round(in_tokens / len(ok), 1) if ok else None
    if wall_time_s > 0:
        s["output_tokens_per_s"] = _round(out_tokens / wall_time_s)
        s["total_tokens_per_s"] = _round((out_tokens + in_tokens) / wall_time_s)
        s["request_throughput_rps"] = _round(len(ok) / wall_time_s, 3)
    else:
        s["output_tokens_per_s"] = s["total_tokens_per_s"] = s["request_throughput_rps"] = None
    s["goodput_rps"] = _round(compute_goodput(requests, wall_time_s), 3)
    s["slo_attainment_pct"] = _round(
        100.0 * sum(1 for r in requests if r["slo_all_pass"]) / total if total else None
    )
    s["error_rate_pct"] = _round(error_rate)

    # p95 verdict: only the deadlines defined for this workload, plus the error budget.
    checks = [
        _le(s["ttft_p95_ms"], slo.ttft_ms),
        _le(s["itl_p95_ms"], slo.itl_ms),
        _le(s["e2e_p95_s"], slo.e2e_s),
        _le(error_rate, slo.error_rate_max_pct - 1e-9) if error_rate is not None else False,
    ]
    s["slo_name"] = slo.name
    s["slo_pass"] = bool(ok) and all(c is not False for c in checks)
    return s
