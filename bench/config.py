"""SLO thresholds, workload shapes, and load-level parsing for the benchmark harness.

Sources: implementation plan "SLO Targets" (SLO v1) and the measurement contract
(workloads W1-W5, warm-up, duration rules).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- SLOs


@dataclass(frozen=True)
class SLOConfig:
    """Per-request deadlines. A threshold of None means "recorded, not gated"."""

    name: str
    ttft_ms: float
    itl_ms: float | None
    e2e_s: float
    error_rate_max_pct: float = 1.0


SLO_V1 = {
    "chat": SLOConfig(name="chat", ttft_ms=500.0, itl_ms=60.0, e2e_s=16.0),
    "extraction": SLOConfig(name="extraction", ttft_ms=2000.0, itl_ms=None, e2e_s=8.0),
}

# ---------------------------------------------------------------------- workloads


@dataclass(frozen=True)
class Workload:
    """Request shape. `source` is "synthetic" (GuideLLM tokens) or "travel" (MS2 documents)."""

    id: str
    description: str
    slo: str
    source: str
    prompt_tokens: int
    output_tokens: int
    fixed_output: bool  # force output length (ignore_eos) so configs generate equal tokens


WORKLOADS = {
    "W1": Workload("W1", "Interactive chat", "chat", "synthetic", 256, 256, True),
    "W2": Workload("W2", "Travel-document extraction", "extraction", "travel", 920, 130, False),
    "W3": Workload("W3", "Shared ~1.3k-token prefix", "chat", "prefix", 1370, 64, True),
    "W4": Workload("W4", "Long context", "extraction", "synthetic", 3000, 128, True),
    "W5": Workload("W5", "Mixed 80% short / 20% long", "chat", "mixed", 800, 128, True),
}

# ---------------------------------------------------------------------- load levels


@dataclass(frozen=True)
class LoadLevel:
    """One GuideLLM sub-benchmark: synchronous, concurrent N, constant or poisson rate."""

    kind: str  # synchronous | concurrent | constant | poisson | offline
    value: float | None = None

    @property
    def label(self) -> str:
        if self.kind in ("synchronous", "offline"):
            return "sync" if self.kind == "synchronous" else "offline"
        if self.kind == "concurrent":
            return f"conc{int(self.value)}"
        return f"{self.kind}{self.value:g}"

    @property
    def offered_rate(self) -> float | None:
        return self.value if self.kind in ("constant", "poisson") else None

    def guidellm_profile(self) -> dict:
        if self.kind == "synchronous":
            return {"kind": "synchronous"}
        if self.kind == "concurrent":
            return {"kind": "concurrent", "streams": [int(self.value)]}
        return {"kind": self.kind, "rate": [float(self.value)]}


_LEVEL_RE = re.compile(r"^(sync|synchronous|conc|concurrent|constant|poisson):?([\d.]+)?$")


def parse_level(text: str) -> LoadLevel:
    """Parse "sync", "conc8", "concurrent:8", "constant:2", "poisson:1.5"."""
    m = _LEVEL_RE.match(text.strip().lower())
    if not m:
        raise ValueError(f"Unknown load level '{text}'")
    kind, value = m.group(1), m.group(2)
    if kind in ("sync", "synchronous"):
        return LoadLevel("synchronous")
    if value is None:
        raise ValueError(f"Load level '{text}' needs a number")
    if kind in ("conc", "concurrent"):
        return LoadLevel("concurrent", int(value))
    return LoadLevel(kind, float(value))


def levels_from_profile(load_profile: str) -> list[LoadLevel]:
    """Best-effort expansion of a registry `load_profile` string into load levels.

    "synchronous + concurrent 1-16" -> sync, conc1, conc2, conc4, conc8, conc16.
    Profiles that need an explicit choice (rates, sweeps) return [] and the
    caller must pass --levels.
    """
    levels: list[LoadLevel] = []
    text = load_profile.lower()
    if "synchronous" in text:
        levels.append(LoadLevel("synchronous"))
    m = re.search(r"concurrent (\d+)(?:-(\d+))?", text)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        n = lo
        while n <= hi:
            levels.append(LoadLevel("concurrent", n))
            n *= 2
    return levels


# ------------------------------------------------------------------- run protocol

WARMUP_REQUESTS = 20
SCREEN_SECONDS = 120  # measured traffic per level after warm-up
SCREEN_MAX_REQUESTS = 1000
SMOKE_REQUESTS = 20
SMOKE_SECONDS = 60
METRICS_POLL_S = 1.0
