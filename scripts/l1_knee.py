"""Print the highest nominal Poisson rate at which every lower L1 sweep point passes SLO v1.

    python -m scripts.l1_knee --workload W2          # -> 0.2 (or "none")

Reads `L1-<workload>-poisson<rate>-r1/summary.json` sweep points under bench/results.
Used by bench/sessions/ms6_confirm.sh to pick the rate it confirms with 3 reps.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workload", required=True)
    p.add_argument("--results-dir", default="bench/results/2060_super")
    args = p.parse_args(argv)

    pattern = re.compile(rf"^L1-{args.workload}-poisson([\d.]+)-r1$")
    points = []
    for path in Path(args.results_dir).rglob("summary.json"):
        m = pattern.match(path.parent.name)
        if m:
            s = json.loads(path.read_text(encoding="utf-8"))
            ok = s.get("slo_pass") and (s.get("waiting_slope_per_s") or 0) < 0.05
            points.append((float(m.group(1)), bool(ok)))
    best = None
    for rate, ok in sorted(points):
        if not ok:
            break
        best = rate
    print("none" if best is None else f"{best:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
