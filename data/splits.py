"""Split assignment and content hashing.

Layouts, not samples, are assigned to splits. Every split still covers all four doc types,
but test layouts are never seen in calibration (quantization) or dev (prompt tuning).

```
calibration: email, receipt    dev: sms    test: itinerary, voucher
```
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from data.templates import FAMILIES

SPLITS = ["calibration", "dev", "test"]

LAYOUT_SPLITS: dict[str, str] = {
    "email": "calibration",
    "receipt": "calibration",
    "sms": "dev",
    "itinerary": "test",
    "voucher": "test",
}


def families_for(split: str) -> list[str]:
    return [fam for fam, (_, layout) in FAMILIES.items() if LAYOUT_SPLITS[layout] == split]


def check_isolation() -> None:
    """Raise if any template family maps to more than one split."""
    seen: dict[str, str] = {}
    for split in SPLITS:
        for fam in families_for(split):
            if fam in seen:
                raise ValueError(f"Family {fam} in both {seen[fam]} and {split}")
            seen[fam] = split


def hash_split(split_dir: Path) -> str:
    """SHA-256 over every file in a split (sorted relative path + bytes)."""
    h = hashlib.sha256()
    for path in sorted(p for p in split_dir.rglob("*") if p.is_file()):
        h.update(path.relative_to(split_dir).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def write_split_hashes(out_dir: Path) -> dict[str, str]:
    hashes = {split: hash_split(out_dir / split) for split in SPLITS}
    with (out_dir / "split_hashes.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(hashes, indent=2) + "\n")
    return hashes
