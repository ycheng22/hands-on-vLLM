"""Seeded synthetic travel-document generator.

Usage:
    uv run python -m data.generator --seed 42 --out data/generated/
    uv run python -m data.generator --seed 42 --out data/generated/ --smoke

Each sample gets its own RNG seeded from (seed, split, index), so output is deterministic and
independent of generation order. Output per split: documents/*.txt, labels/*.json,
data.jsonl (id, family, text, label), manifest.json. Plus split_hashes.json at the root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import string
from datetime import date, datetime, timedelta
from pathlib import Path

from data.schema import TravelDocument
from data.splits import LAYOUT_SPLITS, SPLITS, check_isolation, write_split_hashes
from data.templates import LAYOUTS, Record, Style
from data.vocab import (
    AIRLINES,
    AIRPORTS,
    CAR_CLASSES,
    CAR_PROVIDERS,
    CURRENCIES,
    FIRST_NAMES,
    HOTELS,
    LAST_NAMES,
    NEWSLETTER_TOPICS,
    ROOM_TYPES,
)

DOC_TYPE_WEIGHTS = {"flight": 0.35, "hotel": 0.30, "car_rental": 0.25, "other": 0.10}
PNR_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
YEAR_START = date(2027, 1, 1)


def _write(path: Path, text: str) -> None:
    """LF line endings on every OS, so split hashes match on Windows and WSL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# --------------------------------------------------------------------------- record builders


def _travelers(rng: random.Random, n: int) -> list[tuple[str, str]]:
    firsts = rng.sample(FIRST_NAMES, n)
    return [(f, rng.choice(LAST_NAMES)) for f in firsts]


def _price(rng: random.Random, base_usd: float) -> dict:
    code = rng.choice(CURRENCIES)[0]
    scale = 150 if code == "JPY" else 1
    base = round(base_usd * scale, 0 if code == "JPY" else 2)
    tax = round(base * rng.uniform(0.06, 0.18), 0 if code == "JPY" else 2)
    return {"base": base, "tax": tax, "amount": round(base + tax, 2), "currency": code}


def _clock(rng: random.Random, day: date, lo: int, hi: int) -> datetime:
    return datetime(day.year, day.month, day.day, rng.randint(lo, hi), rng.randrange(0, 60, 5))


def _ref_display(rng: random.Random, ref: str) -> str:
    if len(ref) >= 6 and "-" not in ref and rng.random() < 0.3:
        mid = len(ref) // 2
        return f"{ref[:mid]} {ref[mid:]}"  # normalization must strip the space
    return ref


def build_record(rng: random.Random, doc_type: str) -> Record:
    start = YEAR_START + timedelta(days=rng.randint(0, 364))
    rec = Record(doc_type=doc_type)
    ex = rec.extras
    ex["fee"] = float(rng.randint(15, 60))
    ex["card"] = f"{rng.randint(0, 9999):04d}"

    if doc_type == "flight":
        airline, code = rng.choice(AIRLINES)
        rec.provider = airline
        rec.travelers = _travelers(rng, rng.choices([1, 2, 3, 4], [50, 30, 12, 8])[0])
        rec.booking_reference = "".join(rng.choices(PNR_CHARS, k=6))
        legs = rng.choices([1, 2, 3], [60, 30, 10])[0]
        airports = rng.sample(AIRPORTS, legs + 1)
        depart = _clock(rng, start, 5, 22)
        for i in range(legs):
            arrive = depart + timedelta(minutes=rng.randrange(60, 13 * 60, 5))
            number = f"{code}{rng.randint(10, 9999)}"
            display = f"{code} {number[2:]}" if rng.random() < 0.4 else number
            rec.segments.append({
                "flight_number": number, "display_fn": display, "origin": airports[i],
                "destination": airports[i + 1], "depart": depart, "arrive": arrive,
            })  # fmt: skip
            depart = arrive + timedelta(minutes=rng.randrange(60, 5 * 60, 5))
        ex["fake_price"] = _price(rng, 300)
        price = _price(rng, rng.uniform(120, 1400) * len(rec.travelers))
    elif doc_type == "hotel":
        rec.provider = rng.choice(HOTELS)
        rec.travelers = _travelers(rng, rng.choices([1, 2, 3], [55, 35, 10])[0])
        rec.booking_reference = str(rng.randint(10_000_000, 99_999_999))
        nights = rng.randint(1, 7)
        city = rng.choice(AIRPORTS)[1]
        rec.stay = {"start": start, "end": start + timedelta(days=nights), "city": city}
        ex.update(nights=nights, room=rng.choice(ROOM_TYPES), city_display=city)
        ex["fake_price"] = _price(rng, 100)
        price = _price(rng, rng.uniform(90, 420) * nights)
    elif doc_type == "car_rental":
        provider = rng.choice(CAR_PROVIDERS)
        rec.provider = provider
        rec.travelers = _travelers(rng, rng.choices([1, 2], [80, 20])[0])
        initials = "".join(w[0] for w in provider.split()[:2]).upper()
        rec.booking_reference = f"{initials}-{rng.randint(100_000, 999_999)}"
        days = rng.randint(1, 10)
        city = rng.choice(AIRPORTS)[1]
        pickup = _clock(rng, start, 7, 20)
        ret = _clock(rng, start + timedelta(days=days), 7, 20)
        rec.stay = {"start": pickup.date(), "end": ret.date(), "city": city}
        ex.update(pickup=pickup, **{"return": ret}, car=rng.choice(CAR_CLASSES), city_display=city)
        ex["fake_price"] = _price(rng, 50)
        price = _price(rng, rng.uniform(35, 140) * days)
    else:  # deliberate negative: mentions brands, cities, dates, money; holds no booking
        ex.update(
            brand=rng.choice([a for a, _ in AIRLINES] + HOTELS),
            topic=rng.choice(NEWSLETTER_TOPICS),
            pct=rng.choice([10, 15, 20, 25, 30]),
            code="".join(rng.choices(string.digits, k=6)),
            pts=rng.randint(1_000, 90_000),
            earned=rng.randint(100, 5_000),
            city_display=rng.choice(AIRPORTS)[1],
            adv_start=start,
            adv_end=start + timedelta(days=rng.randint(2, 30)),
            fake_price=_price(rng, rng.uniform(40, 400)),
        )
        return rec

    if rng.random() < 0.10:
        rec.booking_reference = None
    if rng.random() < 0.85:
        rec.price = price
    if rec.booking_reference:
        ex["ref_display"] = _ref_display(rng, rec.booking_reference)
    return rec


def build_style(rng: random.Random, doc_type: str) -> Style:
    names = ["first_last", "last_comma_first"] + (["airline"] if doc_type == "flight" else [])
    return Style(
        date=rng.choice(["iso", "dmy_text", "mdy_text", "weekday", "dot"]),
        time=rng.choice(["24h", "12h", "compact"]),
        money=rng.choice(["code_first", "code_last", "symbol"]),
        name=rng.choice(names),
        noise=0.04 if rng.random() < 0.2 else 0.0,
    )


# --------------------------------------------------------------------------- generation


def generate_sample(seed: int, split: str, index: int) -> dict:
    rng = random.Random(f"{seed}:{split}:{index}")
    doc_type = rng.choices(list(DOC_TYPE_WEIGHTS), list(DOC_TYPE_WEIGHTS.values()))[0]
    layout = rng.choice(sorted(lay for lay, sp in LAYOUT_SPLITS.items() if sp == split))
    rec = build_record(rng, doc_type)
    style = build_style(rng, doc_type)
    text = LAYOUTS[layout](rec, rng, style)
    # Gold is stored normalized: validating it here also proves every label is schema-valid.
    label = TravelDocument.model_validate(rec.to_label()).model_dump(mode="json")
    return {
        "id": f"{split}-{index:04d}",
        "template_family": f"{doc_type}_{layout}",
        "doc_type": doc_type,
        "layout": layout,
        "noisy": style.noise > 0,
        "text": text,
        "label": label,
    }


def generate(seed: int, out: Path, counts: dict[str, int]) -> dict[str, str]:
    check_isolation()
    for split in SPLITS:
        split_dir = out / split
        if split_dir.exists():
            shutil.rmtree(split_dir)  # idempotent: stale samples never linger
        samples = [generate_sample(seed, split, i) for i in range(counts[split])]
        for s in samples:
            _write(split_dir / "documents" / f"{s['id']}.txt", s["text"] + "\n")
            _write(split_dir / "labels" / f"{s['id']}.json", json.dumps(s["label"], indent=2))
        _write(
            split_dir / "data.jsonl",
            "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples),
        )
        manifest = {
            "split": split,
            "seed": seed,
            "count": len(samples),
            "samples": [
                {
                    "id": s["id"],
                    "template_family": s["template_family"],
                    "doc_type": s["doc_type"],
                    "noisy": s["noisy"],
                    "text_sha256": hashlib.sha256(s["text"].encode()).hexdigest(),
                }
                for s in samples
            ],
        }
        _write(split_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return write_split_hashes(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/generated"))
    parser.add_argument("--num-calibration", type=int, default=256)
    parser.add_argument("--num-dev", type=int, default=50)
    parser.add_argument("--num-test", type=int, default=150)
    parser.add_argument("--smoke", action="store_true", help="10 samples total")
    args = parser.parse_args()

    counts = (
        {"calibration": 4, "dev": 3, "test": 3}
        if args.smoke
        else {"calibration": args.num_calibration, "dev": args.num_dev, "test": args.num_test}
    )
    hashes = generate(args.seed, args.out, counts)
    for split, h in hashes.items():
        print(f"{split:<12} {counts[split]:>4} samples  sha256 {h[:16]}")


if __name__ == "__main__":
    main()
