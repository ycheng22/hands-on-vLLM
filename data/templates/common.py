"""Shared rendering helpers: value formats, OCR-style noise, and template filling."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import date, datetime

from data.vocab import CURRENCIES

_PLACEHOLDER = re.compile(r"(\{[a-z_0-9]+\})")


@dataclass
class Style:
    """Per-sample surface variation. Applied in every split, so difficulty stays comparable."""

    date: str = "iso"  # iso | dmy_text | mdy_text | weekday | dot
    time: str = "24h"  # 24h | 12h | compact
    money: str = "code_first"  # code_first | code_last | symbol
    name: str = "first_last"  # first_last | last_comma_first | airline
    noise: float = 0.0  # character noise rate on literal (non-value) text


@dataclass
class Record:
    """Ground truth for one document. Renderers read it; `to_label()` turns it into gold."""

    doc_type: str
    booking_reference: str | None = None
    travelers: list[tuple[str, str]] = field(default_factory=list)
    provider: str | None = None
    segments: list[dict] = field(default_factory=list)
    stay: dict | None = None
    price: dict | None = None
    extras: dict = field(default_factory=dict)

    def to_label(self) -> dict:
        return {
            "doc_type": self.doc_type,
            "booking_reference": self.booking_reference,
            "traveler_names": [f"{f} {last}" for f, last in self.travelers],
            "provider": self.provider,
            "segments": [
                {
                    "flight_number": s["flight_number"],
                    "origin_iata": s["origin"][0],
                    "destination_iata": s["destination"][0],
                    "depart_local": s["depart"].strftime("%Y-%m-%dT%H:%M"),
                    "arrive_local": s["arrive"].strftime("%Y-%m-%dT%H:%M"),
                }
                for s in self.segments
            ],
            "stay": (
                {
                    "check_in_date": self.stay["start"].isoformat(),
                    "check_out_date": self.stay["end"].isoformat(),
                    "city": self.stay["city"],
                }
                if self.stay
                else None
            ),
            "total_price": (
                {"amount": self.price["amount"], "currency": self.price["currency"]}
                if self.price
                else None
            ),
        }


def fmt_date(d: date, style: str) -> str:
    match style:
        case "dmy_text":
            return f"{d.day} {d:%b %Y}"
        case "mdy_text":
            return f"{d:%B} {d.day}, {d.year}"
        case "weekday":
            return f"{d:%a}, {d.day} {d:%b %Y}"
        case "dot":
            return f"{d:%d.%m.%Y}"
        case "dmy_slash":
            return f"{d:%d/%m/%Y}"
        case _:
            return d.isoformat()


def fmt_time(t: datetime, style: str) -> str:
    match style:
        case "12h":
            return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"
        case "compact":
            return f"{t:%H%M}h"
        case _:
            return f"{t:%H:%M}"


def fmt_money(amount: float, currency: str, style: str) -> str:
    _, symbol, decimals = next(c for c in CURRENCIES if c[0] == currency)
    digits = f"{amount:,.0f}" if currency == "JPY" else f"{amount:,.2f}"
    if decimals == "comma":  # 1,234.50 -> 1.234,50
        digits = digits.translate(str.maketrans(",.", ".,"))
    if style == "symbol" and symbol:
        return f"{digits} {symbol}" if decimals == "comma" else f"{symbol}{digits}"
    if style == "code_last":
        return f"{digits} {currency}"
    return f"{currency} {digits}"


def fmt_name(first: str, last: str, style: str) -> str:
    match style:
        case "last_comma_first":
            return f"{last}, {first}"
        case "airline":
            return f"{last.upper()}/{first.upper()}"
        case _:
            return f"{first} {last}"


def _noisy(text: str, rng: random.Random, rate: float) -> str:
    """OCR-like damage: confusable swaps, dropped and doubled characters."""
    if rate <= 0:
        return text
    swaps = {"o": "0", "l": "1", "e": "c", "a": "o", "i": "l", "s": "5", "m": "rn"}
    out = []
    for ch in text:
        r = rng.random()
        if r < rate / 3 and ch.lower() in swaps:
            out.append(swaps[ch.lower()])
        elif r < 2 * rate / 3 and ch.isalpha():
            continue
        elif r < rate and ch.isalpha():
            out.append(ch * 2)
        else:
            out.append(ch)
    return "".join(out)


def fill(tpl: str, rng: random.Random, style: Style, **values: str) -> str:
    """Fill `{name}` placeholders. Noise touches only literal text, never values,
    so the gold label always stays recoverable from the document."""
    parts = _PLACEHOLDER.split(tpl)
    out = []
    for part in parts:
        if _PLACEHOLDER.fullmatch(part):
            out.append(values[part[1:-1]])
        else:
            out.append(_noisy(part, rng, style.noise))
    return "".join(out)
