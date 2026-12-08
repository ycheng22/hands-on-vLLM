"""Extraction scorer: JSON validity, schema validity, per-field F1, micro F1, exact match.

How a document is scored:

```
prediction text ──json.loads──► dict ──TravelDocument──► normalized doc ──► (path, value) pairs
gold label ─────────────────────────────TravelDocument──► normalized doc ──► (path, value) pairs
                                    TP = pred ∩ gold · FP = pred − gold · FN = gold − pred
```

- Every non-null leaf value is one pair, e.g. `("segments[1].origin_iata", "FRA")`.
- `traveler_names` is a set: order does not matter.
- `segments` align by position: itinerary order is part of the answer.
- A null that is correctly null adds no pair; a hallucinated value is an FP; a missed one is FN.
- Invalid JSON or schema → no predicted pairs, so every gold pair is FN. Failures stay in the
  denominator.
- Parsing is strict: callers must strip chat wrappers (e.g. `<think>` blocks) first, so the
  validity rate measures what the server actually returned (E2.5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from data.schema import TravelDocument

FIELDS = [
    "doc_type",
    "booking_reference",
    "traveler_names",
    "provider",
    "segments",
    "stay",
    "total_price",
]

Pair = tuple[str, str]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __iadd__(self, other: Counts) -> Counts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self

    @property
    def f1(self) -> float:
        """F1 = 2TP / (2TP + FP + FN). Both sides empty counts as agreement (1.0)."""
        denom = 2 * self.tp + self.fp + self.fn
        return 1.0 if denom == 0 else 2 * self.tp / denom


@dataclass
class ScoreResult:
    json_valid: bool
    schema_valid: bool
    per_field_f1: dict[str, float]
    micro_f1: float
    exact_match: bool
    error: str | None = None
    counts: dict[str, Counts] = field(default_factory=dict)


@dataclass
class BatchScoreResult:
    individual: list[ScoreResult]
    json_validity_rate: float
    schema_validity_rate: float
    micro_f1: float
    per_field_f1: dict[str, float]
    exact_match_rate: float

    def summary(self) -> dict:
        return {
            "n": len(self.individual),
            "json_validity_rate": self.json_validity_rate,
            "schema_validity_rate": self.schema_validity_rate,
            "micro_f1": self.micro_f1,
            "exact_match_rate": self.exact_match_rate,
            "per_field_f1": self.per_field_f1,
        }


def to_pairs(doc: TravelDocument) -> dict[str, set[Pair]]:
    """Flatten a normalized document into scoreable (path, value) pairs, grouped by field."""
    pairs: dict[str, set[Pair]] = {f: set() for f in FIELDS}
    pairs["doc_type"].add(("doc_type", doc.doc_type.value))
    if doc.booking_reference:
        pairs["booking_reference"].add(("booking_reference", doc.booking_reference))
    if doc.provider:
        pairs["provider"].add(("provider", doc.provider))
    pairs["traveler_names"] = {("traveler_names", n) for n in doc.traveler_names if n}
    for i, seg in enumerate(doc.segments):
        for key, value in seg.model_dump().items():
            pairs["segments"].add((f"segments[{i}].{key}", value))
    if doc.stay:
        for key, value in doc.stay.model_dump().items():
            pairs["stay"].add((f"stay.{key}", value))
    if doc.total_price:
        pairs["total_price"].add(("total_price.amount", f"{doc.total_price.amount:.2f}"))
        pairs["total_price"].add(("total_price.currency", doc.total_price.currency))
    return pairs


def parse_prediction(prediction: str | dict) -> tuple[bool, TravelDocument | None, str | None]:
    """Return (json_valid, document or None, error)."""
    if isinstance(prediction, dict):
        data = prediction
    else:
        try:
            data = json.loads(prediction)
        except (json.JSONDecodeError, TypeError) as exc:
            return False, None, f"invalid JSON: {exc}"
    if not isinstance(data, dict):
        return True, None, f"schema: expected object, got {type(data).__name__}"
    try:
        return True, TravelDocument.model_validate(data), None
    except ValidationError as exc:
        return True, None, f"schema: {exc.error_count()} error(s): {exc.errors()[0]['msg']}"


def score_single(prediction: str | dict, gold: dict) -> ScoreResult:
    gold_pairs = to_pairs(TravelDocument.model_validate(gold))
    json_valid, doc, error = parse_prediction(prediction)
    pred_pairs = to_pairs(doc) if doc else {f: set() for f in FIELDS}

    counts = {
        f: Counts(
            tp=len(pred_pairs[f] & gold_pairs[f]),
            fp=len(pred_pairs[f] - gold_pairs[f]),
            fn=len(gold_pairs[f] - pred_pairs[f]),
        )
        for f in FIELDS
    }
    total = Counts()
    for c in counts.values():
        total += c
    return ScoreResult(
        json_valid=json_valid,
        schema_valid=doc is not None,
        per_field_f1={f: c.f1 for f, c in counts.items()},
        micro_f1=total.f1,
        exact_match=doc is not None and total.fp == 0 and total.fn == 0,
        error=error,
        counts=counts,
    )


def score_batch(predictions: list[str | dict], golds: list[dict]) -> BatchScoreResult:
    """Micro-average: TP/FP/FN are summed over all documents before computing F1."""
    if len(predictions) != len(golds):
        raise ValueError(f"{len(predictions)} predictions vs {len(golds)} gold labels")
    results = [score_single(p, g) for p, g in zip(predictions, golds, strict=True)]
    n = max(len(results), 1)
    per_field = {f: Counts() for f in FIELDS}
    for r in results:
        for f in FIELDS:
            per_field[f] += r.counts[f]
    total = Counts()
    for c in per_field.values():
        total += c
    return BatchScoreResult(
        individual=results,
        json_validity_rate=sum(r.json_valid for r in results) / n,
        schema_validity_rate=sum(r.schema_valid for r in results) / n,
        micro_f1=total.f1,
        per_field_f1={f: c.f1 for f, c in per_field.items()},
        exact_match_rate=sum(r.exact_match for r in results) / n,
    )


def recovery(quantized_score: float, reference_score: float) -> float:
    """Accuracy recovery of a quantized model vs the FP16 reference (Q0), as a ratio."""
    if reference_score <= 0:
        raise ValueError("reference score must be positive")
    return quantized_score / reference_score
