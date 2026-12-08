# Travel-Document Dataset (W2 / A1)

Synthetic, seeded, fully fictional. Used for extraction benchmarks (W2), accuracy evaluation (A1), and the GPTQ calibration set (MS5).

```bash
make data            # or: uv run python -m data.generator --seed 42 --out data/generated/
```

## How a sample is made

```mermaid
flowchart LR
    S["seed:split:index"] --> R["Record<br/>(ground truth)"]
    S --> St["Style<br/>date/time/money/name<br/>formats + OCR noise"]
    R --> L["Layout<br/>email · receipt · sms<br/>itinerary · voucher"]
    St --> L
    L --> T["document.txt"]
    R --> G["label.json<br/>(normalized by schema)"]
```

- **Family** = `<doc_type>_<layout>` → 4 × 5 = 20 families.
- **Noise** hits only literal text, never values, so every label stays recoverable.
- **`other` docs are negatives**: newsletters, OTP texts, advisories, gift vouchers. They mention brands, cities, dates, and money, but the gold label is empty.
- **Distractors**: bag fees, city tax, subtotal/tax lines sit next to the real total.

## Splits

Split by layout, so test layouts are never seen during calibration or prompt tuning. Every split covers all 4 doc types.

| Split | Layouts | Samples (seed 42) | Use |
|-------|---------|------------------:|-----|
| calibration | email, receipt | 256 | GPTQ calibration (MS5) |
| dev | sms | 50 | prompt tuning, `/extract` e2e check |
| test | itinerary, voucher | 150 | all reported accuracy |

Per split: `documents/*.txt`, `labels/*.json`, `data.jsonl`, `manifest.json`. `split_hashes.json` is identical on Windows and WSL.

## Schema & scoring

- [schema.py](schema.py): `TravelDocument` validates **and** normalizes (case, spaces, ISO dates, 2-dp amounts). `extraction_json_schema()` is the all-keys-required schema for structured outputs (E2.5).
- [scorer.py](scorer.py): flattens each doc into `(path, value)` pairs → TP/FP/FN → per-field F1, micro F1, exact match, validity rates, recovery.

| Field | Match rule |
|-------|-----------|
| `doc_type`, `booking_reference`, `provider` | exact after normalization |
| `traveler_names` | set (order-free) |
| `segments` | by position, per sub-field |
| `stay`, `total_price` | per sub-field |
| invalid JSON / schema | all gold pairs → FN (stays in denominator) |
