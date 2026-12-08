# MS2: Data, Schema, and Scorer — Implementation Plan

> **Milestone**: MS2 · Data, Schema, and Scorer  
> **Week**: 2  
> **Dependencies**: MS0  
> **Estimated effort**: ~8 hours

---

> **As built (2026-12-07)** — deviations from this plan:
> - **Families = doc_type × layout** (4 × 5 = 20). Splits are assigned by layout: calibration = email + receipt, dev = sms, test = itinerary + voucher. OCR noise and date/time/money formats became per-sample variation in *every* split, so dev and test are equally hard (the plan's `noisy_ocr` / `ambiguous_dates` families would have made test harder by construction).
> - **Curated fictional vocab instead of Faker**: no dependency, hashes stable across library versions.
> - **Car rentals reuse `stay`** (pick-up/return dates + city); `other` docs are deliberate negatives with empty labels.
> - **Normalization lives in the schema** (`TravelDocument` validators); `extraction_json_schema()` marks every key required for structured outputs.
> - **Output** adds `data.jsonl` per split; all files written with LF so hashes match on Windows and WSL.
> - **No automated test files** (owner preference). The scorer was verified against hand-computed cases instead (normalization, partial match 18/23, invalid JSON/schema, hallucinated negative 0.5, batch 42/47).
> - See [data/README.md](../../data/README.md).

---


**Goal**: Build a seeded synthetic travel-document generator with template families, a Pydantic JSON schema for extraction output, and a comprehensive scorer (JSON validity, per-field F1, micro F1, exact match) — all with unit tests and fixtures.

**Acceptance checks** (from Section 11.1):
- [ ] `make data` twice gives identical split hashes (deterministic generation)
- [ ] No template family appears in more than one split (calibration / dev / test)
- [ ] `make test` passes with hand-checked scorer fixtures

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS0 complete, `make check` passes | Run `make check` |
| No real personal booking data used anywhere | Code review |
| Python `Faker` or similar library available for realistic names/codes | `uv add faker` |
| SHA-256 hashing for split verification | `python -c "import hashlib"` |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `data/generator.py` | Seeded travel-document generator with template families | New |
| `data/templates/` | Template family definitions (flight, hotel, car_rental) | New |
| `data/schema.py` | Pydantic models for extraction output (TravelDocument, Segment, Stay, Price) | New |
| `data/scorer.py` | Scoring engine: JSON validity, per-field F1, micro F1, exact match, recovery | New |
| `data/splits.py` | Split manager: calibration/dev/test assignment by template family, hash verification | New |
| `data/__init__.py` | Package init | New |
| `data/generated/.gitkeep` | Output directory for generated documents | New |
| `tests/test_generator.py` | Tests for deterministic generation, split isolation, template coverage | New |
| `tests/test_schema.py` | Tests for Pydantic schema validation | New |
| `tests/test_scorer.py` | Tests for scorer with hand-checked fixtures | New |
| `tests/fixtures/` | Hand-checked scoring fixtures (gold labels + predictions + expected scores) | New |
| `Makefile` | Add `data` target | Modified |
| `docs/changelog.md` | MS2 entry | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make data` | Run `python data/generator.py --seed 42 --out data/generated/` |
| `make data SEED=42` | Explicit seed override |

### CLI — `data/generator.py`

```
python data/generator.py \
  --seed 42 \
  --out data/generated/ \
  --num-calibration 256 \
  --num-dev 50 \
  --num-test 150 \
  [--smoke]  # Generate 10 samples total for quick testing
```

**Output structure**:
```
data/generated/
├── calibration/
│   ├── documents/         # Plain text travel documents
│   ├── labels/            # Gold JSON labels
│   └── manifest.json      # Sample IDs, template family, hashes
├── dev/
│   ├── documents/
│   ├── labels/
│   └── manifest.json
├── test/
│   ├── documents/
│   ├── labels/
│   └── manifest.json
└── split_hashes.json       # SHA-256 hashes per split for verification
```

### Data Contract — Extraction Schema (Section 11.2)

```python
# data/schema.py
from pydantic import BaseModel
from enum import Enum
from typing import Optional

class DocType(str, Enum):
    flight = "flight"
    hotel = "hotel"
    car_rental = "car_rental"
    other = "other"

class Segment(BaseModel):
    flight_number: str
    origin_iata: str          # Uppercase IATA
    destination_iata: str     # Uppercase IATA
    depart_local: str         # ISO 8601 local time
    arrive_local: str         # ISO 8601 local time

class Stay(BaseModel):
    check_in_date: str        # YYYY-MM-DD
    check_out_date: str       # YYYY-MM-DD
    city: str                 # Case-folded

class Price(BaseModel):
    amount: float             # 2 decimal places
    currency: str             # ISO 4217

class TravelDocument(BaseModel):
    doc_type: DocType
    booking_reference: Optional[str]     # Uppercase, strip spaces
    traveler_names: list[str]            # Case-folded, whitespace-normalized
    provider: Optional[str]              # Case-folded
    segments: list[Segment]              # For flights
    stay: Optional[Stay]                 # For hotels
    total_price: Optional[Price]
```

### Scorer Function Signatures

```python
# data/scorer.py
@dataclass
class ScoreResult:
    json_valid: bool
    schema_valid: bool
    per_field_f1: dict[str, float]    # Field name → F1
    micro_f1: float                    # Overall micro F1
    exact_match: bool                  # All fields correct
    error: Optional[str]               # Parse/validation error message

def score_single(prediction: str, gold: dict) -> ScoreResult:
    """Score a single prediction against a gold label."""

def score_batch(predictions: list[str], golds: list[dict]) -> BatchScoreResult:
    """Score a batch. Returns per-sample scores + aggregated metrics."""

@dataclass
class BatchScoreResult:
    individual: list[ScoreResult]
    json_validity_rate: float          # Valid JSON / total
    schema_validity_rate: float        # Valid schema / total
    micro_f1: float                    # Across all field-value pairs
    per_field_f1: dict[str, float]     # Per field across all samples
    exact_match_rate: float            # All-correct / total
```

### Normalization Rules (from Section 11.2)

| Field | Normalization | Scoring |
|-------|--------------|---------|
| `doc_type` | — | Exact match |
| `booking_reference` | Uppercase, strip spaces | Exact match |
| `traveler_names` | Case-fold, normalize whitespace | Set comparison |
| `provider` | Case-fold | Exact match |
| `segments` | IATA uppercase; times ISO 8601 local | Per sub-field |
| `stay` | Dates YYYY-MM-DD; city case-folded | Per sub-field |
| `total_price` | Amount to 2 decimals; ISO 4217 currency | Per sub-field |

---

## 5. Step-by-Step Tasks

### Step 1: Design template families (~45 min)
- [ ] Define 6–8 template families:
  - `flight_domestic_single` — single-leg domestic flight
  - `flight_international_multi` — multi-leg international flight
  - `hotel_simple` — basic hotel booking
  - `hotel_extended` — hotel with multiple travelers, special rates
  - `car_rental_basic` — standard car rental
  - `mixed_itinerary` — flight + hotel combo
  - `noisy_ocr` — OCR-degraded text with typos and artifacts
  - `ambiguous_dates` — dates in various formats (MM/DD, DD/MM, written)
- [ ] Assign families to splits: some families → calibration only, others → dev/test only
- [ ] Document the family-to-split mapping
- **Test**: Written mapping shows no family in more than one split category

### Step 2: Implement the Pydantic schema (~30 min)
- [ ] Create `data/schema.py` with all models from the data contract
- [ ] Add validation: IATA codes must be 3 uppercase letters, dates must be valid, amounts must be positive
- [ ] Add `normalize()` method for scoring normalization
- **Test**: `python -c "from data.schema import TravelDocument; ..."` with valid and invalid data

### Step 3: Build the document generator (~90 min)
- [ ] Create `data/templates/` with text templates for each family
- [ ] Implement `data/generator.py`:
  - Seeded random number generator (deterministic with `--seed`)
  - For each sample: pick a template family, fill with random but realistic data (Faker for names, random IATA codes from a list, realistic dates and prices)
  - Generate both the plain-text document and the gold JSON label
  - Include edge cases: missing fields (null values), multi-leg trips, various date formats, OCR noise
- [ ] Implement split assignment: template families are pre-assigned to splits, never cross splits
- **Test**: `python data/generator.py --seed 42 --smoke --out /tmp/test_data` creates 10 samples

### Step 4: Implement split management and hashing (~30 min)
- [ ] Create `data/splits.py`:
  - Assign template families to splits at the family level (not sample level)
  - Generate SHA-256 hashes of each split's content
  - Save to `split_hashes.json`
- [ ] Verify determinism: running twice with same seed produces identical hashes
- **Test**: Two consecutive runs produce identical `split_hashes.json`

### Step 5: Build the scorer (~60 min)
- [ ] Implement `data/scorer.py`:
  - `score_single()`: parse JSON, validate schema, normalize fields, compute per-field matches
  - Field-value pairs: each field contributes TP/FP/FN to micro F1
  - Set comparison for `traveler_names` (order-independent)
  - Nested comparison for `segments` and `stay`
  - Invalid JSON or schema failures count as failures (stay in denominator)
  - `score_batch()`: aggregate across samples
- **Test**: Manual test with a known prediction-vs-gold pair

### Step 6: Create hand-checked test fixtures (~45 min)
- [ ] Create `tests/fixtures/scorer/`:
  - `perfect_match.json` — prediction exactly matches gold → F1=1.0, exact_match=True
  - `partial_match.json` — some fields correct, some wrong → known F1 values
  - `missing_fields.json` — prediction missing some fields → known precision/recall
  - `extra_fields.json` — prediction has extra fields → FP counted
  - `invalid_json.json` — malformed JSON → json_valid=False
  - `invalid_schema.json` — valid JSON but wrong types → schema_valid=False
  - `set_comparison.json` — traveler names in different order → still matches
  - `normalization.json` — different cases/whitespace → normalizes to match
- [ ] For each fixture: manually calculate expected scores and record them
- **Test**: Fixtures contain both input and expected output

### Step 7: Write comprehensive tests (~60 min)
- [ ] `tests/test_generator.py`:
  - Test deterministic output (same seed → same documents)
  - Test split isolation (no template family in multiple splits)
  - Test hash reproducibility
  - Test sample counts match requested numbers
  - Test all doc_types are represented
  - Test edge cases are included (nulls, multi-leg, noisy)
- [ ] `tests/test_schema.py`:
  - Test valid documents parse correctly
  - Test invalid data raises ValidationError
  - Test normalization produces expected output
- [ ] `tests/test_scorer.py`:
  - Test each fixture from Step 6 produces expected scores
  - Test batch scoring aggregation
  - Test 100% validity on all-valid batch
  - Test recovery computation
- **Test**: `uv run pytest tests/ -v` — all pass

### Step 8: Add `make data` target and full generation (~20 min)
- [ ] Add `data` target to Makefile: `python data/generator.py --seed 42 --out data/generated/ --num-calibration 256 --num-dev 50 --num-test 150`
- [ ] Run `make data` — generate full dataset
- [ ] Run `make data` again — verify identical hashes
- [ ] Spot-check a few generated documents for realism
- **Test**: `make data` twice produces identical `split_hashes.json`

### Step 9: Final verification and commit (~15 min)
- [ ] `make check` passes (lint + all tests)
- [ ] `make data` is deterministic
- [ ] No template family appears in multiple splits
- [ ] Update `docs/changelog.md`
- [ ] Commit: `git commit -m "MS2: travel document generator, extraction schema, scorer with fixtures"`
- **Test**: All acceptance checks pass

---

## 6. Key Commands and Expected Output

```bash
# Generate data
make data
# Expected: data/generated/ populated with calibration(256), dev(50), test(150) samples

# Verify determinism
make data && cp data/generated/split_hashes.json /tmp/h1.json
make data && diff data/generated/split_hashes.json /tmp/h1.json
# Expected: no diff

# Run tests
uv run pytest tests/test_generator.py tests/test_schema.py tests/test_scorer.py -v
# Expected: All PASSED

# Verify split isolation
python -c "
import json
cal = json.load(open('data/generated/calibration/manifest.json'))
dev = json.load(open('data/generated/dev/manifest.json'))
test = json.load(open('data/generated/test/manifest.json'))
cal_fam = set(s['template_family'] for s in cal['samples'])
dev_fam = set(s['template_family'] for s in dev['samples'])
test_fam = set(s['template_family'] for s in test['samples'])
assert cal_fam.isdisjoint(dev_fam), 'Calibration-dev overlap!'
assert cal_fam.isdisjoint(test_fam), 'Calibration-test overlap!'
print('No family overlap across splits ✓')
"
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| Templates too simplistic → model always gets 100% | Add noisy/ambiguous templates; include multi-leg, missing fields, OCR artifacts |
| Scorer edge cases missed | Start with comprehensive fixtures; add cases as discovered during MS5 |
| Faker generates unrealistic travel data | Use curated lists of real airline codes, hotel chains, city names |
| Template-based generation is too regular | Vary sentence structure, formatting, noise levels within each template family |

---

## 8. Explicitly Out of Scope

- Running the model on the generated data (that's MS4/MS5)
- LLM-based data generation (use pure Python templates + Faker)
- Real personal booking data (all synthetic)
- GuideLLM workload profile creation from this data (that's MS3)
- Calibration set for quantization beyond generating the documents (quantization is MS5)
- A2 evaluation tasks (lm-eval-harness tasks are separate)
