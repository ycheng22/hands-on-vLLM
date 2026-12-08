"""Extraction prompt shared by the W2 load workload, E2.5 structured outputs, and A1 eval.

One prompt everywhere keeps speed runs (W2) and accuracy runs (A1) on the same token shape.
"""

from __future__ import annotations

import json

from data.schema import extraction_json_schema

EXTRACTION_RULES = """\
You extract booking details from one travel document and reply with a single JSON object.

Rules:
- Reply with JSON only: no prose, no markdown fences.
- Fill every key of the schema. Use null (or [] for lists) when the document does not say.
- doc_type is "other" for anything that is not a confirmed flight, hotel, or car rental booking
  (newsletters, one-time codes, advisories, vouchers); then leave every other field empty.
- Dates as YYYY-MM-DD; flight times as YYYY-MM-DDTHH:MM in each airport's local time.
- For car rentals, put the pick-up and return dates in stay.check_in_date / stay.check_out_date
  and the pick-up city in stay.city.
- total_price is the final amount paid, not a fee, tax, or subtotal; currency as an ISO code.
- One flight leg per segment, in travel order.
"""


def extraction_system_prompt() -> str:
    schema = json.dumps(extraction_json_schema(), separators=(",", ":"))
    return f"{EXTRACTION_RULES}\nJSON schema:\n{schema}\n"


def extraction_messages(document_text: str) -> list[dict[str, str]]:
    """Chat messages for one document (OpenAI format)."""
    return [
        {"role": "system", "content": extraction_system_prompt()},
        {"role": "user", "content": f"Document:\n{document_text}"},
    ]
