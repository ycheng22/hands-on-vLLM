"""Extraction output schema for travel documents.

Parsing a dict through `TravelDocument` both validates and normalizes it, so gold labels and
model predictions are compared in the same canonical form. The JSON schema from
`extraction_json_schema()` is what vLLM structured outputs (E2.5) constrain against.
"""

from __future__ import annotations

import copy
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_WS = re.compile(r"\s+")


def _squash(value: str) -> str:
    return _WS.sub(" ", value).strip()


class DocType(StrEnum):
    flight = "flight"
    hotel = "hotel"
    car_rental = "car_rental"
    other = "other"


class _Base(BaseModel):
    # Unknown keys from a model are ignored, not fatal: they carry no scoreable value.
    model_config = ConfigDict(extra="ignore")


class Segment(_Base):
    """One flight leg. Times are local to each airport, ISO 8601 to the minute."""

    flight_number: str = Field(pattern=r"^[A-Z0-9]{2}[0-9]{1,4}$")
    origin_iata: str = Field(pattern=r"^[A-Z]{3}$")
    destination_iata: str = Field(pattern=r"^[A-Z]{3}$")
    depart_local: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")
    arrive_local: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")

    @field_validator("flight_number", "origin_iata", "destination_iata", mode="before")
    @classmethod
    def _upper_nospace(cls, v: Any) -> Any:
        return v.replace(" ", "").upper() if isinstance(v, str) else v

    @field_validator("depart_local", "arrive_local", mode="before")
    @classmethod
    def _iso_minutes(cls, v: Any) -> Any:
        if isinstance(v, str):
            try:
                return datetime.fromisoformat(v.strip()).strftime("%Y-%m-%dT%H:%M")
            except ValueError:
                return v  # left as-is; the pattern check rejects it
        return v


class Stay(_Base):
    """A date span at a city: hotel check-in/out, or car-rental pick-up/return."""

    check_in_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    check_out_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    city: str = Field(min_length=1)

    @field_validator("check_in_date", "check_out_date", mode="before")
    @classmethod
    def _iso_date(cls, v: Any) -> Any:
        if isinstance(v, str):
            try:
                return date.fromisoformat(v.strip()).isoformat()
            except ValueError:
                return v
        return v

    @field_validator("city", mode="before")
    @classmethod
    def _fold(cls, v: Any) -> Any:
        return _squash(v).casefold() if isinstance(v, str) else v


class Price(_Base):
    amount: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")

    @field_validator("amount", mode="after")
    @classmethod
    def _round(cls, v: float) -> float:
        return round(v, 2)

    @field_validator("currency", mode="before")
    @classmethod
    def _upper(cls, v: Any) -> Any:
        return v.strip().upper() if isinstance(v, str) else v


class TravelDocument(_Base):
    doc_type: DocType
    booking_reference: str | None = None
    traveler_names: list[str] = Field(default_factory=list)
    provider: str | None = None
    segments: list[Segment] = Field(default_factory=list)
    stay: Stay | None = None
    total_price: Price | None = None

    @field_validator("booking_reference", mode="before")
    @classmethod
    def _ref(cls, v: Any) -> Any:
        return (v.replace(" ", "").upper() or None) if isinstance(v, str) else v

    @field_validator("provider", mode="before")
    @classmethod
    def _provider(cls, v: Any) -> Any:
        return (_squash(v).casefold() or None) if isinstance(v, str) else v

    @field_validator("traveler_names", mode="before")
    @classmethod
    def _names(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [_squash(n).casefold() if isinstance(n, str) else n for n in v]
        return v


def extraction_json_schema() -> dict[str, Any]:
    """JSON schema for constrained decoding: every property is required.

    Defaults keep scoring lenient (a missing key counts as a missed value, not a crash),
    but under constrained decoding we want the model to emit every key explicitly.
    """
    schema = copy.deepcopy(TravelDocument.model_json_schema())
    for obj in [schema, *schema.get("$defs", {}).values()]:
        if obj.get("type") == "object" and "properties" in obj:
            obj["required"] = list(obj["properties"])
            for prop in obj["properties"].values():
                prop.pop("default", None)
    return schema
