"""Template families: every `<doc_type>_<layout>` pair."""

from data.templates.common import Record, Style
from data.templates.layouts import LAYOUTS

DOC_TYPES = ["flight", "hotel", "car_rental", "other"]

FAMILIES: dict[str, tuple[str, str]] = {
    f"{doc_type}_{layout}": (doc_type, layout) for layout in LAYOUTS for doc_type in DOC_TYPES
}

__all__ = ["DOC_TYPES", "FAMILIES", "LAYOUTS", "Record", "Style"]
