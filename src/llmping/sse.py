"""Shared SSE ``data:`` line decoding for the wire dialects.

Dialects currently consume one JSON data line at a time. Keeping that policy
here avoids three subtly different JSON/error paths; full multi-line event
reassembly can be introduced without changing the HTTP transport layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataLine:
    """One non-empty SSE data line and its decoded object, when valid."""

    text: str
    value: Any
    malformed: bool = False


def parse_data_line(line: str) -> DataLine | None:
    """Decode one SSE data line into a JSON object.

    ``None`` means the line is not a non-empty ``data:`` line. JSON failures
    and valid non-object JSON are marked malformed, leaving raw/decoded dump
    representation to the caller exactly as before.
    """
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    text = stripped[5:].strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return DataLine(text=text, value=text, malformed=True)
    return DataLine(text=text, value=value, malformed=not isinstance(value, dict))
