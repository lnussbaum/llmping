"""Case-insensitive HTTP header merging with deterministic spelling."""

from __future__ import annotations

from collections.abc import Mapping


def set_header(headers: dict[str, str], name: str, value: str) -> None:
    """Set one field, replacing any case variant while keeping `name`'s spelling."""
    folded = name.lower()
    for existing in tuple(headers):
        if existing.lower() == folded:
            del headers[existing]
    headers[name] = value


def merge_headers(*sources: Mapping[str, str]) -> dict[str, str]:
    """Merge header mappings in order; later case variants replace earlier ones."""
    merged: dict[str, str] = {}
    for source in sources:
        for name, value in source.items():
            set_header(merged, name, value)
    return merged
