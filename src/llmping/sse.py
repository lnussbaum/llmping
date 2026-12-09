"""Incremental Server-Sent Events decoding shared by all wire dialects."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataLine:
    """One complete SSE event's joined data and its decoded object, if valid."""

    text: str
    value: Any
    malformed: bool = False


def _decode_data(text: str) -> DataLine:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return DataLine(text=text, value=text, malformed=True)
    return DataLine(text=text, value=value, malformed=not isinstance(value, dict))


class SSEDecoder:
    """Reassemble events using blank-line dispatch and multiple data fields.

    Non-data fields (including event names and comments) are ignored, as the
    dialects dispatch on the JSON payload's own ``type``/object shape. Calling
    :meth:`finish` at EOF preserves the previous acceptance of a final event
    without a trailing blank line.
    """

    def __init__(self) -> None:
        self._data: list[str] = []

    def feed_line(self, line: str) -> DataLine | None:
        """Consume one line, returning an event only at its blank-line boundary."""
        if not line.strip():
            return self.finish()
        stripped = line.strip()
        if stripped.startswith("data:"):
            self._data.append(stripped[5:].strip())
        return None

    def finish(self) -> DataLine | None:
        """Dispatch pending data, joining multiple fields as the SSE spec requires."""
        if not self._data:
            return None
        text = "\n".join(self._data)
        self._data.clear()
        if not text:
            return None
        return _decode_data(text)


async def iter_events(
    lines: AsyncIterator[str],
    *,
    on_line: Callable[[str], None] | None = None,
) -> AsyncIterator[DataLine]:
    """Yield complete events from an async line stream and flush the final one."""
    decoder = SSEDecoder()
    async for line in lines:
        if on_line is not None:
            on_line(line)
        event = decoder.feed_line(line)
        if event is not None:
            yield event
    event = decoder.finish()
    if event is not None:
        yield event
