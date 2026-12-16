"""Shared request/result types for the LLM client and wire dialects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ExchangeSink = Callable[[dict[str, Any]], None]


class RequestError(Exception):
    """A request failed (HTTP error, timeout, transport). Counts as loss."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class ToolCall:
    id: str | None
    name: str
    arguments: str


@dataclass
class Usage:
    # What ping consumes: the token counts from the server's usage block.
    # The full raw block is still recorded verbatim in --dump-traffic.
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    # Tokens the server served from KV cache (prefix match) — the difference
    # between warm rounds and true cold prefill. None when unreported.
    cached_tokens: int | None = None


@dataclass
class ChatResult:
    content: str = ""
    reasoning_content: str = ""
    # The server exposed a reasoning channel in THIS reply — the
    # `reasoning_content`/`reasoning` delta key, even when EMPTY (a
    # thinking-mode server streams it on tool turns that didn't think,
    # e.g. deepseek-v4.1-flash-1017 with reasoning_tokens: 0). Presence
    # is the thinking-mode marker: such servers require the field passed
    # back on continuations even when the turn produced no reasoning.
    reasoning_channel: bool = False
    # The trace arrived as typed `thinking` chunks inside a list-valued
    # `content` (Mistral's shape for its reasoning models and the GLM
    # models it hosts), not in a `reasoning_content` field. Such servers
    # reject that field on the way back in, so a tool continuation replays
    # these chunks as the assistant `content` instead. None when the reply
    # carried no chunk-delivered reasoning.
    thinking_chunks: list[dict[str, Any]] | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    streamed: bool = False
    usage_source: str = "none"  # "server" | "none"
    # Fingerprint fields the reply carried (see llmping.fingerprint): the
    # response members and headers that name the backend that answered,
    # keyed by field name (headers lowercase). Empty when the server sent
    # none — a reply is not less of a reply for it.
    fingerprint: dict[str, Any] = field(default_factory=dict)

    @property
    def output_tokens(self) -> int | None:
        """Server-reported completion tokens, or None when the server sent
        no usage block — a chunk count is NOT a token count, and a
        mislabeled number is worse than a missing one."""
        if self.usage and self.usage.completion_tokens is not None:
            return self.usage.completion_tokens
        return None


def int_or_none(value: Any) -> int | None:
    """Return an integer JSON count, excluding booleans and other types."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None
