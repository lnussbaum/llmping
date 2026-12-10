"""Timing, model, and behaviour-preset configuration for the mock server."""

from __future__ import annotations


class MockOpenAIServer:
    """Config for the mock: chunk timing and error injection."""

    DEFAULT_MODELS = ["gpt-oss-120b", "mistral-small-4-119b"]

    def __init__(
        self,
        first_chunk_ms: float = 25.0,
        chunk_ms: float = 25.0,
        fail_models: set[str] | None = None,
        think_only_models: set[str] | None = None,
        serial_reader_models: set[str] | None = None,
        empty_models: set[str] | None = None,
        wrong_answer_models: set[str] | None = None,
        no_named_tool_choice_models: set[str] | None = None,
        reasoning_passthrough_models: set[str] | None = None,
        content_chunk_models: set[str] | None = None,
        models: list[str] | None = None,
    ):
        self.first_chunk_ms = first_chunk_ms
        self.chunk_ms = chunk_ms
        self.fail_models = fail_models or set()
        self.think_only_models = think_only_models or set()
        self.serial_reader_models = serial_reader_models or set()
        self.empty_models = empty_models or set()
        self.wrong_answer_models = wrong_answer_models or set()
        self.no_named_tool_choice_models = no_named_tool_choice_models or set()
        self.reasoning_passthrough_models = reasoning_passthrough_models or set()
        self.content_chunk_models = content_chunk_models or set()
        # Order is significant: this is exactly what GET /models advertises.
        self.models = list(models) if models is not None else list(self.DEFAULT_MODELS)
