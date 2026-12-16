"""Timing, model, and behaviour-preset configuration for the mock server."""

from __future__ import annotations

from typing import Any


class MockOpenAIServer:
    """Config for the mock: chunk timing and error injection."""

    DEFAULT_MODELS = ["gpt-oss-120b", "mistral-small-4-119b"]
    # Fingerprint ground truth. Every chat reply carries this top-level
    # member (OpenAI's `system_fingerprint` names the backend configuration
    # the model ran with — on every chunk of a stream, as OpenAI does), and
    # every POST answer on every dialect carries this header: a LiteLLM
    # proxy names the upstream it called as `x-litellm-model-api-base`, and
    # forwards an upstream's own headers under a `llm_provider-` prefix.
    SYSTEM_FINGERPRINT = "fp_mock"
    MODEL_API_BASE = "http://mock.invalid/v1"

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
        model_info: list[dict[str, Any]] | None = None,
        serve_model_info: bool = True,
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
        # GET /model/info serves these entries verbatim as `data`. The
        # default (None) is a LiteLLM-shaped record per advertised model; an
        # explicit list — an empty one included — replaces it. A server
        # without the route (any plain OpenAI-compatible one: vLLM, Mistral,
        # OpenAI…) is `serve_model_info=False`.
        self.model_info = model_info if model_info is not None else self._default_model_info()
        self.serve_model_info = serve_model_info

    def _default_model_info(self) -> list[dict[str, Any]]:
        """LiteLLM-shaped `/model/info` records, one per advertised model."""
        return [
            {
                "model_name": name,
                "litellm_params": {
                    "model": f"upstream/{name}",
                    "api_base": self.MODEL_API_BASE,
                },
                "model_info": {
                    "id": name,
                    "key": f"litellm_model_{name}",
                    "db_model": False,
                    "mode": "chat",
                    "max_tokens": 8192,
                    "max_input_tokens": 8192,
                    "max_output_tokens": 8192,
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "litellm_provider": "mock",
                    "supports_function_calling": True,
                    "supports_parallel_function_calling": True,
                    "supports_vision": False,
                    "supports_reasoning": False,
                    "supports_prompt_caching": False,
                    "supports_response_schema": False,
                    "supports_system_messages": True,
                    "supports_web_search": False,
                    "supported_openai_params": ["max_tokens", "stream", "temperature", "tools"],
                },
            }
            for name in self.models
        ]
