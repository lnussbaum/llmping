"""Deterministic mock OpenAI-compatible + Anthropic Messages + Responses server.

A pure-ASGI app with known ground truth: chunks emitted at exact intervals,
deterministic tool-call responses, deterministic reasonings. It serves
`POST /v1/chat/completions` (OpenAI chat), `POST /v1/messages` (Anthropic),
and `POST /v1/responses` (OpenAI Responses) from the same presets. Lives under
`tests/` because its only consumer is the test suite (see conftest); it can
still be run in-process with uvicorn as a GPU-free loopback target
(`python -m tests.mockserver.serve --port 8321`).
"""

from .app import make_app
from .config import MockOpenAIServer

__all__ = ["MockOpenAIServer", "make_app"]
