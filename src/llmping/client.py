"""Public async LLM client façade.

HTTP ownership lives in :mod:`llmping.transport`; request/response types live
in :mod:`llmping.models`; protocol-specific encoding and parsing live in
:mod:`llmping.dialects`. There are no silent retries — a retry would corrupt
latency and loss semantics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import httpx

from llmping.dialects import anthropic, openai_chat, responses
from llmping.models import ChatResult, ExchangeSink, RequestError, ToolCall, Usage
from llmping.transport import ANTHROPIC_VERSION, DEFAULT_TIMEOUT, HttpTransport

__all__ = [
    "ANTHROPIC_VERSION",
    "DEFAULT_TIMEOUT",
    "ChatResult",
    "LLMClient",
    "RequestError",
    "ToolCall",
    "Usage",
]


def _model_entry(entry: Any) -> dict[str, Any]:
    """Validate one `/models` element: an object with a non-empty string id."""
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
        raise ValueError("every model entry must have a string id")
    if not entry["id"]:
        raise ValueError("model ids must be non-empty")
    return entry


def _info_entry(entry: Any) -> dict[str, Any]:
    """Validate one `/model/info` element: an object, nothing more. Its
    fields are the server's to define, and are passed through untouched."""
    if not isinstance(entry, dict):
        raise ValueError("every model info entry must be an object")
    return entry


def _info_names(entry: dict[str, Any]) -> set[str]:
    """Every name a `/model/info` entry answers to.

    The id `/models` advertises can be the deployment's public name
    (`model_name`), LiteLLM's own key (`model_info.key`) or the upstream
    model string (`litellm_params.model`) — the same three aliases the
    opencode-litellm plugin indexes an entry under.
    """
    model_info = entry.get("model_info")
    params = entry.get("litellm_params")
    candidates = (
        entry.get("model_name"),
        model_info.get("key") if isinstance(model_info, dict) else None,
        params.get("model") if isinstance(params, dict) else None,
    )
    return {name for name in candidates if isinstance(name, str) and name}


def _with_info(model: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """A copy of ``model`` carrying its `/model/info` ``records``.

    The records go under ``info`` — unless the server's own entry already
    has a field of that name: that one stays as sent, and the records go
    under ``llmping_info`` instead. The join must never drop server data.
    """
    key = "info"
    if key in model:
        key = "llmping_info"
        if key in model:
            raise RequestError(
                f"cannot attach /model/info records to model {model['id']!r}: "
                "its /models entry already has `info` and `llmping_info` fields"
            )
    return {**model, key: records}


def _join_model_info(
    models: list[dict[str, Any]], info: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach to each `/models` entry the `/model/info` entries naming it.

    An entry is attached to every model whose id is one of its names, in
    server order, so one name fronting several deployments yields several
    records (and overlapping aliases can repeat an entry under two models).
    An entry naming no listed model is appended on its own, as a bare
    ``{"info": [entry]}``: everything the server sent is in the result.
    """
    by_name: dict[str, list[int]] = {}
    for i, entry in enumerate(info):
        for name in _info_names(entry):
            by_name.setdefault(name, []).append(i)
    attached: set[int] = set()
    joined: list[dict[str, Any]] = []
    for model in models:
        indices = by_name.get(model["id"], [])
        attached.update(indices)
        joined.append(_with_info(model, [info[i] for i in indices]))
    joined.extend({"info": [entry]} for i, entry in enumerate(info) if i not in attached)
    return joined


class LLMClient:
    """One async client for ping, with a stable public API.

    ``base_url`` is the API prefix; chat uses `/chat/completions` (OpenAI),
    `/messages` (Anthropic), or `/responses` (OpenAI Responses); model
    discovery uses `/models` on every dialect, and `models_info()` adds the
    server's `/model/info` records to it.
    """

    def __init__(
        self,
        base_url: str,
        token: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        api: str = "openai",
        dump_exchange: ExchangeSink | None = None,
        headers: Mapping[str, str] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._transport = HttpTransport(
            base_url,
            token,
            timeout=timeout,
            api=api,
            dump_exchange=dump_exchange,
            headers=headers,
            http_transport=http_transport,
        )
        self.base_url = self._transport.base_url
        self.token = token
        self.timeout = timeout
        self.api = api
        self.headers = self._transport.headers

    @property
    def _dump(self) -> ExchangeSink | None:
        """Compatibility access to the exchange sink used by existing callers."""
        return self._transport._dump

    @_dump.setter
    def _dump(self, sink: ExchangeSink | None) -> None:
        self._transport._dump = sink

    @property
    def _client(self) -> httpx.AsyncClient | None:
        """Compatibility access to the lazily-created httpx client."""
        return self._transport._client

    @_client.setter
    def _client(self, client: httpx.AsyncClient | None) -> None:
        self._transport._client = client

    async def _get_client(self) -> httpx.AsyncClient:
        return await self._transport._get_client()

    async def close(self) -> None:
        await self._transport.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def _listing(
        self, path: str, entry_ok: Callable[[Any], dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """GET ``path`` → the objects under ``data``, verbatim, in server order.

        Both listing endpoints answer the same envelope, `{"data": [...]}`;
        ``entry_ok`` validates one element (raising ValueError) and returns
        it. A malformed body is recorded and raised as a RequestError, the
        same as an HTTP or transport failure (no retries).
        """
        resp = await self._transport._request("GET", path)
        data: Any = None
        entries: list[dict[str, Any]] = []
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
            raw = data.get("data")
            if not isinstance(raw, list):
                raise ValueError("data must be a list")
            entries = [entry_ok(entry) for entry in raw]
        except ValueError as e:
            self._transport._record_exchange(
                path,
                None,
                resp.status_code,
                dict(resp.headers),
                resp.text,
                decoded=data if isinstance(data, dict) else None,
                method="GET",
                note=f"invalid response: {e}",
            )
            raise RequestError(f"invalid {path} response: {e}") from e
        self._transport._record_exchange(
            path,
            None,
            resp.status_code,
            dict(resp.headers),
            resp.text,
            decoded=data,
            method="GET",
        )
        return entries

    async def models(self) -> list[str]:
        """List the model IDs the server advertises (GET {base_url}/models).

        Standard OpenAI-compatible discovery endpoint. Returns the `id` of
        every entry in `data`, in server order. Raises RequestError on
        transport/HTTP errors (no retries, like `chat`).
        """
        return [entry["id"] for entry in await self._listing("/models", _model_entry)]

    async def models_info(self) -> list[dict[str, Any]]:
        """List the server's models with all the metadata it provides for them.

        Two requests: GET {base_url}/models, then GET {base_url}/model/info
        (the LiteLLM proxy's metadata endpoint — `mode`, token limits,
        capability flags, pricing…; other servers usually answer 404).
        Each element is the server's `/models` entry untouched, plus `info`:
        every `/model/info` entry naming that model (by `model_name`,
        `model_info.key` or `litellm_params.model`), in server order and
        passed through as sent. One name can front several deployments, so
        `info` is a list — empty when nothing matched. A `/models` entry
        that already has an `info` field keeps it, and its records go under
        `llmping_info`. An entry naming no listed model is appended as a
        bare `{"info": [entry]}`, so nothing the server sent is dropped.

        Raises RequestError when either request fails or answers a malformed
        body (no retries).
        """
        models = await self._listing("/models", _model_entry)
        info = await self._listing("/model/info", _info_entry)
        return _join_model_info(models, info)

    async def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        stream: bool = False,
        tools: list[dict] | None = None,
        tool_choice: dict | str | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        stop: list[str] | str | None = None,
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
        extra_body: dict | None = None,
        stream_options: dict | None = None,
    ) -> ChatResult:
        if extra_body and "n" in extra_body:
            n = extra_body["n"]
            if isinstance(n, bool) or not isinstance(n, int) or n != 1:
                raise RequestError("n must be 1 for llmping's single-answer probe")
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if stop is not None:
            payload["stop"] = stop
        if response_format is not None:
            payload["response_format"] = response_format
        if reasoning_effort is not None:
            # One spelling on the CLI; each dialect translates it (chat keeps
            # it as-is, Responses nests it under `reasoning`, Anthropic under
            # `output_config`). `--extra-body` still wins, as with any field.
            payload["reasoning_effort"] = reasoning_effort
        if extra_body:
            payload.update(extra_body)  # shallow merge into top level
        if self.api == "responses":
            return await self._chat_responses(payload)
        if self.api == "anthropic":
            return await self._chat_anthropic(payload)
        # Branch on the *payload*, not the argument: `--extra-body
        # '{"stream": false}'` is a legitimate override (e.g. a flaky
        # proxy), and the wire format must follow it — parsing a plain
        # JSON body as SSE reports a healthy server as an empty-reply loss.
        if payload["stream"]:
            if "stream_options" not in payload:
                payload["stream_options"] = (
                    stream_options if stream_options is not None else {"include_usage": True}
                )
            return await self._chat_stream(payload)
        return await self._chat_plain(payload)

    async def _chat_plain(self, payload: dict) -> ChatResult:
        return await openai_chat.chat_plain(payload, self._transport)

    async def _chat_stream(self, payload: dict) -> ChatResult:
        return await openai_chat.chat_stream(payload, self._transport)

    async def _chat_anthropic(self, payload: dict) -> ChatResult:
        return await anthropic.chat(payload, self._transport)

    async def _chat_responses(self, payload: dict) -> ChatResult:
        return await responses.chat(payload, self._transport)
