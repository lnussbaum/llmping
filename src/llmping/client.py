"""Async httpx core: manual SSE parsing,
client-side timestamps, NO silent retries — a retry would corrupt latency
and loss semantics. All traffic goes over httpx: OpenAI chat completions,
Anthropic Messages, or OpenAI Responses, plus model listing.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from llmping.rundir import redact_headers

DEFAULT_TIMEOUT = 60.0
ANTHROPIC_VERSION = "2023-06-01"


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


def _int_or_none(value: Any) -> int | None:
    # JSON true is an int in Python; it is not a token count.
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_usage(raw: Any) -> Usage | None:
    if not isinstance(raw, dict) or not raw:
        return None
    details = raw.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Usage(
        completion_tokens=_int_or_none(raw.get("completion_tokens")),
        prompt_tokens=_int_or_none(raw.get("prompt_tokens")),
        cached_tokens=_int_or_none(cached),
    )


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
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    streamed: bool = False
    usage_source: str = "none"  # "server" | "none"

    @property
    def output_tokens(self) -> int | None:
        """Server-reported completion tokens, or None when the server sent
        no usage block — a chunk count is NOT a token count, and a
        mislabeled number is worse than a missing one."""
        if self.usage and self.usage.completion_tokens is not None:
            return self.usage.completion_tokens
        return None


def _anthropic_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate the internal OpenAI-shaped payload to Anthropic Messages.

    The scenario layer keeps speaking the OpenAI shape (assistant tool_calls,
    role="tool" results); only the wire format changes. Assistant tool_calls
    become tool_use blocks; consecutive tool results become one user message
    of tool_result blocks (Anthropic's required shape).
    """
    messages: list[dict[str, Any]] = []
    system_parts: list[str] = []
    pending_results: list[dict[str, Any]] = []

    def flush_results() -> None:
        if pending_results:
            messages.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for message in payload.get("messages") or []:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if content:
                system_parts.append(str(content))
            continue
        if role == "tool":
            pending_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id") or "",
                    "content": content if isinstance(content, str) else json.dumps(content),
                }
            )
            continue
        flush_results()
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": content})
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (ValueError, TypeError):
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_{len(messages)}_{len(blocks)}",
                        "name": fn.get("name") or "",
                        "input": args,
                    }
                )
            messages.append(
                {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}
            )
        else:
            messages.append(
                {"role": "user", "content": content if isinstance(content, str) else content or ""}
            )
    flush_results()

    request: dict[str, Any] = {
        "model": payload["model"],
        "messages": messages,
        "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens") or 4096,
        "stream": bool(payload.get("stream")),
    }
    if system_parts:
        request["system"] = "\n\n".join(system_parts)
    tools = payload.get("tools")
    if tools is not None:
        request["tools"] = [
            {
                "name": (tool.get("function") or {}).get("name") or "",
                "description": (tool.get("function") or {}).get("description") or "",
                "input_schema": (tool.get("function") or {}).get("parameters")
                or {"type": "object", "properties": {}},
            }
            for tool in tools
        ]
    choice = payload.get("tool_choice")
    if choice is not None:
        if choice == "auto":
            request["tool_choice"] = {"type": "auto"}
        elif choice == "none":
            request["tool_choice"] = {"type": "none"}
        elif choice == "required":
            request["tool_choice"] = {"type": "any"}
        elif isinstance(choice, dict) and choice.get("type") == "function":
            request["tool_choice"] = {
                "type": "tool",
                "name": (choice.get("function") or {}).get("name") or "",
            }
    if payload.get("stop") is not None:
        stop = payload["stop"]
        request["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    for key in ("temperature", "top_p", "top_k", "thinking", "metadata", "output_config"):
        if payload.get(key) is not None:
            request[key] = payload[key]
    # reasoning_effort is the chat-completions spelling; the Messages API's
    # equivalent is output_config.effort. Merge with any output_config a
    # caller supplied (extra-body), keeping the effort level explicit.
    effort = payload.get("reasoning_effort")
    if effort is not None:
        existing = request.get("output_config")
        request["output_config"] = (
            {**existing, "effort": effort} if isinstance(existing, dict) else {"effort": effort}
        )
    # Preserve fields arriving through --extra-body (e.g. top_p) while
    # dropping the OpenAI-only knobs Anthropic would reject.
    openai_only = {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "tools",
        "tool_choice",
        "temperature",
        "reasoning_effort",
        "seed",
        "stop",
        "response_format",
        "stream_options",
    }
    for key, value in payload.items():
        if key not in openai_only and key not in request and value is not None:
            request[key] = value
    return request


def _merge_usage(result: ChatResult, raw: Any) -> None:
    """Merge an Anthropic usage block (message_start or message_delta).

    Anthropic's `input_tokens` counts only the uncached tail: the prompt is
    split across `input_tokens`, `cache_creation_input_tokens` and
    `cache_read_input_tokens`. Sum them so the reported input size matches
    OpenAI's inclusive `prompt_tokens` (otherwise a cached/padded prompt
    looks like it was never sent). `cached_tokens` stays the read bucket
    (cache hits), not cache writes."""
    if not isinstance(raw, dict):
        return
    usage = result.usage or Usage()
    completion = _int_or_none(raw.get("output_tokens"))
    cached = _int_or_none(raw.get("cache_read_input_tokens"))
    parts = [
        _int_or_none(raw.get("input_tokens")),
        _int_or_none(raw.get("cache_creation_input_tokens")),
        cached,
    ]
    if completion is not None:
        usage.completion_tokens = completion
    # A message_delta that echoes zeroed input buckets must not wipe the
    # message_start total (a real prompt is never zero tokens).
    total = sum(part for part in parts if part is not None)
    if total:
        usage.prompt_tokens = total
    if cached is not None and (cached or usage.cached_tokens is None):
        usage.cached_tokens = cached
    result.usage = usage
    result.usage_source = "server"


def _responses_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate the internal OpenAI-chat-shaped payload to the Responses API.

    `messages` become `input` items: user strings, assistant function_call
    items, and function_call_output items. The system prompt becomes
    `instructions`; max_tokens becomes max_output_tokens. `store: false` is
    the default so a probe does not leave conversations on the server.
    """
    items: list[dict[str, Any]] = []
    system_parts: list[str] = []
    for message in payload.get("messages") or []:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if content:
                system_parts.append(str(content))
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id") or "",
                    "output": content if isinstance(content, str) else json.dumps(content),
                }
            )
            continue
        if role == "assistant":
            if content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    }
                )
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or f"call_{len(items)}",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
        else:
            items.append(
                {"role": "user", "content": content if isinstance(content, str) else content or ""}
            )

    request: dict[str, Any] = {
        "model": payload["model"],
        "input": items,
        "max_output_tokens": payload.get("max_tokens")
        or payload.get("max_completion_tokens")
        or 4096,
        "stream": bool(payload.get("stream")),
        "store": bool(payload.get("store", False)),
    }
    if system_parts:
        request["instructions"] = "\n\n".join(system_parts)
    tools = payload.get("tools")
    if tools is not None:
        request["tools"] = [
            {
                "type": "function",
                "name": (tool.get("function") or {}).get("name") or "",
                "description": (tool.get("function") or {}).get("description") or "",
                "parameters": (tool.get("function") or {}).get("parameters")
                or {"type": "object", "properties": {}},
                "strict": False,
            }
            for tool in tools
        ]
    choice = payload.get("tool_choice")
    if choice is not None:
        if choice in ("auto", "none", "required"):
            request["tool_choice"] = choice
        elif isinstance(choice, dict) and choice.get("type") == "function":
            request["tool_choice"] = {
                "type": "function",
                "name": (choice.get("function") or {}).get("name") or "",
            }
    for key in ("temperature", "top_p", "reasoning", "text", "metadata", "parallel_tool_calls"):
        if payload.get(key) is not None:
            request[key] = payload[key]
    # reasoning_effort is the chat-completions spelling; the Responses API
    # nests it as reasoning.effort (merging any other reasoning options).
    effort = payload.get("reasoning_effort")
    if effort is not None:
        existing = request.get("reasoning")
        request["reasoning"] = (
            {**existing, "effort": effort} if isinstance(existing, dict) else {"effort": effort}
        )
    chat_only = {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "tools",
        "tool_choice",
        "temperature",
        "reasoning_effort",
        "seed",
        "stop",
        "response_format",
        "stream_options",
    }
    for key, value in payload.items():
        if key not in chat_only and key not in request and value is not None:
            request[key] = value
    return request


def _responses_arguments(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value or {})


def _merge_responses_usage(result: ChatResult, raw: Any) -> None:
    if not isinstance(raw, dict):
        return
    details = raw.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    usage = result.usage or Usage()
    completion = _int_or_none(raw.get("output_tokens"))
    prompt = _int_or_none(raw.get("input_tokens"))
    cached_count = _int_or_none(cached)
    if completion is not None:
        usage.completion_tokens = completion
    if prompt is not None:
        usage.prompt_tokens = prompt
    if cached_count is not None:
        usage.cached_tokens = cached_count
    result.usage = usage
    result.usage_source = "server"


def _parse_responses_output(result: ChatResult, output: Any) -> None:
    for item in output or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    result.content += part.get("text") or ""
        elif kind == "function_call":
            result.tool_calls.append(
                ToolCall(
                    id=item.get("call_id") or item.get("id"),
                    name=item.get("name") or "",
                    arguments=_responses_arguments(item.get("arguments")),
                )
            )
        elif kind == "reasoning":
            result.reasoning_channel = True
            for part in item.get("summary") or []:
                if isinstance(part, dict) and part.get("type") == "summary_text":
                    result.reasoning_content += part.get("text") or ""
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "reasoning_text":
                    result.reasoning_content += part.get("text") or ""


class LLMClient:
    """One async httpx client for ping. base_url is the API prefix; the
    chat endpoint is `/chat/completions` (OpenAI), `/messages` (Anthropic),
    or `/responses` (OpenAI Responses); `--list-models` uses `/models`."""

    def __init__(
        self,
        base_url: str,
        token: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        api: str = "openai",
        dump_exchange: Callable[[dict[str, Any]], None] | None = None,
        headers: Mapping[str, str] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.api = api
        self.headers = dict(headers or {})
        self._dump = dump_exchange
        self._client: httpx.AsyncClient | None = None

    def _record_exchange(
        self,
        path: str,
        payload: dict | None,
        status: int | None,
        resp_headers: dict[str, str],
        body_raw: str | None,
        decoded: Any = None,
        *,
        method: str = "POST",
        note: str | None = None,
    ) -> None:
        """One JSONL exchange line (opt-in via --dump-traffic).

        Bodies appear twice: `body_raw` (whatever hit the wire — SSE frames
        as text) and `body` (decoded — parsed JSON dict, or a list of parsed
        frames for streams). Credential-bearing headers are masked. GETs
        (e.g. `/models`) pass `method="GET"` and no request body.
        """
        if self._dump is None:
            return
        auth_header = "x-api-key" if self.api == "anthropic" else "authorization"
        request_headers: dict[str, str] = {auth_header: "***"} if self.token else {}
        request_headers.update(self.headers)
        request: dict[str, Any] = {
            "method": method,
            "url": self.base_url + path,
            "headers": redact_headers(request_headers),
        }
        if payload is not None:
            request["body"] = payload
        self._dump(
            {
                "kind": path.strip("/").replace("/", "."),
                "request": request,
                "response": {
                    "status": status,
                    "headers": redact_headers(resp_headers),
                    "body_raw": body_raw,
                    "body": decoded,
                },
                "note": note,
            }
        )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers: dict[str, str] = {}
            if self.api == "anthropic":
                headers["anthropic-version"] = ANTHROPIC_VERSION
                if self.token:
                    headers["x-api-key"] = self.token
            elif self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            # Custom headers come last so an explicit provider header wins
            # over the built-in auth/protocol defaults.
            headers.update(self.headers)
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                # httpx never retries by default; explicit here for emphasis.
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def _request(
        self, method: Literal["GET", "POST"], path: str, payload: dict | None = None
    ) -> httpx.Response:
        """One non-streaming request, sharing timeout/HTTP error handling
        (no retries, like the stream path). Failures are recorded."""
        http = await self._get_client()
        try:
            # --timeout is the whole request, not a per-read inactivity gap:
            # a trickle would otherwise keep the request alive forever.
            async with asyncio.timeout(self.timeout):
                if method == "GET":
                    resp = await http.get(path)
                else:
                    resp = await http.post(path, json=payload)
        except (httpx.TimeoutException, TimeoutError) as e:
            self._record_exchange(
                path,
                payload,
                None,
                {},
                None,
                method=method,
                note=f"timeout after {self.timeout}s",
            )
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            self._record_exchange(
                path,
                payload,
                None,
                {},
                None,
                method=method,
                note=f"{type(e).__name__}: {e}",
            )
            raise RequestError(f"{type(e).__name__}: {e}") from e
        if resp.status_code >= 400:
            body = resp.text
            self._record_exchange(
                path, payload, resp.status_code, dict(resp.headers), body, method=method
            )
            raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
        return resp

    # ------------------------------------------------------------------ models
    async def models(self) -> list[str]:
        """List the model IDs the server advertises (GET {base_url}/models).

        Standard OpenAI-compatible discovery endpoint. Returns the `id` of
        every entry in `data`, in server order. Raises RequestError on
        transport/HTTP errors (no retries, like `chat`).
        """
        resp = await self._request("GET", "/models")
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
        except ValueError as e:
            self._record_exchange(
                "/models",
                None,
                resp.status_code,
                dict(resp.headers),
                resp.text,
                method="GET",
                note=f"invalid response: {e}",
            )
            raise RequestError(f"invalid /models response: {e}") from e
        self._record_exchange(
            "/models",
            None,
            resp.status_code,
            dict(resp.headers),
            resp.text,
            decoded=data,
            method="GET",
        )
        entries = data.get("data")
        return [e["id"] for e in (entries or []) if isinstance(e, dict) and e.get("id")]

    # ------------------------------------------------------------------ chat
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
            if stream_options is None:
                stream_options = {"include_usage": True}
            payload["stream_options"] = stream_options
            return await self._chat_stream(payload)
        return await self._chat_plain(payload)

    async def _chat_plain(self, payload: dict) -> ChatResult:
        t0 = time.perf_counter()
        resp = await self._request("POST", "/chat/completions", payload)
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
        except ValueError as e:
            self._record_exchange(
                "/chat/completions",
                payload,
                resp.status_code,
                dict(resp.headers),
                resp.text,
                note=f"invalid response: {e}",
            )
            raise RequestError(f"invalid chat response: {e}") from e
        self._record_exchange(
            "/chat/completions",
            payload,
            resp.status_code,
            dict(resp.headers),
            resp.text,
            decoded=data,
        )
        result = ChatResult(usage_source="none")
        # The plain (non-stream) path has no first-token time — ttft stays
        # None — but e2e is the whole request latency (the path is
        # reachable from ping via `--extra-body '{"stream": false}'`).
        result.e2e_ms = (time.perf_counter() - t0) * 1000
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        result.content = msg.get("content") or ""
        result.reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if "reasoning_content" in msg or "reasoning" in msg:
            result.reasoning_channel = True
        result.finish_reason = choice.get("finish_reason")
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            result.tool_calls.append(
                ToolCall(
                    id=tc.get("id"), name=fn.get("name") or "", arguments=fn.get("arguments") or ""
                )
            )
        usage = _parse_usage(data.get("usage"))
        if usage:
            result.usage = usage
            result.usage_source = "server"
        return result

    async def _error_body(self, resp: httpx.Response) -> str:
        """Read the whole error body: its tail carries the useful part (the
        upstream/model group in a proxy's wrapped error), and --dump-traffic
        records it verbatim for diagnosis. The request's total deadline
        bounds the read, not an arbitrary byte cut."""
        chunks = [chunk async for chunk in resp.aiter_bytes()]
        return b"".join(chunks).decode(errors="replace")

    def _decode_json(
        self,
        resp: httpx.Response,
        path: str,
        payload: dict | None,
        *,
        method: str = "POST",
    ) -> dict[str, Any]:
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
        except ValueError as e:
            self._record_exchange(
                path,
                payload,
                resp.status_code,
                dict(resp.headers),
                resp.text,
                method=method,
                note=f"invalid response: {e}",
            )
            raise RequestError(f"invalid {path} response: {e}") from e
        return data

    # -------------------------------------------------------------- responses
    async def _chat_responses(self, payload: dict) -> ChatResult:
        request = _responses_request(payload)
        if request["stream"]:
            return await self._chat_responses_stream(request)
        return await self._chat_responses_plain(request)

    async def _chat_responses_plain(self, request: dict) -> ChatResult:
        t0 = time.perf_counter()
        resp = await self._request("POST", "/responses", request)
        data = self._decode_json(resp, "/responses", request)
        self._record_exchange(
            "/responses", request, resp.status_code, dict(resp.headers), resp.text, decoded=data
        )
        result = ChatResult(usage_source="none")
        result.e2e_ms = (time.perf_counter() - t0) * 1000
        _merge_responses_usage(result, data.get("usage"))
        _parse_responses_output(result, data.get("output") or [])
        result.finish_reason = data.get("status")
        return result

    async def _chat_responses_stream(self, request: dict) -> ChatResult:
        result = ChatResult(streamed=True)
        first_token_t: float | None = None
        t0 = time.perf_counter()
        http = await self._get_client()
        raw_lines: list[str] = []
        frames: list[Any] = []
        status = 200
        resp_headers: dict[str, str] = {}
        saw_done = False
        malformed = False
        stream_error: str | None = None
        try:
            async with (
                asyncio.timeout(self.timeout),
                http.stream("POST", "/responses", json=request) as resp,
            ):
                status = resp.status_code
                resp_headers = dict(resp.headers)
                if resp.status_code >= 400:
                    body = await self._error_body(resp)
                    self._record_exchange("/responses", request, status, resp_headers, body)
                    raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
                async for line in resp.aiter_lines():
                    if self._dump is not None:
                        raw_lines.append(line)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":  # tolerated; not part of the API
                        saw_done = True
                        break
                    now = time.perf_counter()
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        malformed = True
                        if self._dump is not None:
                            frames.append(data_str)
                        continue
                    if not isinstance(event, dict):
                        malformed = True
                        if self._dump is not None:
                            frames.append(event)
                        continue
                    if self._dump is not None:
                        frames.append(event)
                    kind = event.get("type")
                    if kind == "response.output_item.added":
                        item = event.get("item") or {}
                        if item.get("type") == "reasoning":
                            result.reasoning_channel = True
                        if first_token_t is None:
                            first_token_t = now
                    elif kind in ("response.output_text.delta", "response.refusal.delta"):
                        result.content += event.get("delta") or ""
                        if first_token_t is None:
                            first_token_t = now
                    elif kind in (
                        "response.reasoning_summary_text.delta",
                        "response.reasoning_text.delta",
                    ):
                        result.reasoning_content += event.get("delta") or ""
                        result.reasoning_channel = True
                        if first_token_t is None:
                            first_token_t = now
                    elif kind == "response.function_call_arguments.delta":
                        if first_token_t is None:
                            first_token_t = now
                    elif kind == "response.output_item.done":
                        item = event.get("item") or {}
                        if item.get("type") == "function_call":
                            result.tool_calls.append(
                                ToolCall(
                                    id=item.get("call_id") or item.get("id"),
                                    name=item.get("name") or "",
                                    arguments=_responses_arguments(item.get("arguments")),
                                )
                            )
                    elif kind in (
                        "response.completed",
                        "response.incomplete",
                        "response.failed",
                    ):
                        saw_done = True
                        response = event.get("response") or {}
                        _merge_responses_usage(result, response.get("usage"))
                        if response.get("status"):
                            result.finish_reason = response["status"]
                        if kind == "response.failed":
                            err = response.get("error") or {}
                            stream_error = err.get("message") or "responses stream failed"
                        # The completed response carries the full output. Fill
                        # any gap a stream that only sent item/done events left,
                        # without duplicating text that already arrived as deltas.
                        fallback = ChatResult()
                        _parse_responses_output(fallback, response.get("output") or [])
                        if not result.content:
                            result.content = fallback.content
                        if not result.reasoning_content:
                            result.reasoning_content = fallback.reasoning_content
                        if not result.tool_calls:
                            result.tool_calls = fallback.tool_calls
                        result.reasoning_channel = (
                            result.reasoning_channel or fallback.reasoning_channel
                        )
                    elif kind == "error":
                        err = event.get("error") or {}
                        stream_error = err.get("message") or "responses stream error"
                        break
            end_t = time.perf_counter()
            self._record_exchange(
                "/responses", request, status, resp_headers, "\n".join(raw_lines), decoded=frames
            )
            if malformed:
                raise RequestError("malformed SSE data frame")
            if stream_error is not None:
                raise RequestError(stream_error)
            if not saw_done:
                raise RequestError("stream ended without response.completed")
        except (httpx.TimeoutException, TimeoutError) as e:
            self._record_exchange(
                "/responses",
                request,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"timeout after {self.timeout}s",
            )
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            self._record_exchange(
                "/responses",
                request,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"{type(e).__name__}: {e}",
            )
            raise RequestError(f"{type(e).__name__}: {e}") from e

        result.ttft_ms = (first_token_t - t0) * 1000 if first_token_t is not None else None
        result.e2e_ms = (end_t - t0) * 1000
        return result

    # ------------------------------------------------------------- anthropic
    async def _chat_anthropic(self, payload: dict) -> ChatResult:
        request = _anthropic_request(payload)
        if request["stream"]:
            return await self._chat_anthropic_stream(request)
        return await self._chat_anthropic_plain(request)

    async def _chat_anthropic_plain(self, request: dict) -> ChatResult:
        t0 = time.perf_counter()
        resp = await self._request("POST", "/messages", request)
        data = self._decode_json(resp, "/messages", request)
        self._record_exchange(
            "/messages", request, resp.status_code, dict(resp.headers), resp.text, decoded=data
        )
        result = ChatResult(usage_source="none")
        result.e2e_ms = (time.perf_counter() - t0) * 1000
        _merge_usage(result, data.get("usage"))
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                result.content += block.get("text") or ""
            elif kind == "thinking":
                result.reasoning_content += block.get("thinking") or ""
                result.reasoning_channel = True
            elif kind == "tool_use":
                args = block.get("input")
                result.tool_calls.append(
                    ToolCall(
                        id=block.get("id"),
                        name=block.get("name") or "",
                        arguments=json.dumps(args if isinstance(args, dict) else {}),
                    )
                )
        result.finish_reason = data.get("stop_reason")
        return result

    async def _chat_anthropic_stream(self, request: dict) -> ChatResult:
        result = ChatResult(streamed=True)
        first_token_t: float | None = None
        t0 = time.perf_counter()
        http = await self._get_client()
        raw_lines: list[str] = []
        frames: list[Any] = []
        status = 200
        resp_headers: dict[str, str] = {}
        saw_stop = False
        malformed = False
        stream_error: str | None = None
        blocks: dict[int, dict[str, Any]] = {}
        try:
            async with (
                asyncio.timeout(self.timeout),
                http.stream("POST", "/messages", json=request) as resp,
            ):
                status = resp.status_code
                resp_headers = dict(resp.headers)
                if resp.status_code >= 400:
                    body = await self._error_body(resp)
                    self._record_exchange("/messages", request, status, resp_headers, body)
                    raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
                async for line in resp.aiter_lines():
                    if self._dump is not None:
                        raw_lines.append(line)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    now = time.perf_counter()
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        malformed = True
                        if self._dump is not None:
                            frames.append(data_str)
                        continue
                    if not isinstance(event, dict):
                        malformed = True
                        if self._dump is not None:
                            frames.append(event)
                        continue
                    if self._dump is not None:
                        frames.append(event)
                    kind = event.get("type")
                    if kind == "message_start":
                        message = event.get("message") or {}
                        _merge_usage(result, message.get("usage"))
                    elif kind == "content_block_start":
                        index = event.get("index", 0)
                        block = event.get("content_block") or {}
                        btype = block.get("type")
                        state: dict[str, Any] = {"type": btype}
                        if btype == "tool_use":
                            state["id"] = block.get("id")
                            state["name"] = block.get("name") or ""
                            state["args"] = ""
                        blocks[index] = state
                        if btype in ("thinking", "redacted_thinking"):
                            result.reasoning_channel = True
                        if first_token_t is None:
                            first_token_t = now
                    elif kind == "content_block_delta":
                        index = event.get("index", 0)
                        delta = event.get("delta") or {}
                        dtype = delta.get("type")
                        state = blocks.setdefault(index, {"type": "text"})
                        if dtype == "text_delta":
                            text = delta.get("text") or ""
                            state["text"] = state.get("text", "") + text
                            result.content += text
                        elif dtype == "thinking_delta":
                            text = delta.get("thinking") or ""
                            state["thinking"] = state.get("thinking", "") + text
                            result.reasoning_content += text
                            result.reasoning_channel = True
                        elif dtype == "signature_delta":
                            state["signature"] = delta.get("signature")
                        elif dtype == "input_json_delta":
                            partial = delta.get("partial_json") or ""
                            state["args"] = state.get("args", "") + partial
                        if first_token_t is None:
                            first_token_t = now
                    elif kind == "content_block_stop":
                        index = event.get("index", 0)
                        stopped = blocks.get(index)
                        if stopped and stopped.get("type") == "tool_use":
                            raw_args = stopped.get("args") or "{}"
                            try:
                                args = json.loads(raw_args)
                            except json.JSONDecodeError:
                                args = {}
                            if not isinstance(args, dict):
                                args = {}
                            result.tool_calls.append(
                                ToolCall(
                                    id=stopped.get("id"),
                                    name=stopped.get("name") or "",
                                    arguments=json.dumps(args),
                                )
                            )
                    elif kind == "message_delta":
                        delta = event.get("delta") or {}
                        if delta.get("stop_reason"):
                            result.finish_reason = delta["stop_reason"]
                            saw_stop = True
                        _merge_usage(result, event.get("usage"))
                    elif kind == "message_stop":
                        saw_stop = True
                    elif kind == "error":
                        err = event.get("error") or {}
                        stream_error = err.get("message") or "anthropic stream error"
                        break
            end_t = time.perf_counter()
            self._record_exchange(
                "/messages", request, status, resp_headers, "\n".join(raw_lines), decoded=frames
            )
            if malformed:
                raise RequestError("malformed SSE data frame")
            if stream_error is not None:
                raise RequestError(stream_error)
            if not saw_stop:
                raise RequestError("stream ended without message_stop")
        except (httpx.TimeoutException, TimeoutError) as e:
            self._record_exchange(
                "/messages",
                request,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"timeout after {self.timeout}s",
            )
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            self._record_exchange(
                "/messages",
                request,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"{type(e).__name__}: {e}",
            )
            raise RequestError(f"{type(e).__name__}: {e}") from e

        result.ttft_ms = (first_token_t - t0) * 1000 if first_token_t is not None else None
        result.e2e_ms = (end_t - t0) * 1000
        return result

    async def _chat_stream(self, payload: dict) -> ChatResult:
        result = ChatResult(streamed=True)
        first_token_t: float | None = None
        tool_acc: dict[int, dict[str, Any]] = {}
        t0 = time.perf_counter()
        http = await self._get_client()
        raw_lines: list[str] = []
        frames: list[Any] = []
        status = 200
        resp_headers: dict[str, str] = {}
        # A reply is complete only with [DONE] or a finish_reason; EOF with
        # neither is a truncated stream (a healthy-looking ghost reply).
        saw_done = False
        saw_finish = False
        malformed = False
        try:
            async with (
                asyncio.timeout(self.timeout),
                http.stream("POST", "/chat/completions", json=payload) as resp,
            ):
                status = resp.status_code
                resp_headers = dict(resp.headers)
                if resp.status_code >= 400:
                    body = await self._error_body(resp)
                    self._record_exchange("/chat/completions", payload, status, resp_headers, body)
                    raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
                async for line in resp.aiter_lines():
                    if self._dump is not None:  # only --dump-traffic needs the raw stream
                        raw_lines.append(line)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        saw_done = True
                        if self._dump is not None:
                            frames.append("[DONE]")
                        break
                    now = time.perf_counter()
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        malformed = True
                        if self._dump is not None:
                            frames.append(data_str)  # unparseable frame kept verbatim
                        continue
                    if not isinstance(chunk, dict):
                        malformed = True
                        if self._dump is not None:
                            frames.append(chunk)
                        continue
                    if self._dump is not None:
                        frames.append(chunk)

                    usage = _parse_usage(chunk.get("usage"))
                    if usage:
                        result.usage = usage
                        result.usage_source = "server"
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if choice.get("finish_reason"):
                            result.finish_reason = choice["finish_reason"]
                            saw_finish = True
                        content = delta.get("content")
                        if content:
                            result.content += content
                            if first_token_t is None:
                                first_token_t = now
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if "reasoning_content" in delta or "reasoning" in delta:
                            # channel presence — even empty — marks thinking mode
                            result.reasoning_channel = True
                        if rc:
                            result.reasoning_content += rc
                            if first_token_t is None:
                                first_token_t = now
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
                            acc = tool_acc.setdefault(idx, {"id": None, "name": "", "args": []})
                            if tc.get("id"):
                                acc["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                acc["name"] = fn["name"]
                            if fn.get("arguments"):
                                acc["args"].append(fn["arguments"])
                            if first_token_t is None:
                                first_token_t = now
            end_t = time.perf_counter()
            self._record_exchange(
                "/chat/completions",
                payload,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
            )
            # Recorded first so --dump-traffic still has the broken exchange.
            if malformed:
                raise RequestError("malformed SSE data frame")
            if not saw_done and not saw_finish:
                raise RequestError("stream ended without [DONE] or finish_reason")
        except (httpx.TimeoutException, TimeoutError) as e:
            self._record_exchange(
                "/chat/completions",
                payload,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"timeout after {self.timeout}s",
            )
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            self._record_exchange(
                "/chat/completions",
                payload,
                status,
                resp_headers,
                "\n".join(raw_lines),
                decoded=frames,
                note=f"{type(e).__name__}: {e}",
            )
            raise RequestError(f"{type(e).__name__}: {e}") from e

        result.ttft_ms = (first_token_t - t0) * 1000 if first_token_t is not None else None
        result.e2e_ms = (end_t - t0) * 1000
        result.tool_calls = [
            ToolCall(id=a["id"], name=a["name"], arguments="".join(a["args"]))
            for _, a in sorted(tool_acc.items())
        ]
        return result
