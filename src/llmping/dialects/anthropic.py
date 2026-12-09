"""Anthropic Messages request translation and response handling."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from llmping.models import ChatResult, RequestError, ToolCall, Usage, int_or_none
from llmping.sse import iter_events
from llmping.transport import HttpTransport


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
    if payload.get("system") is not None:
        # A native Messages field supplied through extra_body wins over the
        # system prompt derived from the canonical conversation.
        request["system"] = payload["system"]
    elif system_parts:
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
            # Native extra_body values, including a nested effort, win over
            # the dedicated flag while unrelated native options survive.
            {"effort": effort, **existing} if isinstance(existing, dict) else {"effort": effort}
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
    completion = int_or_none(raw.get("output_tokens"))
    cached = int_or_none(raw.get("cache_read_input_tokens"))
    parts = [
        int_or_none(raw.get("input_tokens")),
        int_or_none(raw.get("cache_creation_input_tokens")),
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


async def chat(payload: dict, transport: HttpTransport) -> ChatResult:
    request = _anthropic_request(payload)
    if request["stream"]:
        return await chat_stream(request, transport)
    return await chat_plain(request, transport)


async def chat_plain(request: dict, transport: HttpTransport) -> ChatResult:
    t0 = time.perf_counter()
    resp = await transport._request("POST", "/messages", request)
    data = transport._decode_json(resp, "/messages", request)
    transport._record_exchange(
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


async def chat_stream(request: dict, transport: HttpTransport) -> ChatResult:
    result = ChatResult(streamed=True)
    first_token_t: float | None = None
    t0 = time.perf_counter()
    http = await transport._get_client()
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
            asyncio.timeout(transport.timeout),
            http.stream("POST", "/messages", json=request) as resp,
        ):
            status = resp.status_code
            resp_headers = dict(resp.headers)
            if resp.status_code >= 400:
                body = await transport._error_body(resp)
                transport._record_exchange("/messages", request, status, resp_headers, body)
                raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
            async for frame in iter_events(
                resp.aiter_lines(),
                on_line=raw_lines.append if transport._dump is not None else None,
            ):
                now = time.perf_counter()
                event = frame.value
                if frame.malformed:
                    malformed = True
                    if transport._dump is not None:
                        frames.append(event)
                    continue
                if transport._dump is not None:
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
                    has_output = (
                        (btype == "tool_use" and bool(block.get("name") or block.get("id")))
                        or (btype == "text" and bool(block.get("text")))
                        or (btype == "thinking" and bool(block.get("thinking")))
                        or (btype == "redacted_thinking" and bool(block.get("data")))
                    )
                    if has_output and first_token_t is None:
                        first_token_t = now
                elif kind == "content_block_delta":
                    index = event.get("index", 0)
                    delta = event.get("delta") or {}
                    dtype = delta.get("type")
                    state = blocks.setdefault(index, {"type": "text"})
                    has_output = False
                    if dtype == "text_delta":
                        text = delta.get("text") or ""
                        state["text"] = state.get("text", "") + text
                        result.content += text
                        has_output = bool(text)
                    elif dtype == "thinking_delta":
                        text = delta.get("thinking") or ""
                        state["thinking"] = state.get("thinking", "") + text
                        result.reasoning_content += text
                        result.reasoning_channel = True
                        has_output = bool(text)
                    elif dtype == "signature_delta":
                        state["signature"] = delta.get("signature")
                    elif dtype == "input_json_delta":
                        partial = delta.get("partial_json") or ""
                        state["args"] = state.get("args", "") + partial
                        has_output = bool(partial)
                    if has_output and first_token_t is None:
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
                    _merge_usage(result, event.get("usage"))
                elif kind == "message_stop":
                    saw_stop = True
                elif kind == "error":
                    err = event.get("error") or {}
                    stream_error = err.get("message") or "anthropic stream error"
                    break
        end_t = time.perf_counter()
        transport._record_exchange(
            "/messages", request, status, resp_headers, "\n".join(raw_lines), decoded=frames
        )
        if malformed:
            raise RequestError("malformed SSE data frame")
        if stream_error is not None:
            raise RequestError(stream_error)
        if not saw_stop:
            raise RequestError("stream ended without message_stop")
    except (httpx.TimeoutException, TimeoutError) as e:
        transport._record_exchange(
            "/messages",
            request,
            status,
            resp_headers,
            "\n".join(raw_lines),
            decoded=frames,
            note=f"timeout after {transport.timeout}s",
        )
        raise RequestError(f"timeout after {transport.timeout}s") from e
    except httpx.HTTPError as e:
        transport._record_exchange(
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
