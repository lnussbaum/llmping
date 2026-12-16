"""OpenAI Responses request translation and response handling."""

from __future__ import annotations

import json
import time
from typing import Any

from llmping import fingerprint
from llmping.models import ChatResult, RequestError, ToolCall, Usage, int_or_none
from llmping.transport import HttpTransport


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

    max_output_tokens = payload.get("max_output_tokens")
    if max_output_tokens is None:
        max_output_tokens = (
            payload.get("max_tokens") or payload.get("max_completion_tokens") or 4096
        )
    request: dict[str, Any] = {
        "model": payload["model"],
        # Native Responses fields supplied through extra_body take
        # precedence over values translated from the canonical chat shape.
        "input": payload["input"] if payload.get("input") is not None else items,
        "max_output_tokens": max_output_tokens,
        "stream": bool(payload.get("stream")),
        "store": bool(payload.get("store", False)),
    }
    if payload.get("instructions") is not None:
        request["instructions"] = payload["instructions"]
    elif system_parts:
        request["instructions"] = "\n\n".join(system_parts)
    tools = payload.get("tools")
    if tools is not None:
        request["tools"] = [
            # Already-native Responses tools pass through unchanged; only
            # OpenAI-chat function wrappers need translation.
            tool
            if "function" not in tool
            else {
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
        elif isinstance(choice, dict) and choice.get("type") == "function" and "function" in choice:
            request["tool_choice"] = {
                "type": "function",
                "name": (choice.get("function") or {}).get("name") or "",
            }
        elif isinstance(choice, dict):
            request["tool_choice"] = choice
    for key in ("temperature", "top_p", "reasoning", "text", "metadata", "parallel_tool_calls"):
        if payload.get(key) is not None:
            request[key] = payload[key]
    # reasoning_effort is the chat-completions spelling; the Responses API
    # nests it as reasoning.effort (merging any other reasoning options).
    effort = payload.get("reasoning_effort")
    if effort is not None:
        existing = request.get("reasoning")
        request["reasoning"] = (
            # Preserve an explicitly supplied native effort and merge other
            # reasoning options around the dedicated flag's default.
            {"effort": effort, **existing} if isinstance(existing, dict) else {"effort": effort}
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
        "n",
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
    completion = int_or_none(raw.get("output_tokens"))
    prompt = int_or_none(raw.get("input_tokens"))
    cached_count = int_or_none(cached)
    if completion is not None:
        usage.completion_tokens = completion
    if prompt is not None:
        usage.prompt_tokens = prompt
    if cached_count is not None:
        usage.cached_tokens = cached_count
    result.usage = usage
    result.usage_source = "server"


def _responses_item_has_output(item: Any) -> bool:
    """Whether an output item already carries user/model-produced payload."""
    if isinstance(item, dict) and item.get("type") == "function_call":
        return bool(
            item.get("call_id") or item.get("id") or item.get("name") or item.get("arguments")
        )
    candidate = ChatResult()
    _parse_responses_output(candidate, [item])
    return bool(candidate.content or candidate.reasoning_content)


def _parse_responses_output(result: ChatResult, output: Any) -> None:
    if output is None:
        return
    if not isinstance(output, list):
        raise ValueError("output must be a list")
    for item in output:
        if not isinstance(item, dict):
            raise ValueError("output items must be objects")
        kind = item.get("type")
        if kind == "message":
            content = item.get("content")
            if content is not None and not isinstance(content, list):
                raise ValueError("message content must be a list")
            for part in content or []:
                if not isinstance(part, dict):
                    raise ValueError("message content parts must be objects")
                if part.get("type") == "output_text":
                    result.content += part.get("text") or ""
                elif part.get("type") == "refusal":
                    # Match response.refusal.delta in the streaming path:
                    # a refusal is visible output/proof of life, not an
                    # empty response merely because it contains no text part.
                    result.content += part.get("refusal") or ""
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
            summary = item.get("summary")
            content = item.get("content")
            if summary is not None and not isinstance(summary, list):
                raise ValueError("reasoning summary must be a list")
            if content is not None and not isinstance(content, list):
                raise ValueError("reasoning content must be a list")
            for part in summary or []:
                if not isinstance(part, dict):
                    raise ValueError("reasoning summary parts must be objects")
                if part.get("type") == "summary_text":
                    result.reasoning_content += part.get("text") or ""
            for part in content or []:
                if not isinstance(part, dict):
                    raise ValueError("reasoning content parts must be objects")
                if part.get("type") == "reasoning_text":
                    result.reasoning_content += part.get("text") or ""


async def chat(payload: dict, transport: HttpTransport) -> ChatResult:
    request = _responses_request(payload)
    if request["stream"]:
        return await chat_stream(request, transport)
    return await chat_plain(request, transport)


async def chat_plain(request: dict, transport: HttpTransport) -> ChatResult:
    t0 = time.perf_counter()
    resp = await transport._request("POST", "/responses", request)
    data = transport._decode_json(resp, "/responses", request)
    transport._record_exchange(
        "/responses", request, resp.status_code, dict(resp.headers), resp.text, decoded=data
    )
    if data.get("status") == "failed":
        error = data.get("error") or {}
        message = error.get("message") if isinstance(error, dict) else None
        # A 200 envelope with failed status is still a failed probe, even if
        # the server included partial output before the error.
        raise RequestError(message or "responses request failed")
    if data.get("status") == "incomplete":
        details = data.get("incomplete_details") or {}
        reason = details.get("reason") if isinstance(details, dict) else None
        raise RequestError(f"responses incomplete: {reason}" if reason else "responses incomplete")
    if data.get("status") != "completed":
        raise RequestError(f"responses status not completed: {data.get('status')!r}")
    result = ChatResult(usage_source="none")
    result.e2e_ms = (time.perf_counter() - t0) * 1000
    result.fingerprint = fingerprint.capture(resp.headers, data)
    _merge_responses_usage(result, data.get("usage"))
    try:
        _parse_responses_output(result, data.get("output"))
    except (ValueError, AttributeError, TypeError, KeyError) as e:
        raise RequestError(f"invalid /responses response: {e}") from e
    result.finish_reason = data.get("status")
    return result


async def chat_stream(request: dict, transport: HttpTransport) -> ChatResult:
    result = ChatResult(streamed=True)
    first_token_t: float | None = None
    t0 = time.perf_counter()
    frames: list[Any] = []
    # Only response.completed/incomplete/failed establishes completion;
    # an OpenAI-chat-style [DONE] is merely tolerated after one of those.
    saw_done = False
    malformed = False
    stream_error: str | None = None
    async with transport._stream_events("/responses", request, frames) as (events, trace):
        async for frame in events:
            now = time.perf_counter()
            data_str = frame.text
            if data_str == "[DONE]":
                # Proxy compatibility only: [DONE] is not a Responses
                # terminal event and must not make a truncated reply ok.
                break
            event = frame.value
            if frame.malformed:
                malformed = True
                if transport._dump is not None:
                    frames.append(event)
                continue
            if transport._dump is not None:
                frames.append(event)
            kind = event.get("type")
            if kind == "response.output_item.added":
                item = event.get("item")
                if item is None:
                    item = {}
                elif not isinstance(item, dict):
                    raise ValueError("output item must be an object")
                if item.get("type") == "reasoning":
                    result.reasoning_channel = True
                if first_token_t is None and _responses_item_has_output(item):
                    first_token_t = now
            elif kind in ("response.output_text.delta", "response.refusal.delta"):
                delta = event.get("delta") or ""
                result.content += delta
                if delta and first_token_t is None:
                    first_token_t = now
            elif kind in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                delta = event.get("delta") or ""
                result.reasoning_content += delta
                result.reasoning_channel = True
                if delta and first_token_t is None:
                    first_token_t = now
            elif kind == "response.function_call_arguments.delta":
                if event.get("delta") and first_token_t is None:
                    first_token_t = now
            elif kind == "response.output_item.done":
                item = event.get("item")
                if item is None:
                    item = {}
                elif not isinstance(item, dict):
                    raise ValueError("output item must be an object")
                if item.get("type") == "function_call":
                    result.tool_calls.append(
                        ToolCall(
                            id=item.get("call_id") or item.get("id"),
                            name=item.get("name") or "",
                            arguments=_responses_arguments(item.get("arguments")),
                        )
                    )
                if first_token_t is None and _responses_item_has_output(item):
                    first_token_t = now
            elif kind in (
                "response.completed",
                "response.incomplete",
                "response.failed",
            ):
                saw_done = True
                response = event.get("response") or {}
                # The terminal event carries the whole response object.
                fingerprint.keep_first(result.fingerprint, fingerprint.capture(None, response))
                _merge_responses_usage(result, response.get("usage"))
                if response.get("status"):
                    result.finish_reason = response["status"]
                status = response.get("status")
                if status == "failed":
                    err = response.get("error") or {}
                    stream_error = err.get("message") or "responses stream failed"
                elif status == "incomplete":
                    details = response.get("incomplete_details") or {}
                    reason = details.get("reason") if isinstance(details, dict) else None
                    stream_error = (
                        f"responses stream incomplete: {reason}"
                        if reason
                        else "responses stream incomplete"
                    )
                elif status != "completed" or kind != "response.completed":
                    stream_error = (
                        f"responses terminal event/status mismatch: {kind} with status {status!r}"
                    )
                # The completed response carries the full output. Fill
                # any gap a stream that only sent item/done events left,
                # without duplicating text that already arrived as deltas.
                output = response.get("output")
                fallback = ChatResult()
                _parse_responses_output(fallback, output)
                has_output = bool(fallback.content or fallback.reasoning_content) or any(
                    _responses_item_has_output(item) for item in output or []
                )
                if first_token_t is None and has_output:
                    first_token_t = now
                if status == "completed" and output:
                    # A completed envelope is authoritative full output,
                    # not merely a fallback for entirely empty channels.
                    # Replace each item type it contains so omitted deltas
                    # or parallel calls cannot be lost. Empty output keeps
                    # delta-only proxy streams intact.
                    kinds = {item.get("type") for item in output if isinstance(item, dict)}
                    if "message" in kinds and fallback.content:
                        result.content = fallback.content
                    if "reasoning" in kinds and fallback.reasoning_content:
                        result.reasoning_content = fallback.reasoning_content
                    if "function_call" in kinds:
                        # Reconcile calls individually: a placeholder with a
                        # name/id but no arguments must not erase a populated
                        # streamed call, and parallel calls must not collapse.
                        merged = list(result.tool_calls)
                        terminal_items = [
                            item
                            for item in output
                            if isinstance(item, dict) and item.get("type") == "function_call"
                        ]
                        for item, call in zip(terminal_items, fallback.tool_calls, strict=True):
                            if not _responses_item_has_output(item):
                                continue
                            key = call.id or call.name
                            existing = next(
                                (
                                    i
                                    for i, current in enumerate(merged)
                                    if (current.id or current.name) == key
                                ),
                                None,
                            )
                            if existing is None:
                                merged.append(call)
                            elif item.get("arguments"):
                                # Use the raw field, not its "{}"-normalized
                                # form: missing/null/empty arguments are
                                # placeholders, not authoritative new input.
                                merged[existing] = call
                            # Empty terminal arguments preserve any streamed
                            # arguments already accumulated for this call.
                        if merged:
                            result.tool_calls = merged
                result.reasoning_channel = result.reasoning_channel or fallback.reasoning_channel
            elif kind == "error":
                # Responses error events carry message/code/param at the
                # top level. Retain nested-error compatibility for proxies.
                err = event.get("error") or {}
                nested = err.get("message") if isinstance(err, dict) else None
                stream_error = event.get("message") or nested or "responses stream error"
                break

    # Transport finalizes the exchange before protocol errors are raised.
    if malformed:
        raise RequestError("malformed SSE data frame")
    if stream_error is not None:
        raise RequestError(stream_error)
    if not saw_done:
        raise RequestError("stream ended without response.completed")

    assert trace.end_t is not None
    fingerprint.keep_first(result.fingerprint, fingerprint.capture(trace.headers, None))
    result.ttft_ms = (first_token_t - t0) * 1000 if first_token_t is not None else None
    result.e2e_ms = (trace.end_t - t0) * 1000
    return result
