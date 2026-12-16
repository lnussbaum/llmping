"""OpenAI chat-completions request decoding and JSON/SSE wire encoding."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from .behavior import (
    _TOOL_TURN_REASONING,
    _TYPED_THINKING,
    _chat_extra_reasoning_field,
    _chat_missing_reasoning,
    _plan_chat,
    _prompt_from,
    _reply_for,
    _thinking_chunk,
    _tool_calls_spec,
)
from .common import _send_error, _split
from .config import MockOpenAIServer


def _usage(prompt_chars: int, completion_tokens: int, system_chars: int = 0) -> dict[str, Any]:
    prompt_tokens = max(1, prompt_chars // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": max(0, system_chars // 4)},
    }


async def _handle_openai_chat(send, srv: MockOpenAIServer, body: bytes) -> None:
    chat_data: dict[str, Any] = json.loads(body.decode())
    model = chat_data.get("model", "")
    if model in srv.fail_models:
        await _send_error(send, 503, f"model {model} is loading")
        return
    messages = chat_data.get("messages", [])
    prompt = _prompt_from(messages)
    stream = bool(chat_data.get("stream"))
    include_usage = bool((chat_data.get("stream_options") or {}).get("include_usage"))
    tools = chat_data.get("tools") or []
    tool_choice = chat_data.get("tool_choice")
    forced_name = None
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        forced_name = (tool_choice.get("function") or {}).get("name")
    if forced_name and model in srv.no_named_tool_choice_models:
        # Thinking-mode validation, mirroring the real
        # deepseek-v4.1-flash-1017 server: a named tool_choice is
        # rejected outright — "use `auto` or `none`, or disable
        # thinking". llmping never sends one (auto only), so ping
        # runs clean against this server class.
        await _send_error(
            send,
            400,
            "Validation: `tool_choice` a named tool is not supported in "
            "thinking mode; use `auto` or `none`, or disable thinking",
        )
        return
    if _chat_missing_reasoning(messages, model, srv):
        await _send_error(
            send,
            400,
            "Validation: The `reasoning_content` in the thinking "
            "mode must be passed back to the API.",
        )
        return
    if _chat_extra_reasoning_field(messages, model, srv):
        # Closed-schema validation, mirroring Mistral's API: an assistant
        # message has no `reasoning_content` member, and an unknown member
        # is rejected outright. llmping replays the thinking trace as a
        # chunk in `content`, so ping runs clean against this server class.
        await _send_error(
            send,
            422,
            "Extra inputs are not permitted for model 'AssistantMessage' - 'reasoning_content'",
        )
        return
    call_tool, paths, tool_args = _plan_chat(messages, tools, forced_name, model, srv)

    system_chars = sum(len(m.get("content", "")) for m in messages if m.get("role") == "system")

    if stream:
        await _stream_chat(
            send,
            srv,
            chat_data,
            prompt,
            call_tool,
            paths,
            tool_args,
            include_usage,
            system_chars,
        )
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        typed = model in srv.content_chunk_models
        trace = _thinking_chunk(_TYPED_THINKING) if typed else None
        message: dict[str, Any] = {"role": "assistant"}
        if reasoning and trace is None:
            message["reasoning_content"] = reasoning
        calls = _tool_calls_spec(call_tool, paths, tool_args)
        if calls:
            # a typed-chunk tool turn thinks first: the message carries the
            # trace as its content, next to the tool calls
            message["content"] = [trace] if trace else None
            if model in srv.reasoning_passthrough_models:
                # present-but-empty channel on tool turns (see
                # _TOOL_TURN_REASONING): passback is still required
                message["reasoning_content"] = _TOOL_TURN_REASONING
            message["tool_calls"] = [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": cname, "arguments": cargs},
                }
                for cid, cname, cargs in calls
            ]
        elif trace:
            message["content"] = [trace, {"type": "text", "text": content}]
        else:
            message["content"] = content
        chat_payload: dict[str, Any] = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": model,
            "system_fingerprint": srv.SYSTEM_FINGERPRINT,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": _usage(len(prompt), max(1, len(content) // 4), system_chars),
        }
        bytes_ = json.dumps(chat_payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"llm_provider-x-litellm-model-api-base", srv.MODEL_API_BASE.encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": bytes_})


async def _stream_chat(
    send,
    srv: MockOpenAIServer,
    data: dict,
    prompt: str,
    call_tool: str | None,
    paths: list[str],
    tool_args: dict[str, Any] | None,
    include_usage: bool,
    system_chars: int,
) -> None:
    """SSE stream with known ground-truth chunk timing."""
    headers = [
        (b"content-type", b"text/event-stream"),
        (b"llm_provider-x-litellm-model-api-base", srv.MODEL_API_BASE.encode()),
    ]
    await send({"type": "http.response.start", "status": 200, "headers": headers})
    model = data.get("model", "")
    max_tokens = int(data.get("max_tokens", 64) or 64)
    n_chunks = min(max_tokens, 32)
    n_chunks = max(n_chunks, 1)

    async def emit(obj: dict[str, Any]) -> None:
        # every chunk carries the fingerprint, as OpenAI's do
        obj = {"system_fingerprint": srv.SYSTEM_FINGERPRINT, **obj}
        await send(
            {
                "type": "http.response.body",
                "body": f"data: {json.dumps(obj)}\n\n".encode(),
                "more_body": True,
            }
        )

    async def emit_delta(delta: dict[str, Any]) -> None:
        await emit(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    await asyncio.sleep(srv.first_chunk_ms / 1000.0)

    typed = model in srv.content_chunk_models
    if typed:
        # Thinking phase: every delta carries a list-valued `content` with
        # one thinking chunk — there is no reasoning_content field.
        for piece in _split(_TYPED_THINKING, 12):
            await emit_delta({"content": [_thinking_chunk(piece)]})
            await asyncio.sleep(srv.chunk_ms / 1000.0)

    if call_tool:
        # read_file replays the planned unread files (parallel unless the
        # model is a serial reader taking one file per tool turn); agentic
        # emits one pipeline step per turn with its canned args; other
        # named tools stay single-call.
        calls = _tool_calls_spec(call_tool, paths, tool_args)
        if model in srv.reasoning_passthrough_models:
            # the reasoning channel streams on tool turns even when the model
            # didn't think (empty delta — the deepseek flash signature)
            await emit(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "reasoning_content": _TOOL_TURN_REASONING,
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
        for idx, (cid, cname, cargs) in enumerate(calls):
            for i, piece in enumerate(_split(cargs, 4)):
                tool_delta: dict[str, Any] = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": cid if i == 0 else None,
                            "type": "function",
                            "function": {"name": cname if i == 0 else None, "arguments": piece},
                        },
                    ],
                }
                await emit(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": tool_delta, "finish_reason": None}],
                    }
                )
                await asyncio.sleep(srv.chunk_ms / 1000.0)
        await emit(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }
        )
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        pieces = _split(content, max(1, len(content) // max(n_chunks, 1) or 1))
        for i, piece in enumerate(pieces):
            delta: dict[str, Any] = {"role": "assistant", "content": piece}
            if i == 0 and reasoning:
                delta["reasoning_content"] = reasoning
            if typed and i == 0:
                # Transition: a closing thinking chunk and the first text
                # chunk arrive in ONE list, then the answer continues as a
                # plain string.
                delta["content"] = [
                    {"type": "thinking", "thinking": [], "closed": True},
                    {"type": "text", "text": piece},
                ]
            await emit(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
        await emit(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )

    if include_usage:
        completion_tokens = sum(1 for _ in re.findall(r"\s", content)) if not call_tool else 8
        completion_tokens = max(completion_tokens, 1)
        await emit(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": _usage(len(prompt), completion_tokens, system_chars),
            }
        )

    await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
