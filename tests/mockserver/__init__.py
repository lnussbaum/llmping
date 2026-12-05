"""Deterministic mock OpenAI-compatible + Anthropic Messages + Responses server.

A pure-ASGI app with known ground truth: chunks emitted at exact intervals,
deterministic tool-call responses, deterministic reasonings. It serves
`POST /v1/chat/completions` (OpenAI chat), `POST /v1/messages` (Anthropic),
and `POST /v1/responses` (OpenAI Responses) from the same presets. Lives under
`tests/` because its only consumer is the test suite (see conftest); it can
still be run in-process with uvicorn as a GPU-free loopback target
(`python -m tests.mockserver.serve --port 8321`).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from llmping.scenario import FIXED_HELLO, HELLO_PATH, tool_results


def _content_for(prompt: str) -> str:
    """Deterministic response text for a prompt, so checks are stable."""
    p = prompt.lower()
    if "pong" in p:
        return "pong"
    if "fib.py" in p or "fibonacci" in p or "magic constant" in p:
        # the agentic-basic scenario's answer: must satisfy its fuzzy fact checks
        return (
            "src/fib.py defines the fib(n) Fibonacci function, "
            "and the magic constant in README.md is 42."
        )
    if HELLO_PATH in p or "hello, world!" in p:
        # the agentic scenario's answer: must satisfy its fuzzy fact checks
        return "The fixed program prints Hello, world!"
    if "count from 1 to 5" in p:
        return "1\n2\n3\n4\n5"
    if "how many do i have left" in p or "apples" in p:
        return "1"
    if "hello" in p:
        return "hello there"
    return "This is a deterministic mock response about machine learning."


def _reasoning_for(prompt: str) -> str:
    if "apples" in prompt.lower() or "how many" in prompt.lower():
        return "Let me reason: you start with 3 and give away 2, leaving 1."
    return ""


# Thinking-mode signature on a tool turn (reasoning_passthrough_models),
# exactly as observed on the real deepseek-v4.1-flash-1017: the server
# streams the reasoning CHANNEL even when the model doesn't think before
# calling (empty reasoning_content delta, reasoning_tokens: 0) and still
# requires the field on passback — presence is the contract.
_TOOL_TURN_REASONING = ""


def _reply_for(prompt: str, model: str, srv: MockOpenAIServer) -> tuple[str, str]:
    """Deterministic (content, reasoning) for a plain (non-tool) reply,
    honouring the model-behaviour presets:
    - `empty_models`: nothing at all — the thinking-starved signature
      (HTTP 200, 0 content, 0 reasoning, no ttft);
    - `think_only_models`: reasoning but no visible content;
    - `wrong_answer_models`: non-empty content that fails the scenario's
      fuzzy fact checks (a generic "I read the files" reply).
    """
    if model in srv.wrong_answer_models:
        return "I read the files and everything looks fine.", ""
    content = _content_for(prompt)
    reasoning = _reasoning_for(prompt)
    if model in srv.empty_models:
        return "", ""
    if model in srv.think_only_models:
        return "", reasoning or "Let me think about the files carefully, then stop."
    return content, reasoning


def _prompt_from(messages: list) -> str:
    parts = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text", ""))
    return "\n".join(parts)


def _usage(prompt_chars: int, completion_tokens: int, system_chars: int = 0) -> dict[str, Any]:
    prompt_tokens = max(1, prompt_chars // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": max(0, system_chars // 4)},
    }


MOCK_FILES = ["src/fib.py", "README.md"]


def _mock_unread(messages: list) -> list[str]:
    """Scenario files the model still needs to read, from the `tool` results
    already present in the request (the mock replays read_file deterministically
    from prior turns)."""
    read: set[str] = set()
    for m in messages:
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if not isinstance(content, str):
            continue
        try:
            path = json.loads(content).get("path")
        except (ValueError, TypeError):
            continue
        if isinstance(path, str):
            read.add(path)
    return [p for p in MOCK_FILES if p not in read]


# Deterministic "ideal agent" for the agentic pipeline: read the buggy
# source, write the FIXED version, compile, then run. Each step is one tool
# call per turn; once run has reported, the mock answers.
_FIX_HELLO_ARGS: dict[str, dict[str, Any]] = {
    "read_source": {"path": HELLO_PATH},
    "write_source": {"path": HELLO_PATH, "content": FIXED_HELLO},
    "compile": {"path": HELLO_PATH},
    "run": {"path": HELLO_PATH},
}


def _agentic_next(messages: list) -> str | None:
    """Next agentic-pipeline tool call the ideal agent would make, or None to answer."""
    used = set(tool_results(messages))
    if "read_source" not in used:
        return "read_source"
    if "write_source" not in used:
        return "write_source"
    if "compile" not in used:
        return "compile"
    if "run" not in used:
        return "run"
    return None


def _tool_calls_spec(
    call_tool: str | None, paths: list[str], tool_args: dict[str, Any] | None
) -> list[tuple[str, str, str]]:
    """(id, name, args-json) for a tool-call turn, or [] for a content turn."""
    if call_tool is None:
        return []
    if tool_args is not None:
        return [("call_mock1", call_tool, json.dumps(tool_args))]
    if call_tool == "read_file":
        return [
            (f"call_read{i + 1}", "read_file", json.dumps({"path": p})) for i, p in enumerate(paths)
        ]
    return [("call_mock1", call_tool, json.dumps({"location": "Paris, France"}))]


# --------------------------------------------------------------- anthropic


def _anthropic_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") == "tool_result":
                result = block.get("content")
                if isinstance(result, str):
                    parts.append(result)
    return "\n".join(part for part in parts if part)


def _anthropic_prompt(data: dict[str, Any]) -> str:
    parts = [_anthropic_text(data.get("system"))]
    for message in data.get("messages") or []:
        parts.append(_anthropic_text(message.get("content")))
    return "\n".join(part for part in parts if part)


def _anthropic_used(messages: list) -> set[str]:
    used: set[str] = set()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for block in message.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                used.add(block.get("name") or "")
    return used


def _anthropic_unread(messages: list) -> list[str]:
    read: set[str] = set()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for block in message.get("content") or []:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and block.get("name") == "read_file"
            ):
                path = (block.get("input") or {}).get("path")
                if isinstance(path, str):
                    read.add(path)
    return [path for path in MOCK_FILES if path not in read]


def _anthropic_next(messages: list) -> str | None:
    used = _anthropic_used(messages)
    for step in ("read_source", "write_source", "compile", "run"):
        if step not in used:
            return step
    return None


def _anthropic_usage(prompt_chars: int, completion_tokens: int, system_chars: int) -> dict:
    # Anthropic's input_tokens excludes the cache buckets; the mock treats
    # the system prompt as a cache hit, so only the rest is uncached input.
    cached = max(0, system_chars // 4)
    uncached = max(0, (prompt_chars - system_chars) // 4)
    return {
        "input_tokens": max(1, uncached),
        "output_tokens": max(1, completion_tokens),
        "cache_read_input_tokens": cached,
    }


async def _send_anthropic_json(
    send, model: str, blocks: list[dict], usage: dict, stop_reason: str
) -> None:
    payload = {
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "usage": usage,
    }
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _stream_anthropic(
    send, srv, model: str, blocks: list[dict], usage: dict, stop_reason: str
) -> None:
    async def emit(event: str, obj: dict) -> None:
        body = f"event: {event}\ndata: {json.dumps(obj)}\n\n".encode()
        await send({"type": "http.response.body", "body": body, "more_body": True})

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream")],
        }
    )
    await asyncio.sleep(srv.first_chunk_ms / 1000.0)
    await emit(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "usage": usage,
            },
        },
    )
    for index, block in enumerate(blocks):
        btype = block.get("type")
        if btype == "thinking":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
            await emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                },
            )
        elif btype == "text":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            for piece in _split(block.get("text", ""), 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": piece},
                    },
                )
        elif btype == "tool_use":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": {},
                    },
                },
            )
            for piece in _split(json.dumps(block.get("input") or {}), 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": piece},
                    },
                )
        await emit("content_block_stop", {"type": "content_block_stop", "index": index})
    await emit(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": usage},
    )
    await emit("message_stop", {"type": "message_stop"})
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _handle_anthropic(send, srv, data: dict[str, Any]) -> None:
    model = data.get("model", "")
    if model in srv.fail_models:
        await _send_error(send, 503, f"model {model} is loading")
        return
    messages = data.get("messages") or []
    prompt = _anthropic_prompt(data)
    system_chars = len(_anthropic_text(data.get("system")))
    tools = [tool for tool in (data.get("tools") or []) if isinstance(tool, dict)]
    names = {tool.get("name") for tool in tools}
    choice = data.get("tool_choice") or {}
    forced = None
    if isinstance(choice, dict) and choice.get("type") == "tool":
        forced = choice.get("name")
    if forced and model in srv.no_named_tool_choice_models:
        await _send_error(
            send,
            400,
            "Validation: `tool_choice` a named tool is not supported in "
            "thinking mode; use `auto` or `none`, or disable thinking",
        )
        return

    calls: list[tuple[str, str, dict]] = []
    seq = len(messages)
    if "write_source" in names:
        step = _anthropic_next(messages)
        if step:
            calls = [(f"toolu_{seq}_{step}", step, _FIX_HELLO_ARGS[step])]
    elif "read_file" in names:
        paths = _anthropic_unread(messages)
        if paths:
            if model in srv.serial_reader_models:
                paths = paths[:1]
            calls = [
                (f"toolu_{seq}_read{i + 1}", "read_file", {"path": path})
                for i, path in enumerate(paths)
            ]
    elif names:
        name = tools[0].get("name")
        if name:
            calls = [(f"toolu_{seq}_{name}", name, {"location": "Paris, France"})]

    if calls:
        blocks = [
            {"type": "tool_use", "id": call_id, "name": name, "input": args}
            for call_id, name, args in calls
        ]
        stop_reason = "tool_use"
        completion_tokens = 8
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        blocks = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": "mock"})
        if content:
            blocks.append({"type": "text", "text": content})
        stop_reason = "end_turn"
        completion_tokens = max(1, len(content) // 4)

    usage = _anthropic_usage(len(prompt), completion_tokens, system_chars)
    if data.get("stream"):
        await _stream_anthropic(send, srv, model, blocks, usage, stop_reason)
    else:
        await _send_anthropic_json(send, model, blocks, usage, stop_reason)


# --------------------------------------------------------------- responses


def _responses_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("input_text", "output_text"):
                parts.append(part.get("text", ""))
    return "\n".join(part for part in parts if part)


def _responses_prompt(data: dict[str, Any]) -> str:
    parts = [_responses_text(data.get("instructions"))]
    value = data.get("input")
    if isinstance(value, str):
        parts.append(value)
    else:
        for item in value or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call_output":
                parts.append(_responses_text(item.get("output")))
            else:
                parts.append(_responses_text(item.get("content")))
    return "\n".join(part for part in parts if part)


def _responses_used(items: list) -> set[str]:
    used: set[str] = set()
    for item in items:
        if isinstance(item, dict) and item.get("type") == "function_call":
            used.add(item.get("name") or "")
    return used


def _responses_unread(items: list) -> list[str]:
    read: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        if item.get("name") != "read_file":
            continue
        try:
            args = json.loads(item.get("arguments") or "{}")
        except (ValueError, TypeError):
            args = {}
        path = args.get("path") if isinstance(args, dict) else None
        if isinstance(path, str):
            read.add(path)
    return [path for path in MOCK_FILES if path not in read]


def _responses_next(items: list) -> str | None:
    used = _responses_used(items)
    for step in ("read_source", "write_source", "compile", "run"):
        if step not in used:
            return step
    return None


def _responses_usage(prompt_chars: int, completion_tokens: int, system_chars: int) -> dict:
    return {
        "input_tokens": max(1, prompt_chars // 4),
        "output_tokens": max(1, completion_tokens),
        "input_tokens_details": {"cached_tokens": max(0, system_chars // 4)},
    }


def _responses_item_text(content: str) -> dict:
    return {
        "type": "message",
        "id": "msg_mock",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": content, "annotations": []}],
    }


def _responses_item_reasoning(text: str) -> dict:
    return {
        "type": "reasoning",
        "id": "rs_mock",
        "summary": [{"type": "summary_text", "text": text}],
    }


def _responses_item_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(args),
        "status": "completed",
    }


async def _send_responses_json(send, response: dict) -> None:
    body = json.dumps(response).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _stream_responses(send, srv, items: list[dict], usage: dict) -> None:
    async def emit(event: str, obj: dict) -> None:
        body = f"event: {event}\ndata: {json.dumps(obj)}\n\n".encode()
        await send({"type": "http.response.body", "body": body, "more_body": True})

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream")],
        }
    )
    await asyncio.sleep(srv.first_chunk_ms / 1000.0)
    await emit(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_mock",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "usage": None,
            },
        },
    )
    for index, item in enumerate(items):
        kind = item.get("type")
        item_id = item.get("id") or f"item_{index}"
        if kind == "reasoning":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {"type": "reasoning", "id": item_id, "summary": []},
                },
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
            text = "".join(
                part.get("text", "") for part in item.get("summary") or [] if isinstance(part, dict)
            )
            await emit(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "delta": text,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
        elif kind == "message":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "type": "message",
                        "id": item_id,
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                },
            )
            text = "".join(
                part.get("text", "") for part in item.get("content") or [] if isinstance(part, dict)
            )
            for piece in _split(text, 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": item_id,
                        "output_index": index,
                        "content_index": 0,
                        "delta": piece,
                    },
                )
            await emit(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": item_id,
                    "output_index": index,
                    "content_index": 0,
                    "text": text,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
        elif kind == "function_call":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "type": "function_call",
                        "id": item_id,
                        "call_id": item.get("call_id"),
                        "name": item.get("name"),
                        "arguments": "",
                        "status": "in_progress",
                    },
                },
            )
            args = item.get("arguments") or "{}"
            for piece in _split(args, 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item_id,
                        "output_index": index,
                        "delta": piece,
                    },
                )
            await emit(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": item_id,
                    "output_index": index,
                    "arguments": args,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
    await emit(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": "resp_mock",
                "object": "response",
                "status": "completed",
                "output": items,
                "usage": usage,
            },
        },
    )
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _handle_responses(send, srv, data: dict[str, Any]) -> None:
    model = data.get("model", "")
    if model in srv.fail_models:
        await _send_error(send, 503, f"model {model} is loading")
        return
    items_in = data.get("input") or []
    if isinstance(items_in, str):
        items_in = [{"role": "user", "content": items_in}]
    prompt = _responses_prompt({**data, "input": items_in})
    system_chars = len(_responses_text(data.get("instructions")))
    tools = [tool for tool in (data.get("tools") or []) if isinstance(tool, dict)]
    names = {tool.get("name") for tool in tools}
    choice = data.get("tool_choice") or {}
    forced = None
    if isinstance(choice, dict) and choice.get("type") == "function":
        forced = choice.get("name")
    if forced and model in srv.no_named_tool_choice_models:
        await _send_error(
            send,
            400,
            "Validation: a named tool_choice is not supported in thinking mode",
        )
        return

    calls: list[tuple[str, str, dict]] = []
    seq = len(items_in)
    if "write_source" in names:
        step = _responses_next(items_in)
        if step:
            calls = [(f"call_{seq}_{step}", step, _FIX_HELLO_ARGS[step])]
    elif "read_file" in names:
        paths = _responses_unread(items_in)
        if paths:
            if model in srv.serial_reader_models:
                paths = paths[:1]
            calls = [
                (f"call_{seq}_read{i + 1}", "read_file", {"path": path})
                for i, path in enumerate(paths)
            ]
    elif names:
        name = tools[0].get("name")
        if name:
            calls = [(f"call_{seq}_{name}", name, {"location": "Paris, France"})]

    if calls:
        output = [_responses_item_call(call_id, name, args) for call_id, name, args in calls]
        completion_tokens = 8
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        output = []
        if reasoning:
            output.append(_responses_item_reasoning(reasoning))
        if content:
            output.append(_responses_item_text(content))
        completion_tokens = max(1, len(content) // 4)

    usage = _responses_usage(len(prompt), completion_tokens, system_chars)
    response = {
        "id": "resp_mock",
        "object": "response",
        "status": "completed",
        "output": output,
        "usage": usage,
    }
    if data.get("stream"):
        await _stream_responses(send, srv, output, usage)
    else:
        await _send_responses_json(send, response)


async def _send_error(send, status: int, message: str) -> None:
    body = json.dumps({"error": {"message": message}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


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
        # Order is significant: this is exactly what GET /models advertises.
        self.models = list(models) if models is not None else list(self.DEFAULT_MODELS)


def make_app(server: MockOpenAIServer | None = None) -> Any:
    srv = server or MockOpenAIServer()

    async def _read_body(receive) -> bytes:
        body = b""
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                continue
            chunk = msg.get("body", b"")
            if chunk is not None and not isinstance(chunk, bytes):
                continue
            body += chunk or b""
            if not msg.get("more_body", False):
                return body

    async def app(scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        path = scope.get("path", "/")
        method = scope.get("method", "GET")

        if method == "GET" and path == "/v1/models":
            models_payload: dict[str, Any] = {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "created": 0, "owned_by": "mock"}
                    for name in srv.models
                ],
            }
            bytes_ = json.dumps(models_payload).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": bytes_})
            return

        body = await _read_body(receive)

        if method == "POST" and path == "/v1/messages":
            await _handle_anthropic(send, srv, json.loads(body.decode()))
            return

        if method == "POST" and path == "/v1/responses":
            await _handle_responses(send, srv, json.loads(body.decode()))
            return

        if method == "POST" and path == "/v1/chat/completions":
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
            if model in srv.reasoning_passthrough_models:
                # Thinking-mode round-trip, mirroring the real
                # deepseek-v4.1-flash-1017 server: an assistant message that
                # carries tool_calls must carry the reasoning_content FIELD —
                # its presence is the contract, not its content (the turn
                # may have produced no thinking; the field may be empty).
                # llmping passes the channel through, so sessions run clean.
                for m in messages:
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        if "reasoning_content" not in m:
                            await _send_error(
                                send,
                                400,
                                "Validation: The `reasoning_content` in the thinking "
                                "mode must be passed back to the API.",
                            )
                            return
            tool_name = forced_name or (tools[0]["function"]["name"] if tools else None)
            # Plan this exchange:
            #  - read_file: replay the still-unread mock files (from prior
            #    `tool` results). serial_reader_models read ONE file per tool
            #    turn (the qwen-3.8-27b behaviour); everyone else batches the
            #    remaining files in parallel (gemma-4-31b). Nothing left to
            #    read → plain content answer.
            #  - agentic (toolbox has write_source): play the ideal agent —
            #    one pipeline step per turn (read → write → compile → run),
            #    then a content answer. The mocked executors on the ping side
            #    already validate the written source, so the session never
            #    stalls here.
            #  - any other tool: the classic single tool call.
            call_tool = None
            paths: list[str] = []
            tool_args: dict[str, Any] | None = None
            if any((t.get("function") or {}).get("name") == "write_source" for t in tools):
                step = _agentic_next(messages)
                if step:
                    call_tool = step
                    tool_args = _FIX_HELLO_ARGS[step]
            elif tool_name == "read_file":
                paths = _mock_unread(messages)
                if paths:
                    call_tool = "read_file"
                    if model in srv.serial_reader_models:
                        paths = paths[:1]
            elif tool_name:
                call_tool = tool_name

            system_chars = sum(
                len(m.get("content", "")) for m in messages if m.get("role") == "system"
            )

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
                message: dict[str, Any] = {"role": "assistant"}
                if reasoning:
                    message["reasoning_content"] = reasoning
                calls = _tool_calls_spec(call_tool, paths, tool_args)
                if calls:
                    message["content"] = None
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
                else:
                    message["content"] = content
                chat_payload: dict[str, Any] = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": _usage(len(prompt), max(1, len(content) // 4), system_chars),
                }
                bytes_ = json.dumps(chat_payload).encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send({"type": "http.response.body", "body": bytes_})
            return

        await _send_error(send, 404, f"not found: {method} {path}")

    return app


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
    headers = [(b"content-type", b"text/event-stream")]
    await send({"type": "http.response.start", "status": 200, "headers": headers})
    model = data.get("model", "")
    max_tokens = int(data.get("max_tokens", 64) or 64)
    n_chunks = min(max_tokens, 32)
    n_chunks = max(n_chunks, 1)

    async def emit(obj: dict[str, Any]) -> None:
        await send(
            {
                "type": "http.response.body",
                "body": f"data: {json.dumps(obj)}\n\n".encode(),
                "more_body": True,
            }
        )

    await asyncio.sleep(srv.first_chunk_ms / 1000.0)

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


def _split(s: str, size: int) -> list[str]:
    if not s:
        return [""]
    return [s[i : i + size] for i in range(0, len(s), size)]
