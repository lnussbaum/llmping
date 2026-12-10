"""Deterministic replies, history interpretation, and tool-turn planning.

This module decides *what* the mock model does. The protocol modules decide
only how those decisions are decoded from and encoded onto each wire format.
"""

from __future__ import annotations

import json
from typing import Any

from llmping.scenario import FIXED_HELLO, HELLO_PATH, tool_results

from .config import MockOpenAIServer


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


# Thinking trace of a typed-chunk server (content_chunk_models), exactly as
# Mistral's reasoning models and the GLM models it hosts answer: on every
# turn the trace travels in `thinking` chunks inside a list-valued
# `content` — there is no `reasoning_content` field and no plain-string mode.
_TYPED_THINKING = "Let me look at what was asked and check the files before answering."


def _thinking_chunk(text: str) -> dict[str, Any]:
    """One Mistral ThinkChunk carrying `text`."""
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}], "closed": True}


def _chat_extra_reasoning_field(messages: list, model: str, srv: MockOpenAIServer) -> bool:
    """Whether a typed-chunk continuation carried a member the server rejects."""
    if model not in srv.content_chunk_models:
        return False
    # Mistral validates assistant messages against a closed schema: there is
    # no `reasoning_content` member on them, and an unknown member is a 422.
    # llmping hands the trace back as a thinking chunk in `content`, so
    # sessions run clean.
    return any(m.get("role") == "assistant" and "reasoning_content" in m for m in messages)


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


def _chat_missing_reasoning(messages: list, model: str, srv: MockOpenAIServer) -> bool:
    """Whether a thinking-mode continuation omitted the required field."""
    if model not in srv.reasoning_passthrough_models:
        return False
    # Thinking-mode round-trip, mirroring the real deepseek-v4.1-flash-1017
    # server: an assistant message that carries tool_calls must carry the
    # reasoning_content FIELD — its presence is the contract, not its content
    # (the turn may have produced no thinking; the field may be empty).
    # llmping passes the channel through, so sessions run clean.
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            if "reasoning_content" not in m:
                return True
    return False


def _plan_chat(
    messages: list,
    tools: list,
    forced_name: str | None,
    model: str,
    srv: MockOpenAIServer,
) -> tuple[str | None, list[str], dict[str, Any] | None]:
    """Plan an OpenAI-chat tool turn without changing its dialect semantics."""
    tool_name = forced_name or (tools[0]["function"]["name"] if tools else None)
    # Plan this exchange:
    #  - read_file: replay the still-unread mock files (from prior `tool`
    #    results). serial_reader_models read ONE file per tool turn (the
    #    qwen-3.8-27b behaviour); everyone else batches the remaining files in
    #    parallel (gemma-4-31b). Nothing left to read → plain content answer.
    #  - agentic (toolbox has write_source): play the ideal agent — one
    #    pipeline step per turn (read → write → compile → run), then a content
    #    answer. The mocked executors on the ping side already validate the
    #    written source, so the session never stalls here.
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
    return call_tool, paths, tool_args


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


def _plan_anthropic(
    messages: list, tools: list[dict], model: str, srv: MockOpenAIServer
) -> list[tuple[str, str, dict]]:
    """Plan Anthropic tool_use blocks from Anthropic-native history."""
    names = {tool.get("name") for tool in tools}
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
    return calls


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


def _plan_responses(
    items: list, tools: list[dict], model: str, srv: MockOpenAIServer
) -> list[tuple[str, str, dict]]:
    """Plan Responses function calls from Responses-native history."""
    names = {tool.get("name") for tool in tools}
    calls: list[tuple[str, str, dict]] = []
    seq = len(items)
    if "write_source" in names:
        step = _responses_next(items)
        if step:
            calls = [(f"call_{seq}_{step}", step, _FIX_HELLO_ARGS[step])]
    elif "read_file" in names:
        paths = _responses_unread(items)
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
    return calls
