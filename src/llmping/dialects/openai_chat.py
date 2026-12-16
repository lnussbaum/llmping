"""OpenAI Chat Completions request and response handling."""

from __future__ import annotations

import time
from typing import Any

from llmping import fingerprint
from llmping.models import ChatResult, RequestError, ToolCall, Usage, int_or_none
from llmping.transport import HttpTransport


def _parse_usage(raw: Any) -> Usage | None:
    if not isinstance(raw, dict) or not raw:
        return None
    details = raw.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Usage(
        completion_tokens=int_or_none(raw.get("completion_tokens")),
        prompt_tokens=int_or_none(raw.get("prompt_tokens")),
        cached_tokens=int_or_none(cached),
    )


# Typed content-chunk types that carry no text llmping can account for:
# Mistral's citation markers. `reference` sits between the text chunks of a
# grounded answer; `tool_reference` may appear inside a thinking chunk.
_TEXTLESS_CHUNKS = frozenset({"reference", "tool_reference"})


def _chunk_text(chunk: Any) -> str:
    """The text of one typed content chunk; citation markers carry none."""
    if not isinstance(chunk, dict):
        raise ValueError("content chunk must be an object")
    kind = chunk.get("type")
    if kind == "text":
        text = chunk.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("content chunk text must be a string")
        return text or ""
    if kind in _TEXTLESS_CHUNKS:
        return ""
    raise ValueError(f"unsupported content chunk type: {kind!r}")


def _thinking_text(chunk: dict[str, Any]) -> str:
    """The trace inside a thinking chunk: a list of text chunks (a few
    servers send a bare string); a closing chunk may carry none at all."""
    inner = chunk.get("thinking")
    if inner is None:
        return ""
    if isinstance(inner, str):
        return inner
    if not isinstance(inner, list):
        raise ValueError("thinking chunk must hold a list of chunks")
    return "".join(_chunk_text(part) for part in inner)


def _read_chunks(chunks: list[Any], thinking: list[dict[str, Any]]) -> tuple[str, str]:
    """Flatten one list-valued `content` into (answer text, reasoning),
    appending the raw thinking chunks to ``thinking`` (kept for replay)."""
    text: list[str] = []
    reasoning: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, dict) and chunk.get("type") == "thinking":
            thinking.append(chunk)
            reasoning.append(_thinking_text(chunk))
        else:
            text.append(_chunk_text(chunk))
    return "".join(text), "".join(reasoning)


def _thinking_replay(thinking: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The assistant ``content`` that hands a chunk-delivered trace back.

    Mistral's request schema has no ``reasoning_content`` member on an
    assistant message (an unknown member is a 422) but does accept thinking
    chunks in ``content``, and its docs ask for the trace to be replayed on
    later turns. Unsigned reasoning is rebuilt the way the server returns it
    unstreamed: one thinking chunk holding the whole trace. Signed chunks
    are replayed exactly as they arrived — a signature covers the chunk it
    came with, which a rebuilt one could not carry.
    """
    if not thinking:
        return None
    if any(chunk.get("signature") for chunk in thinking):
        return thinking
    reasoning = "".join(_thinking_text(chunk) for chunk in thinking)
    if reasoning:
        return [
            {"type": "thinking", "thinking": [{"type": "text", "text": reasoning}], "closed": True}
        ]
    return None


async def chat_plain(payload: dict, transport: HttpTransport) -> ChatResult:
    t0 = time.perf_counter()
    resp = await transport._request("POST", "/chat/completions", payload)
    try:
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("response is not a JSON object")
    except ValueError as e:
        transport._record_exchange(
            "/chat/completions",
            payload,
            resp.status_code,
            dict(resp.headers),
            resp.text,
            note=f"invalid response: {e}",
        )
        raise RequestError(f"invalid chat response: {e}") from e
    transport._record_exchange(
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
    result.fingerprint = fingerprint.capture(resp.headers, data)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RequestError("invalid chat response: choices must be a non-empty list")
    if len(choices) != 1:
        raise RequestError("multiple choices in response (n>1 unsupported)")
    try:
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise ValueError("choice and message must be objects")
        msg = choice["message"]
        content = msg.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("message content must be a string or a list of chunks")
        thinking: list[dict[str, Any]] = []
        if isinstance(content, list):
            text, reasoning = _read_chunks(content, thinking)
        else:
            text, reasoning = content or "", ""
        result.content = text
        result.reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or reasoning
        if result.reasoning_content and not isinstance(result.reasoning_content, str):
            raise ValueError("message reasoning must be a string")
        if "reasoning_content" in msg or "reasoning" in msg:
            result.reasoning_channel = True
        result.thinking_chunks = _thinking_replay(thinking)
        result.finish_reason = choice.get("finish_reason")
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            result.tool_calls.append(
                ToolCall(
                    id=tc.get("id"), name=fn.get("name") or "", arguments=fn.get("arguments") or ""
                )
            )
    except (ValueError, AttributeError, TypeError, KeyError, IndexError) as e:
        raise RequestError(f"invalid chat response: {e}") from e
    usage = _parse_usage(data.get("usage"))
    if usage:
        result.usage = usage
        result.usage_source = "server"
    return result


async def chat_stream(payload: dict, transport: HttpTransport) -> ChatResult:
    result = ChatResult(streamed=True)
    first_token_t: float | None = None
    tool_acc: dict[int, dict[str, Any]] = {}
    # Raw thinking chunks, kept for the tool continuation's replay (see
    # _thinking_replay).
    thinking: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    frames: list[Any] = []
    # A reply is complete only with [DONE] or a finish_reason; EOF with
    # neither is a truncated stream (a healthy-looking ghost reply).
    saw_done = False
    saw_finish = False
    malformed = False
    choice_index: int | None = None
    choice_started = False
    multiple_choices = False
    async with transport._stream_events("/chat/completions", payload, frames) as (events, trace):
        async for frame in events:
            now = time.perf_counter()
            data_str = frame.text
            if data_str == "[DONE]":
                saw_done = True
                if transport._dump is not None:
                    frames.append("[DONE]")
                break
            chunk = frame.value
            if frame.malformed:
                malformed = True
                if transport._dump is not None:
                    frames.append(chunk)
                continue
            if transport._dump is not None:
                frames.append(chunk)
            # The fingerprint is a top-level member of every chunk.
            fingerprint.keep_first(result.fingerprint, fingerprint.capture(None, chunk))

            usage = _parse_usage(chunk.get("usage"))
            if usage:
                result.usage = usage
                result.usage_source = "server"
            choices = chunk.get("choices")
            if choices is not None and not isinstance(choices, list):
                raise ValueError("choices must be a list")
            if choices and len(choices) > 1:
                # Each entry in one chunk is a distinct answer, even when
                # indexes are omitted or duplicated.
                multiple_choices = True
                continue
            for choice in choices or []:
                index = choice.get("index", 0)
                if not choice_started:
                    choice_index = index
                    choice_started = True
                elif index != choice_index:
                    multiple_choices = True
                    continue  # never merge independent answers
                delta = choice.get("delta")
                if delta is not None and not isinstance(delta, dict):
                    raise ValueError("choice delta must be an object")
                delta = delta or {}
                if choice.get("finish_reason"):
                    result.finish_reason = choice["finish_reason"]
                    saw_finish = True
                content = delta.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    raise ValueError("choice content must be a string or a list of chunks")
                text = ""
                chunk_reasoning = ""
                if isinstance(content, list):
                    # Typed content chunks (Mistral): the answer and the
                    # reasoning trace both travel inside the list.
                    text, chunk_reasoning = _read_chunks(content, thinking)
                elif content:
                    text = content
                if text:
                    result.content += text
                    if first_token_t is None:
                        first_token_t = now
                rc = delta.get("reasoning_content") or delta.get("reasoning") or chunk_reasoning
                if rc and not isinstance(rc, str):
                    raise ValueError("choice reasoning must be a string")
                if "reasoning_content" in delta or "reasoning" in delta:
                    # channel presence — even empty — marks thinking mode
                    result.reasoning_channel = True
                if rc:
                    result.reasoning_content += rc
                    if first_token_t is None:
                        first_token_t = now
                tool_calls = delta.get("tool_calls")
                if tool_calls is not None and not isinstance(tool_calls, list):
                    raise ValueError("tool_calls must be a list")
                for tc in tool_calls or []:
                    idx = tc.get("index", 0)
                    if not isinstance(idx, int) or isinstance(idx, bool):
                        raise ValueError("tool call index must be an integer")
                    acc = tool_acc.setdefault(idx, {"id": None, "name": "", "args": []})
                    if tc.get("id") is not None and not isinstance(tc["id"], str):
                        raise ValueError("tool call id must be a string")
                    if tc.get("id"):
                        acc["id"] = tc["id"]
                    fn = tc.get("function")
                    if fn is not None and not isinstance(fn, dict):
                        raise ValueError("tool call function must be an object")
                    fn = fn or {}
                    if fn.get("name") is not None and not isinstance(fn["name"], str):
                        raise ValueError("tool call name must be a string")
                    if fn.get("name"):
                        acc["name"] = fn["name"]
                    arguments = fn.get("arguments")
                    if arguments is not None and not isinstance(arguments, str):
                        raise ValueError("tool call arguments must be a string")
                    if arguments:
                        acc["args"].append(arguments)
                    has_tool_payload = bool(tc.get("id") or fn.get("name") or arguments)
                    if has_tool_payload and first_token_t is None:
                        first_token_t = now

    # Transport finalizes the exchange before protocol errors are raised.
    if malformed:
        raise RequestError("malformed SSE data frame")
    if multiple_choices:
        raise RequestError("multiple choices in stream (n>1 unsupported)")
    if not saw_done and not saw_finish:
        raise RequestError("stream ended without [DONE] or finish_reason")

    assert trace.end_t is not None
    result.thinking_chunks = _thinking_replay(thinking)
    fingerprint.keep_first(result.fingerprint, fingerprint.capture(trace.headers, None))
    result.ttft_ms = (first_token_t - t0) * 1000 if first_token_t is not None else None
    result.e2e_ms = (trace.end_t - t0) * 1000
    result.tool_calls = [
        ToolCall(id=a["id"], name=a["name"], arguments="".join(a["args"]))
        for _, a in sorted(tool_acc.items())
    ]
    return result
