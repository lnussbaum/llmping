"""OpenAI Chat Completions request and response handling."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from llmping.models import ChatResult, RequestError, ToolCall, Usage, int_or_none
from llmping.sse import iter_events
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


async def chat_stream(payload: dict, transport: HttpTransport) -> ChatResult:
    result = ChatResult(streamed=True)
    first_token_t: float | None = None
    tool_acc: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    http = await transport._get_client()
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
            asyncio.timeout(transport.timeout),
            http.stream("POST", "/chat/completions", json=payload) as resp,
        ):
            status = resp.status_code
            resp_headers = dict(resp.headers)
            if resp.status_code >= 400:
                body = await transport._error_body(resp)
                transport._record_exchange("/chat/completions", payload, status, resp_headers, body)
                raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
            async for frame in iter_events(
                resp.aiter_lines(),
                on_line=raw_lines.append if transport._dump is not None else None,
            ):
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
                        has_tool_payload = bool(
                            tc.get("id") or fn.get("name") or fn.get("arguments")
                        )
                        if has_tool_payload and first_token_t is None:
                            first_token_t = now
        end_t = time.perf_counter()
        transport._record_exchange(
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
        transport._record_exchange(
            "/chat/completions",
            payload,
            status,
            resp_headers,
            "\n".join(raw_lines),
            decoded=frames,
            note=f"timeout after {transport.timeout}s",
        )
        raise RequestError(f"timeout after {transport.timeout}s") from e
    except httpx.HTTPError as e:
        transport._record_exchange(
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
