"""Client tests against the real mock server (ground-truth timing)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from llmping.client import LLMClient, RequestError
from llmping.scenario import READ_FILE_TOOL
from llmping.transport import ERROR_BODY_LIMIT
from tests.mockserver import MockOpenAIServer


class _CannedStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes, delay: float = 0.0, tail_delay: float = 0.0):
        self._chunks = chunks
        self._delay = delay
        self._tail_delay = tail_delay

    async def __aiter__(self):
        for chunk in self._chunks:
            if self._delay:
                await asyncio.sleep(self._delay)
            yield chunk
        if self._tail_delay:
            await asyncio.sleep(self._tail_delay)


def _stream_client(
    *chunks: bytes,
    status: int = 200,
    delay: float = 0.0,
    tail_delay: float = 0.0,
    timeout: float = 60.0,
    api: str = "openai",
) -> LLMClient:
    """Client wired to a canned SSE body — lets a test cut the stream short."""
    return LLMClient(
        "http://stub/v1",
        timeout=timeout,
        api=api,
        http_transport=httpx.MockTransport(
            lambda request: httpx.Response(
                status,
                stream=_CannedStream(*chunks, delay=delay, tail_delay=tail_delay),
                headers={"content-type": "text/event-stream"},
            )
        ),
    )


async def test_chat_non_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat("m", [{"role": "user", "content": "Reply with the single word: pong."}])
        assert "pong" in res.content
        assert res.e2e_ms is not None and res.e2e_ms > 0
        assert res.ttft_ms is None  # no first token without streaming
        assert res.usage_source == "server"


async def test_chat_custom_headers():
    # Provider `headers:` are sent verbatim, after the built-in auth header.
    seen: httpx.Headers | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen = request.headers
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "pong"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    client = LLMClient(
        "http://stub/v1",
        "tok",
        headers={"x-litellm-enable-message-redaction": "true"},
        http_transport=httpx.MockTransport(handler),
    )
    try:
        res = await client.chat("m", [{"role": "user", "content": "hi"}])
    finally:
        await client.close()

    assert res.content == "pong"
    assert seen is not None
    assert seen["x-litellm-enable-message-redaction"] == "true"
    assert seen["authorization"] == "Bearer tok"


async def test_custom_authorization_overrides_builtin_case_insensitively():
    seen: httpx.Headers | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen = request.headers
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "pong"}, "finish_reason": "stop"},
                ]
            },
        )

    dumps: list[dict] = []
    client = LLMClient(
        "http://stub/v1",
        "tok",
        headers={"authorization": "custom"},
        dump_exchange=dumps.append,
        http_transport=httpx.MockTransport(handler),
    )
    async with client:
        await client.chat("m", [{"role": "user", "content": "hi"}])

    assert seen is not None
    assert seen.get_list("authorization") == ["custom"]
    dumped_headers = dumps[0]["request"]["headers"]
    assert sum(name.lower() == "authorization" for name in dumped_headers) == 1
    assert dumped_headers["authorization"] == "***"


async def test_chat_stream_ground_truth_timing(mock_server):
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            max_tokens=8,
        )
        assert res.streamed
        assert res.content == "pong"
        # mock emits one chunk per token at 20 ms; first chunk after 20 ms.
        assert res.ttft_ms is not None and 5 <= res.ttft_ms <= 500
        assert res.e2e_ms is not None and res.e2e_ms >= res.ttft_ms


async def test_chat_stream_usage(mock_server):
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Count from 1 to 5."}],
            stream=True,
            stream_options={"include_usage": True},
        )
        assert res.usage is not None
        assert res.usage_source == "server"
        assert res.usage.completion_tokens is not None
        assert res.finish_reason in ("stop", "length")


async def test_chat_tool_calls(mock_server):
    async with LLMClient(mock_server.base_url) as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "What is the current temperature in Paris?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_temperature",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ],
            tool_choice={"type": "function", "function": {"name": "get_current_temperature"}},
        )
        assert res.tool_calls
        assert res.tool_calls[0].name == "get_current_temperature"
        assert res.tool_calls[0].arguments


async def test_chat_stream_captures_reasoning_content(mock_server):
    # reasoning models emit reasoning_content deltas; ping's `chars` counts
    # them, so the client must surface them. The mock only emits reasoning
    # for apples/how-many prompts.
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "How many apples do I have left?"}],
            stream=True,
            max_tokens=8,
        )
    assert res.reasoning_content  # non-empty reasoning stream captured
    assert res.content == "1"
    assert len(res.content) + len(res.reasoning_content) > len(res.content)


async def test_chat_stream_thinking_only_no_content(mock_server_think_only):
    # qwen-3.8-27b failure mode: the server streams reasoning_content but
    # zero content, then finish_reason "stop". The client must surface the
    # reasoning while leaving content empty — the scenario ok-gate keys off
    # that distinction.
    async with LLMClient(mock_server_think_only.base_url, "tok") as c:
        res = await c.chat(
            "qwen-thinker",
            [{"role": "user", "content": "Review these files for me."}],
            stream=True,
        )
    assert res.reasoning_content  # thinking happened...
    assert res.content == ""  # ...but no visible answer was emitted


async def test_chat_stream_empty_responder(mock_server_empty):
    # Some servers answer HTTP 200 with a completely empty stream (thinking
    # starved of budget): no content AND no reasoning, no first token. The
    # client must surface that signature so ping can count it as a loss.
    async with LLMClient(mock_server_empty.base_url, "tok") as c:
        res = await c.chat(
            "empty-model",
            [{"role": "user", "content": "Reply with pong."}],
            stream=True,
        )
    assert res.content == ""
    assert res.reasoning_content == ""
    assert res.ttft_ms is None  # no first content/reasoning/tool delta arrived
    # the mock honours include_usage, so tokens come from the usage block
    assert res.output_tokens is not None


async def test_stream_without_completion_marker_is_a_loss():
    # A proxy that closes after the first chunk must not look healthy: no
    # [DONE] and no finish_reason means the reply is truncated.
    chunk = b'data: {"choices":[{"delta":{"content":"pong"},"finish_reason":null}]}\n\n'
    async with _stream_client(chunk) as c:
        with pytest.raises(RequestError, match="without"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


@pytest.mark.parametrize(
    ("api", "terminal"),
    [
        ("openai", b"data: [DONE]\n\n"),
        ("anthropic", b'data: {"type":"message_stop"}\n\n'),
        (
            "responses",
            b'data: {"type":"response.completed","response":{"status":"completed",'
            b'"output":[]}}\n\n',
        ),
    ],
)
async def test_stream_malformed_frame_is_a_loss(api, terminal):
    async with _stream_client(b"data: not json\n\n", terminal, api=api) as c:
        with pytest.raises(RequestError, match="malformed"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_stream_finish_reason_without_done_is_accepted():
    # [DONE] is optional when a finish_reason arrived — requiring it
    # unconditionally would break working servers.
    chunk = b'data: {"choices":[{"delta":{"content":"pong"},"finish_reason":"stop"}]}\n\n'
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.finish_reason == "stop"


_TAIL_CHUNKS = {
    # finish_reason without [DONE]: the loop reads to EOF, so the tail
    # delay is part of the request, not an early [DONE] break.
    "openai": [
        b'data: {"choices":[{"delta":{"content":"pong"},"finish_reason":"stop"}]}\n\n',
    ],
    "anthropic": [
        b'data: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"text","text":""}}\n\n',
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"pong"}}\n\n',
        b'data: {"type":"message_stop"}\n\n',
    ],
    "responses": [
        b'data: {"type":"response.output_text.delta","item_id":"m",'
        b'"output_index":0,"delta":"pong"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"message","role":"assistant",'
        b'"content":[{"type":"output_text","text":"pong"}]}],'
        b'"usage":{"input_tokens":2,"output_tokens":1}}}\n\n',
    ],
}


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_stream_e2e_includes_stream_tail(api):
    # The last parsed frame is not the end of the request: a delayed close
    # must be included in e2e, not just the last chunk's arrival time.
    async with _stream_client(*_TAIL_CHUNKS[api], api=api, tail_delay=0.2) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.e2e_ms is not None and res.e2e_ms >= 150


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_stream_exchange_is_recorded_exactly_once(api):
    dumps: list[dict] = []
    async with _stream_client(*_TAIL_CHUNKS[api], api=api) as c:
        c._dump = dumps.append
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert len(dumps) == 1
    response = dumps[0]["response"]
    assert response["status"] == 200
    assert "data:" in response["body_raw"]
    assert response["body"]


_MULTILINE_CHUNKS = {
    "openai": [
        b'data: {"choices":[\n',
        b'data: {"delta":{"content":"pong"},"finish_reason":"stop"}]}\n\n',
    ],
    "anthropic": [
        b'data: {"type":"content_block_delta",\n',
        b'data: "index":0,"delta":{"type":"text_delta","text":"pong"}}\n\n',
        b'data: {"type":"message_stop"}\n\n',
    ],
    "responses": [
        b'data: {"type":"response.output_text.delta",\n',
        b'data: "delta":"pong"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n',
    ],
}


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_multiline_sse_events_are_valid(api):
    # SSE data fields accumulate until a blank line and join with newlines;
    # they are not independent JSON documents.
    async with _stream_client(*_MULTILINE_CHUNKS[api], api=api) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"


async def test_whitespace_only_sse_line_is_not_an_event_boundary():
    chunks = (
        b'data: {"choices":[\n   \n',
        b'data: {"delta":{"content":"pong"},"finish_reason":"stop"}]}\n\n',
    )
    async with _stream_client(*chunks) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"


def test_sse_decoder_flushes_final_event_at_eof():
    from llmping.sse import SSEDecoder

    decoder = SSEDecoder()
    assert decoder.feed_line('data: {"complete": true}') is None
    event = decoder.finish()
    assert event is not None
    assert event.value == {"complete": True}
    assert not event.malformed


async def test_responses_terminal_event_without_trailing_blank_line():
    # Exercise iter_events' EOF flush, not just SSEDecoder.finish() directly.
    chunk = (
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"message","role":"assistant",'
        b'"content":[{"type":"output_text","text":"pong"}]}]}}'
    )
    async with _stream_client(chunk, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.finish_reason == "completed"


async def test_responses_ttft_waits_for_payload_delta():
    chunks = (
        b'data: {"type":"response.output_item.added","output_index":0,'
        b'"item":{"type":"message","id":"m","role":"assistant","content":[]}}\n\n',
        b'data: {"type":"response.output_text.delta","delta":"pong"}\n\n'
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses", delay=0.12) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    # Two 120 ms chunks: the empty item starts first, actual text arrives
    # second. Lifecycle-only arrival must not count as the first token.
    assert res.ttft_ms is not None and res.ttft_ms >= 180


async def test_openai_ttft_ignores_empty_tool_placeholder():
    chunk = (
        b'data: {"choices":[{"delta":{"tool_calls":['
        b'{"index":0,"function":{"arguments":""}}]},"finish_reason":"stop"}]}\n\n'
    )
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.ttft_ms is None


async def test_responses_ttft_ignores_empty_tool_placeholder():
    chunks = (
        b'data: {"type":"response.output_item.added","output_index":0,'
        b'"item":{"type":"function_call","id":"","call_id":"",'
        b'"name":"","arguments":""}}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.ttft_ms is None


async def test_responses_terminal_fallback_ignores_empty_tool_placeholder():
    chunk = (
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"function_call","id":"","call_id":"",'
        b'"name":"","arguments":""}]}}\n\n'
    )
    async with _stream_client(chunk, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.ttft_ms is None


async def test_anthropic_ttft_ignores_empty_start_and_signature():
    chunks = (
        b'data: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"thinking","thinking":"","signature":""}}\n\n',
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"signature_delta","signature":"sig"}}\n\n',
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"thinking_delta","thinking":"thinking"}}\n\n'
        b'data: {"type":"message_stop"}\n\n',
    )
    async with _stream_client(*chunks, api="anthropic", delay=0.1) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == "thinking"
    # Only the third 100 ms chunk carries output; neither the empty block
    # start nor its signature is a content/reasoning/tool token.
    assert res.ttft_ms is not None and res.ttft_ms >= 250


async def test_anthropic_ttft_counts_redacted_thinking_payload():
    chunks = (
        b'data: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"redacted_thinking","data":"encrypted"}}\n\n'
        b'data: {"type":"content_block_stop","index":0}\n\n'
        b'data: {"type":"message_stop"}\n\n',
    )
    async with _stream_client(*chunks, api="anthropic") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_channel
    assert res.ttft_ms is not None


@pytest.mark.parametrize(
    ("api", "chunk"),
    [
        ("openai", b'data: {"choices":[]}\n\n'),
        ("anthropic", b'data: {"type":"ping"}\n\n'),
        ("responses", b'data: {"type":"response.created","response":{}}\n\n'),
    ],
)
async def test_timeout_is_a_total_deadline(api, chunk):
    # Each gap stays below the per-read timeout, but the two chunks together
    # exceed the total deadline: a trickle must not keep the request alive.
    dumps: list[dict] = []
    async with _stream_client(chunk, chunk, delay=0.1, timeout=0.15, api=api) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="timeout after"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1
    assert dumps[0]["note"] == "timeout after 0.15s"


async def test_request_timeout_is_a_total_deadline():
    # The non-streaming path (--list-models) gets the same total deadline.
    async with _stream_client(b"{}", delay=0.3, timeout=0.05) as c:
        with pytest.raises(RequestError, match="timeout after"):
            await c.models()


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_error_body_keeps_bounded_tail(api):
    body = b"x" * (ERROR_BODY_LIMIT + 1000) + b"tail"
    seen: list[dict] = []
    async with _stream_client(body, status=400, api=api) as c:
        c._dump = seen.append
        with pytest.raises(RequestError) as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert "HTTP 400" in str(exc_info.value)
    assert "truncated 1004 bytes" in str(exc_info.value)
    assert str(exc_info.value).endswith("tail")
    assert len(str(exc_info.value)) < ERROR_BODY_LIMIT + 500
    assert seen
    assert seen[0]["response"]["body_raw"].endswith("tail")
    assert "truncated 1004 bytes" in seen[0]["response"]["body_raw"]
    assert seen[0]["response"]["body"] is None  # an HTTP error, not an empty SSE stream


async def test_non_stream_error_body_keeps_bounded_tail():
    body = b"y" * (ERROR_BODY_LIMIT + 1000) + b"tail"
    seen: list[dict] = []
    async with _stream_client(body, status=400) as c:
        c._dump = seen.append
        with pytest.raises(RequestError) as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}])
    assert "truncated 1004 bytes" in str(exc_info.value)
    assert str(exc_info.value).endswith("tail")
    assert len(str(exc_info.value)) < ERROR_BODY_LIMIT + 500
    assert seen and seen[0]["response"]["body_raw"].endswith("tail")


async def test_small_error_body_is_kept_whole():
    body = b"wrapped upstream detail"
    async with _stream_client(body, status=400) as c:
        with pytest.raises(RequestError) as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}])
    assert body.decode() in str(exc_info.value)
    assert "truncated" not in str(exc_info.value)


async def test_usage_with_bad_types_is_ignored():
    # A 200 response with string token counts (or non-dict details) must not
    # turn into a TypeError when the session sums the usage.
    chunk = (
        b'data: {"choices":[],"usage":{"completion_tokens":"8","prompt_tokens":"5",'
        b'"prompt_tokens_details":"oops"}}\n\n'
        b"data: [DONE]\n\n"
    )
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.usage is not None
    assert res.usage.completion_tokens is None
    assert res.usage.prompt_tokens is None
    assert res.usage.cached_tokens is None
    assert res.output_tokens is None


async def test_chat_plain_malformed_json_is_a_request_error():
    seen: list[dict] = []
    async with _stream_client(b"not json") as c:
        c._dump = seen.append
        with pytest.raises(RequestError, match="invalid chat response"):
            await c.chat("m", [{"role": "user", "content": "hi"}])
    assert seen and seen[0]["response"]["body_raw"] == "not json"


async def test_models_malformed_json_is_a_request_error():
    async with _stream_client(b"not json") as c:
        with pytest.raises(RequestError, match="invalid /models response"):
            await c.models()


async def test_output_tokens_none_without_usage(mock_server):
    # A server that sends NO usage block reports no token count — a chunk
    # count is not a token count, and the fallback mislabeled frames as
    # tokens. output_tokens must be None instead.
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            extra_body={"stream_options": {"include_usage": False}},
        )
    assert res.usage is None
    assert res.streamed
    assert res.content  # frames arrived...
    assert res.output_tokens is None  # ...but no fake token count


async def test_chat_stream_parallel_tool_calls(mock_server):
    # read_file is requested by name → the mock emits TWO parallel calls
    # (fib.py + README.md), mirroring the real gemma-4-31b server behaviour
    # that broke the agentic session before the multi-call fix. (Ping
    # itself never names a tool — this exercises the client passthrough.)
    async with LLMClient(mock_server.base_url) as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Read both files for me."}],
            stream=True,
            tools=[READ_FILE_TOOL.schema()],
            tool_choice={"type": "function", "function": {"name": "read_file"}},
        )
    assert [tc.name for tc in res.tool_calls] == ["read_file", "read_file"]
    assert "src/fib.py" in res.tool_calls[0].arguments
    assert "README.md" in res.tool_calls[1].arguments


async def test_error_status(mock_server_failing):
    async with LLMClient(mock_server_failing.base_url) as c:
        with pytest.raises(RequestError) as exc_info:
            await c.chat("fail-model", [{"role": "user", "content": "hi"}])
        assert exc_info.value.status == 503


async def test_named_tool_choice_400_on_thinking_mode_server(mock_server_no_named_tool_choice):
    # Mock fidelity for the real deepseek-v4.1-flash-1017 validation: a
    # named tool_choice in thinking mode is a 400 naming `tool_choice`
    # ("use `auto` or `none`, or disable thinking"). Ping itself never
    # sends one — this pins the server class the fix targets.
    async with LLMClient(mock_server_no_named_tool_choice.base_url) as c:
        with pytest.raises(RequestError) as exc_info:
            await c.chat(
                "deepseek-v4.1-flash-1017",
                [{"role": "user", "content": "Read both files for me."}],
                stream=True,
                tools=[READ_FILE_TOOL.schema()],
                tool_choice={"type": "function", "function": {"name": "read_file"}},
            )
        assert exc_info.value.status == 400
        assert "tool_choice" in str(exc_info.value)


async def test_reasoning_passthrough_required_on_thinking_mode_server(
    mock_server_reasoning_passthrough,
):
    # Mock fidelity for the second deepseek-v4.1-flash-1017 validation: an
    # assistant message that carries tool_calls must carry the
    # reasoning_content FIELD back — dropping it is a 400 naming
    # reasoning_content. The tool-call turn streams the channel EMPTY
    # (the model didn't think — the observed flash signature), exactly like
    # the real server: presence, not content, is the contract.
    async with LLMClient(mock_server_reasoning_passthrough.base_url) as c:
        res = await c.chat(
            "deepseek-v4.1-flash-1017",
            [{"role": "user", "content": "Read both files for me."}],
            stream=True,
            tools=[READ_FILE_TOOL.schema()],
            tool_choice="auto",
        )
        assert res.reasoning_channel is True  # the channel streamed (empty)
        assert res.reasoning_content == ""
        assert res.tool_calls
        with pytest.raises(RequestError) as exc_info:
            await c.chat(
                "deepseek-v4.1-flash-1017",
                [
                    {"role": "user", "content": "Read both files for me."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
                ],
                stream=True,
                tools=[READ_FILE_TOOL.schema()],
                tool_choice="auto",
            )
        assert exc_info.value.status == 400
        assert "reasoning_content" in str(exc_info.value)


# --- typed content chunks (Mistral) ---------------------------------------------
#
# Mistral's reasoning models and the GLM models it hosts answer with typed
# chunks inside a list-valued `content`: `thinking` chunks carry the trace,
# `text` chunks the answer, and `reference` chunks mark citations. There is
# no `reasoning_content` field on either side of the exchange.


def _sse(*objects: object) -> bytes:
    """SSE frames for parsed objects (a str is sent verbatim, e.g. [DONE])."""
    return b"".join(
        f"data: {o if isinstance(o, str) else json.dumps(o)}\n\n".encode() for o in objects
    )


def _chat_chunk(delta: dict, finish: str | None = None) -> dict:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _thinking(text: str) -> dict:
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}], "closed": True}


async def test_openai_stream_typed_content_chunks():
    # Mistral's documented stream shape: the thinking phase sends lists of
    # thinking chunks, the transition sends ONE list holding a closing
    # thinking chunk and the first text chunk, then the answer continues as
    # a plain string. Concatenating that list onto the accumulated text lost
    # the round with "can only concatenate str (not "list") to str".
    chunks = _sse(
        _chat_chunk({"content": [_thinking("Let me ")], "role": "assistant"}),
        _chat_chunk({"content": [_thinking("check."), {"type": "text", "text": "po"}]}),
        _chat_chunk({"content": "ng"}, "stop"),
        "[DONE]",
    )
    async with _stream_client(chunks) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.reasoning_content == "Let me check."
    # chunks are not the deepseek-style channel: no field to pass back
    assert res.reasoning_channel is False
    # the trace is replayed as the server returns it unstreamed: one
    # thinking chunk holding all of it
    assert res.thinking_chunks == [_thinking("Let me check.")]
    assert res.ttft_ms is not None


async def test_openai_plain_typed_content_chunks():
    # `--extra-body '{"stream": false}'` takes the plain path, where the
    # whole message arrives as one chunk list.
    body = json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": [_thinking("Let me check."), {"type": "text", "text": "pong"}],
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    ).encode()
    async with _stream_client(body) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}])
    assert res.content == "pong"
    assert res.reasoning_content == "Let me check."
    assert res.reasoning_channel is False
    assert res.thinking_chunks == [_thinking("Let me check.")]


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ({"content": {"type": "text", "text": "pong"}}, "message content must be a string"),
        (
            {"content": "pong", "reasoning_content": [{"type": "text", "text": "x"}]},
            "message reasoning must be a string",
        ),
    ],
)
async def test_openai_plain_unreadable_content_is_request_error(message, reason):
    # The plain path names what it cannot read, like the streaming one.
    body = json.dumps({"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
    async with _stream_client(body.encode()) as c:
        with pytest.raises(RequestError, match="invalid chat response") as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}])
    assert reason in str(exc_info.value)


async def test_openai_typed_chunk_ttft_counts_thinking_text_only():
    # A closing thinking chunk and an empty string carry no text and are no
    # tokens; the thinking text is. Three 100 ms chunks: counting from the
    # last one puts ttft at >= 250 ms.
    frames = [
        _sse(_chat_chunk({"content": [{"type": "thinking", "thinking": [], "closed": True}]})),
        _sse(_chat_chunk({"content": ""})),
        _sse(_chat_chunk({"content": [_thinking("hmm")]}, "stop")),
    ]
    async with _stream_client(*frames, delay=0.1) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == ""
    assert res.reasoning_content == "hmm"
    assert res.ttft_ms is not None and res.ttft_ms >= 250


async def test_openai_closing_thinking_chunk_alone_is_not_a_reply():
    # The closing marker without any trace: no reasoning, nothing to replay,
    # and no first token.
    chunk = _sse(
        _chat_chunk({"content": [{"type": "thinking", "closed": True}]}, "stop"),
    )
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == ""
    assert res.thinking_chunks is None
    assert res.ttft_ms is None


async def test_openai_typed_chunks_skip_citation_markers():
    # Citations interleave `reference` markers with the text; they carry no
    # text and must not break the answer apart.
    chunk = _sse(
        _chat_chunk(
            {
                "content": [
                    {"type": "text", "text": "po"},
                    {"type": "reference", "reference_ids": [0]},
                    {"type": "text", "text": "ng"},
                ]
            },
            "stop",
        ),
    )
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.thinking_chunks is None


async def test_openai_typed_chunks_accept_bare_string_thinking():
    chunk = _sse(
        _chat_chunk({"content": [{"type": "thinking", "thinking": "hmm"}]}),
        _chat_chunk({"content": "pong"}, "stop"),
    )
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == "hmm"
    assert res.thinking_chunks == [_thinking("hmm")]


async def test_openai_signed_thinking_chunks_are_replayed_verbatim():
    # A signature covers the chunk it arrived with: signed reasoning is
    # handed back exactly as it came, not rebuilt into one merged chunk.
    signed = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "Let me "}], "signature": "s1"},
        {"type": "thinking", "thinking": [{"type": "text", "text": "check."}], "signature": "s2"},
    ]
    chunk = _sse(_chat_chunk({"content": signed}), _chat_chunk({"content": "pong"}, "stop"))
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == "Let me check."
    assert res.thinking_chunks == signed


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ([{"type": "hologram"}], "unsupported content chunk type: 'hologram'"),
        (["text"], "content chunk must be an object"),
        ([{"type": "text", "text": 5}], "content chunk text must be a string"),
        ([{"type": "thinking", "thinking": {}}], "thinking chunk must hold a list of chunks"),
        ({"type": "text", "text": "pong"}, "choice content must be a string or a list of chunks"),
    ],
)
async def test_openai_unreadable_content_chunk_is_recorded_error(content, message):
    # A chunk llmping cannot read is a protocol failure with a nameable
    # reason, not a TypeError from string concatenation.
    dumps: list[dict] = []
    chunk = _sse(_chat_chunk({"content": content}, "stop"))
    async with _stream_client(chunk) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="invalid stream event") as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert str(exc_info.value) == f"invalid stream event: {message}"
    assert len(dumps) == 1


async def test_openai_stream_non_string_reasoning_is_recorded_error():
    dumps: list[dict] = []
    chunk = _sse(_chat_chunk({"reasoning_content": [{"type": "text", "text": "x"}]}, "stop"))
    async with _stream_client(chunk) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="choice reasoning must be a string"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1


async def test_content_chunk_server_rejects_reasoning_field(mock_server_content_chunks):
    # Mock fidelity for Mistral's closed request schema: an assistant message
    # has no `reasoning_content` member, and sending one is a 422. The
    # deepseek-style passback would lose every tool round on this server
    # class; the trace goes back as a thinking chunk in `content` instead.
    tools = [READ_FILE_TOOL.schema()]
    user = {"role": "user", "content": "Read both files for me."}
    async with LLMClient(mock_server_content_chunks.base_url) as c:
        res = await c.chat("zai-glm-5-4", [user], stream=True, tools=tools, tool_choice="auto")
        assert res.tool_calls
        assert res.reasoning_content  # the trace arrived as thinking chunks
        assert res.reasoning_channel is False  # ...not as the field
        assert res.thinking_chunks
        assistant = {
            "role": "assistant",
            "content": res.thinking_chunks,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in res.tool_calls
            ],
        }
        # the mock replays each file from its tool result's `path`
        results = [
            {"role": "tool", "tool_call_id": call.id, "content": call.arguments}
            for call in res.tool_calls
        ]
        with pytest.raises(RequestError) as exc_info:
            await c.chat(
                "zai-glm-5-4",
                [user, {**assistant, "content": None, "reasoning_content": res.reasoning_content}]
                + results,
                stream=True,
                tools=tools,
                tool_choice="auto",
            )
        assert exc_info.value.status == 422
        assert "reasoning_content" in str(exc_info.value)
        # ...while the replayed thinking chunk is accepted
        replayed = await c.chat(
            "zai-glm-5-4", [user, assistant] + results, stream=True, tools=tools, tool_choice="auto"
        )
        assert replayed.content  # every file is read: the mock answers
        assert replayed.reasoning_content  # and it thought again


async def test_anthropic_chat_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="anthropic") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            max_tokens=8,
        )
    assert res.content == "pong"
    assert res.streamed
    assert res.ttft_ms is not None
    assert res.usage is not None
    assert res.usage.prompt_tokens is not None
    assert res.usage.completion_tokens is not None


async def test_anthropic_chat_non_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="anthropic") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            max_tokens=8,
        )
    assert res.content == "pong"
    assert not res.streamed
    assert res.usage_source == "server"
    assert res.finish_reason == "end_turn"


async def test_anthropic_tool_calls(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="anthropic") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Read both files for me."}],
            stream=True,
            tools=[READ_FILE_TOOL.schema()],
            tool_choice="auto",
            max_tokens=64,
        )
    assert [tc.name for tc in res.tool_calls] == ["read_file", "read_file"]
    assert "src/fib.py" in res.tool_calls[0].arguments


async def test_anthropic_non_stream_tool_calls(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="anthropic") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Read both files for me."}],
            tools=[READ_FILE_TOOL.schema()],
            tool_choice="auto",
            max_tokens=64,
        )
    assert [tc.name for tc in res.tool_calls] == ["read_file", "read_file"]
    assert json.loads(res.tool_calls[0].arguments)["path"] == "src/fib.py"


async def test_anthropic_stream_without_message_stop_is_a_loss():
    # Anthropic has no [DONE]; message_stop is the completion marker.
    chunk = (
        b'data: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"text","text":""}}\n\n'
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"pong"}}\n\n'
    )
    async with _stream_client(chunk, api="anthropic") as c:
        with pytest.raises(RequestError, match="message_stop"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_anthropic_stop_reason_without_message_stop_is_a_loss():
    chunk = (
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"pong"}}\n\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":1}}\n\n'
    )
    async with _stream_client(chunk, api="anthropic") as c:
        with pytest.raises(RequestError, match="message_stop"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_anthropic_models_list(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="anthropic") as c:
        names = await c.models()
    assert names == MockOpenAIServer.DEFAULT_MODELS


async def test_anthropic_wire_shape():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = LLMClient(
        "http://stub/v1", "tok", api="anthropic", http_transport=httpx.MockTransport(handler)
    )
    async with client:
        res = await client.chat("m", [{"role": "user", "content": "hi"}], max_tokens=8)
    assert res.content == "pong"
    assert res.usage is not None and res.usage.prompt_tokens == 2
    assert seen["url"] == "http://stub/v1/messages"
    assert seen["body"]["max_tokens"] == 8
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]


async def test_anthropic_usage_sums_cache_buckets():
    # Anthropic splits the prompt across input_tokens (uncached),
    # cache_creation_input_tokens (written) and cache_read_input_tokens
    # (hit). Only the first is the wire's input_tokens; the reported prompt
    # must be their sum, or a padded/cached prompt looks empty.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 103,
                    "output_tokens": 7,
                    "cache_creation_input_tokens": 150016,
                    "cache_read_input_tokens": 11,
                },
            },
        )

    client = LLMClient(
        "http://stub/v1", "tok", api="anthropic", http_transport=httpx.MockTransport(handler)
    )
    async with client:
        res = await client.chat("m", [{"role": "user", "content": "hi"}], max_tokens=8)
    assert res.usage is not None
    assert res.usage.prompt_tokens == 103 + 150016 + 11
    assert res.usage.cached_tokens == 11  # hits, not cache writes


async def test_anthropic_stream_zeroed_delta_keeps_usage():
    # Some proxies echo zeroed input buckets in message_delta; that must not
    # wipe the message_start prompt/cache totals.
    client = _stream_client(
        b"event: message_start\n"
        b'data: {"type": "message_start", "message": {"usage": '
        b'{"input_tokens": 103, "output_tokens": 1, '
        b'"cache_creation_input_tokens": 150016, "cache_read_input_tokens": 11}}}\n\n'
        b"event: content_block_start\n"
        b'data: {"type": "content_block_start", "index": 0, '
        b'"content_block": {"type": "text", "text": ""}}\n\n'
        b"event: content_block_delta\n"
        b'data: {"type": "content_block_delta", "index": 0, '
        b'"delta": {"type": "text_delta", "text": "pong"}}\n\n'
        b"event: message_delta\n"
        b'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, '
        b'"usage": {"input_tokens": 0, "output_tokens": 7, '
        b'"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}\n\n'
        b"event: message_stop\n"
        b'data: {"type": "message_stop"}\n\n',
        api="anthropic",
    )
    async with client:
        res = await client.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.usage is not None
    assert res.usage.prompt_tokens == 103 + 150016 + 11
    assert res.usage.cached_tokens == 11


async def test_anthropic_headers():
    client = LLMClient("http://stub/v1", "tok", api="anthropic")
    http = await client._get_client()
    assert http.headers["x-api-key"] == "tok"
    assert http.headers["authorization"] == "Bearer tok"
    assert http.headers["anthropic-version"] == "2023-06-01"
    await client.close()


async def test_anthropic_sends_both_auth_schemes_and_redacts_dump():
    seen: httpx.Headers | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen = request.headers
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "pong"}], "stop_reason": "end_turn"},
        )

    dumps: list[dict] = []
    client = LLMClient(
        "http://stub/v1",
        "secret",
        api="anthropic",
        dump_exchange=dumps.append,
        http_transport=httpx.MockTransport(handler),
    )
    async with client:
        await client.chat("m", [{"role": "user", "content": "hi"}])

    assert seen is not None
    assert seen["x-api-key"] == "secret"
    assert seen["authorization"] == "Bearer secret"
    dumped = dumps[0]["request"]["headers"]
    assert dumped["x-api-key"] == "***"
    assert dumped["authorization"] == "***"


async def test_anthropic_tool_continuation_shape():
    # The internal history is OpenAI-shaped; on the wire it must become
    # tool_use blocks plus one user message of tool_result blocks.
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        )

    client = LLMClient(
        "http://stub/v1", "tok", api="anthropic", http_transport=httpx.MockTransport(handler)
    )
    async with client:
        await client.chat(
            "m",
            [
                {"role": "user", "content": "read it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"a"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            ],
            max_tokens=8,
        )
    messages = seen["body"]["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a"}}
        ],
    }
    assert messages[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "file body"}],
    }


async def test_responses_chat_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="responses") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            max_tokens=8,
        )
    assert res.content == "pong"
    assert res.streamed
    assert res.ttft_ms is not None
    assert res.usage is not None
    assert res.usage.prompt_tokens is not None
    assert res.usage.completion_tokens is not None


async def test_responses_chat_non_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="responses") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            max_tokens=8,
        )
    assert res.content == "pong"
    assert not res.streamed
    assert res.usage_source == "server"
    assert res.finish_reason == "completed"


async def test_responses_tool_calls(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="responses") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Read both files for me."}],
            stream=True,
            tools=[READ_FILE_TOOL.schema()],
            tool_choice="auto",
            max_tokens=64,
        )
    assert [tc.name for tc in res.tool_calls] == ["read_file", "read_file"]
    assert "src/fib.py" in res.tool_calls[0].arguments


async def test_responses_non_stream_tool_calls(mock_server):
    async with LLMClient(mock_server.base_url, "tok", api="responses") as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Read both files for me."}],
            tools=[READ_FILE_TOOL.schema()],
            tool_choice="auto",
            max_tokens=64,
        )
    assert [tc.name for tc in res.tool_calls] == ["read_file", "read_file"]
    assert json.loads(res.tool_calls[0].arguments)["path"] == "src/fib.py"


async def test_responses_stream_without_completed_is_a_loss():
    chunk = (
        b'data: {"type":"response.output_text.delta","item_id":"m",'
        b'"output_index":0,"delta":"pong"}\n\n'
    )
    async with _stream_client(chunk, api="responses") as c:
        with pytest.raises(RequestError, match="response.completed"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_done_without_terminal_event_is_a_loss():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        b"data: [DONE]\n\n",
    )
    async with _stream_client(*chunks, api="responses") as c:
        with pytest.raises(RequestError, match="response.completed"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_done_after_completed_is_tolerated():
    chunks = (
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"message","role":"assistant",'
        b'"content":[{"type":"output_text","text":"pong"}]}]}}\n\n',
        b"data: [DONE]\n\n",
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"


async def test_responses_plain_incomplete_is_an_error():
    body = json.dumps(
        {
            "object": "response",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "partial"}],
                }
            ],
        }
    ).encode()
    async with _stream_client(body, api="responses") as c:
        with pytest.raises(RequestError, match="max_output_tokens"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_responses_stream_incomplete_is_an_error():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        b'data: {"type":"response.incomplete","response":{"status":"incomplete",'
        b'"incomplete_details":{"reason":"max_output_tokens"},"output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        with pytest.raises(RequestError, match="max_output_tokens"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_plain_failed_is_an_error_even_with_partial_output():
    body = json.dumps(
        {
            "object": "response",
            "status": "failed",
            "error": {"code": "server_error", "message": "upstream broke"},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "partial"}],
                }
            ],
        }
    ).encode()
    seen: list[dict] = []
    async with _stream_client(body, api="responses") as c:
        c._dump = seen.append
        with pytest.raises(RequestError, match="upstream broke"):
            await c.chat("m", [{"role": "user", "content": "hi"}])
    # The HTTP-200 failure envelope is still captured for diagnosis.
    assert seen and seen[0]["response"]["body"]["status"] == "failed"


async def test_responses_stream_failed_is_an_error_even_with_partial_output():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        b'data: {"type":"response.failed","response":{"status":"failed",'
        b'"error":{"code":"server_error","message":"upstream broke"},"output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        with pytest.raises(RequestError, match="upstream broke"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_plain_refusal_is_visible_content():
    body = json.dumps(
        {
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "I cannot answer."}],
                }
            ],
        }
    ).encode()
    async with _stream_client(body, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}])
    assert res.content == "I cannot answer."
    assert not res.streamed


async def test_responses_stream_refusal_is_visible_content():
    chunks = (
        b'data: {"type":"response.refusal.delta","delta":"I cannot answer."}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "I cannot answer."
    assert res.streamed


async def test_responses_stream_error_uses_top_level_message():
    # The Responses error-event schema has message/code/param at the top
    # level, not nested under an `error` object.
    chunk = (
        b'data: {"type":"error","message":"upstream failed","code":"server_error","param":null}\n\n'
    )
    async with _stream_client(chunk, api="responses") as c:
        with pytest.raises(RequestError, match="upstream failed"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_wire_shape():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "pong"}],
                    }
                ],
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "input_tokens_details": {"cached_tokens": 1},
                },
            },
        )

    client = LLMClient(
        "http://stub/v1", "tok", api="responses", http_transport=httpx.MockTransport(handler)
    )
    async with client:
        res = await client.chat(
            "m",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            max_tokens=8,
        )
    assert res.content == "pong"
    assert res.usage is not None and res.usage.cached_tokens == 1
    assert seen["url"] == "http://stub/v1/responses"
    assert seen["body"]["instructions"] == "sys"
    assert seen["body"]["input"] == [{"role": "user", "content": "hi"}]
    assert seen["body"]["max_output_tokens"] == 8
    assert seen["body"]["store"] is False


async def test_responses_tool_continuation_shape():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = LLMClient(
        "http://stub/v1", "tok", api="responses", http_transport=httpx.MockTransport(handler)
    )
    async with client:
        await client.chat(
            "m",
            [
                {"role": "user", "content": "read it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"a"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            ],
            max_tokens=8,
        )
    items = seen["body"]["input"]
    assert items[1] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": '{"path":"a"}',
    }
    assert items[2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "file body",
    }


async def test_models_list(mock_server):
    # GET {base_url}/models → the mock's advertised model IDs, in order.
    async with LLMClient(mock_server.base_url, "tok") as c:
        names = await c.models()
    assert names == MockOpenAIServer.DEFAULT_MODELS


async def test_reasoning_effort_maps_to_each_wire_dialect(mock_server):
    # One CLI spelling, three native shapes: chat keeps `reasoning_effort`,
    # Responses nests it as reasoning.effort, Anthropic as
    # output_config.effort — and the raw field must not leak into the
    # translated dialects (both reject unknown top-level fields).
    cases = [
        ("openai", "reasoning_effort", "high"),
        ("anthropic", "output_config", {"effort": "high"}),
        ("responses", "reasoning", {"effort": "high"}),
    ]
    for api, key, expected in cases:
        dumps: list[dict] = []
        async with LLMClient(mock_server.base_url, "tok", api=api, dump_exchange=dumps.append) as c:
            res = await c.chat(
                "m",
                [{"role": "user", "content": "Reply with the single word: pong."}],
                max_tokens=8,
                reasoning_effort="high",
            )
        assert "pong" in res.content
        body = dumps[0]["request"]["body"]
        assert body[key] == expected, (api, body)
        if api != "openai":
            assert "reasoning_effort" not in body, (api, body)


async def test_reasoning_effort_extra_body_wins(mock_server):
    # --extra-body is the escape hatch and still overrides any dedicated
    # flag, exactly like max_tokens/temperature.
    dumps: list[dict] = []
    async with LLMClient(mock_server.base_url, "tok", dump_exchange=dumps.append) as c:
        await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            max_tokens=8,
            reasoning_effort="high",
            extra_body={"reasoning_effort": "low"},
        )
    assert dumps[0]["request"]["body"]["reasoning_effort"] == "low"


async def test_responses_native_extra_body_overrides_derived_fields(mock_server):
    dumps: list[dict] = []
    async with LLMClient(
        mock_server.base_url, "tok", api="responses", dump_exchange=dumps.append
    ) as c:
        await c.chat(
            "m",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            max_tokens=64,
            reasoning_effort="high",
            extra_body={
                "input": "Reply with the single word: pong.",
                "max_output_tokens": 16,
                "instructions": "custom",
                "reasoning": {"effort": "low", "summary": "auto"},
            },
        )
    body = dumps[0]["request"]["body"]
    assert body["input"] == "Reply with the single word: pong."
    assert body["max_output_tokens"] == 16
    assert body["instructions"] == "custom"
    assert body["reasoning"] == {"effort": "low", "summary": "auto"}


async def test_anthropic_native_extra_body_overrides_derived_fields(mock_server):
    dumps: list[dict] = []
    async with LLMClient(
        mock_server.base_url, "tok", api="anthropic", dump_exchange=dumps.append
    ) as c:
        await c.chat(
            "m",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            reasoning_effort="high",
            extra_body={
                "system": "custom",
                "output_config": {"effort": "low", "custom": 1},
            },
        )
    body = dumps[0]["request"]["body"]
    assert body["system"] == "custom"
    assert body["output_config"] == {"effort": "low", "custom": 1}


async def test_openai_extra_body_stream_options_wins(mock_server):
    dumps: list[dict] = []
    async with LLMClient(mock_server.base_url, "tok", dump_exchange=dumps.append) as c:
        await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"stream_options": {"include_usage": False, "custom": 1}},
        )
    assert dumps[0]["request"]["body"]["stream_options"] == {
        "include_usage": False,
        "custom": 1,
    }


async def test_models_list_error():
    # Unreachable endpoint → RequestError, like any other failed request.
    async with LLMClient("http://127.0.0.1:1/v1", timeout=1.0) as c:
        with pytest.raises(RequestError):
            await c.models()


def _listing_client(
    models: Any, info: Any, *, info_status: int = 200
) -> tuple[LLMClient, list[httpx.Request]]:
    """Client whose `/models` and `/model/info` answer canned bodies.

    `info` is JSON-encoded, or sent raw when it is bytes (a malformed body).
    Every request is kept, in order, in the returned list.
    """
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models)
        if isinstance(info, bytes):
            return httpx.Response(info_status, content=info)
        return httpx.Response(info_status, json=info)

    return LLMClient("http://stub/v1", "tok", http_transport=httpx.MockTransport(handler)), seen


async def test_models_info(mock_server):
    # GET /models, then GET /model/info: each advertised entry as sent, with
    # the record naming it attached under `info`.
    async with LLMClient(mock_server.base_url) as c:
        joined = await c.models_info()
    assert [m["id"] for m in joined] == MockOpenAIServer.DEFAULT_MODELS
    assert [m["info"] for m in joined] == [[record] for record in MockOpenAIServer().model_info]


async def test_models_info_joins_every_alias_and_drops_nothing():
    a_one = {"model_name": "a", "litellm_params": {"model": "upstream/a"}}
    a_two = {"model_name": "a", "litellm_params": {"model": "upstream/a", "rpm": 9}}
    by_key = {"model_name": "alias-b", "model_info": {"key": "b"}}  # via model_info.key
    by_params = {
        "model_name": "alias-c",
        "litellm_params": {"model": "c"},
    }  # via litellm_params.model
    both = {"model_name": "b", "litellm_params": {"model": "c"}}  # names two listed models
    ghost = {"model_name": "ghost", "model_info": {"mode": "embedding"}}  # names none
    nameless = {"model_info": {"mode": "audio"}}  # has no name at all
    info = [a_one, ghost, by_key, by_params, nameless, a_two, both]
    client, seen = _listing_client(
        {"data": [{"id": "a", "owned_by": "x"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]},
        {"data": info},
    )
    async with client as c:
        joined = await c.models_info()
    assert joined == [
        {"id": "a", "owned_by": "x", "info": [a_one, a_two]},  # two deployments, one name
        {"id": "b", "info": [by_key, both]},
        {"id": "c", "info": [by_params, both]},
        {"id": "d", "info": []},  # nothing names it: still listed, without records
        {"info": [ghost]},  # appended in server order…
        {"info": [nameless]},
    ]
    # Two authenticated GETs, /models first — one client, one connection pool.
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/v1/models"),
        ("GET", "/v1/model/info"),
    ]
    assert all(r.headers["authorization"] == "Bearer tok" for r in seen)


async def test_models_info_records_both_exchanges():
    dumps: list[dict] = []
    client, _ = _listing_client({"data": [{"id": "a"}]}, {"data": [{"model_name": "a"}]})
    client._dump = dumps.append
    async with client as c:
        await c.models_info()
    assert [d["kind"] for d in dumps] == ["models", "model.info"]
    assert all(d["request"]["method"] == "GET" for d in dumps)
    assert dumps[1]["response"]["body"] == {"data": [{"model_name": "a"}]}


@pytest.mark.parametrize(
    "bad",
    [b"not json", b"[]", b'{"data": {}}', b'{"data": ["x"]}', b'{"data": [null]}'],
)
async def test_models_info_malformed_info_is_a_request_error(bad):
    # /model/info answers the same {"data": [...]} envelope as /models; a
    # body that doesn't is a failed request, never an empty listing.
    dumps: list[dict] = []
    client, _ = _listing_client({"data": [{"id": "a"}]}, bad)
    client._dump = dumps.append
    async with client as c:
        with pytest.raises(RequestError, match="invalid /model/info response"):
            await c.models_info()
    assert len(dumps) == 2  # the /models exchange, then the invalid one
    assert dumps[1]["note"].startswith("invalid response: ")


async def test_models_info_http_error_is_a_request_error():
    # A server without /model/info answers 404 there: reported as the failed
    # request it is.
    client, _ = _listing_client(
        {"data": [{"id": "a"}]}, {"error": {"message": "not found"}}, info_status=404
    )
    async with client as c:
        with pytest.raises(RequestError, match="HTTP 404"):
            await c.models_info()


async def test_models_info_keeps_a_server_info_field():
    # The records go under `info` — unless the server's own /models entry
    # already has a field of that name: it stays as sent, and the records
    # move to `llmping_info`.
    client, _ = _listing_client(
        {"data": [{"id": "a", "info": {"server": "field"}}]}, {"data": [{"model_name": "a"}]}
    )
    async with client as c:
        joined = await c.models_info()
    assert joined == [
        {"id": "a", "info": {"server": "field"}, "llmping_info": [{"model_name": "a"}]}
    ]


async def test_models_info_refuses_to_overwrite_server_fields():
    # Both names taken: refuse rather than drop what the server sent.
    client, _ = _listing_client(
        {"data": [{"id": "a", "info": 1, "llmping_info": 2}]}, {"data": [{"model_name": "a"}]}
    )
    async with client as c:
        with pytest.raises(RequestError, match="cannot attach /model/info records"):
            await c.models_info()


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_connection_error(api):
    async with LLMClient("http://127.0.0.1:1/v1", timeout=1.0, api=api) as c:
        with pytest.raises(RequestError):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


# --- Responses status, reconciliation, overrides, and schema contracts -------


@pytest.mark.parametrize("status", ["queued", "in_progress", "cancelled"])
async def test_responses_plain_noncompleted_status_is_an_error(status):
    body = json.dumps({"object": "response", "status": status, "output": []}).encode()
    async with _stream_client(body, api="responses") as c:
        with pytest.raises(RequestError, match="status not completed"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_responses_completed_event_with_incomplete_status_is_an_error():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"incomplete",'
        b'"incomplete_details":{"reason":"max_output_tokens"},"output":[]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        with pytest.raises(RequestError, match="max_output_tokens"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_failed_event_with_completed_status_is_an_error():
    chunk = b'data: {"type":"response.failed","response":{"status":"completed","output":[]}}\n\n'
    async with _stream_client(chunk, api="responses") as c:
        with pytest.raises(RequestError, match="event/status mismatch"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_terminal_reconciles_partial_text():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"po"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"message","role":"assistant",'
        b'"content":[{"type":"output_text","text":"pong"}]}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"


async def test_responses_terminal_reconciles_partial_reasoning():
    chunks = (
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"think"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"reasoning","summary":['
        b'{"type":"summary_text","text":"thinking"}]}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == "thinking"


async def test_responses_terminal_reconciles_parallel_tool_calls():
    chunks = (
        b'data: {"type":"response.output_item.done","output_index":0,'
        b'"item":{"type":"function_call","call_id":"a","name":"alpha","arguments":"{}"}}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"function_call","call_id":"a","name":"alpha","arguments":"{}"},'
        b'{"type":"function_call","call_id":"b","name":"beta","arguments":"{}"}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert [call.name for call in res.tool_calls] == ["alpha", "beta"]


async def test_responses_native_tools_and_tool_choice_pass_through(mock_server):
    tools = [
        {
            "type": "function",
            "name": "native_tool",
            "description": "native",
            "parameters": {"type": "object"},
            "strict": True,
        }
    ]
    choice = {"type": "function", "name": "native_tool"}
    dumps: list[dict] = []
    async with LLMClient(
        mock_server.base_url, "tok", api="responses", dump_exchange=dumps.append
    ) as c:
        await c.chat(
            "m",
            [{"role": "user", "content": "hi"}],
            extra_body={"tools": tools, "tool_choice": choice},
        )
    body = dumps[0]["request"]["body"]
    assert body["tools"] == tools
    assert body["tool_choice"] == choice


async def test_anthropic_native_tools_and_tool_choice_pass_through(mock_server):
    tools = [{"name": "native_tool", "description": "native", "input_schema": {"type": "object"}}]
    choice = {"type": "tool", "name": "native_tool"}
    dumps: list[dict] = []
    async with LLMClient(
        mock_server.base_url, "tok", api="anthropic", dump_exchange=dumps.append
    ) as c:
        await c.chat(
            "m",
            [{"role": "user", "content": "hi"}],
            extra_body={"tools": tools, "tool_choice": choice},
        )
    body = dumps[0]["request"]["body"]
    assert body["tools"] == tools
    assert body["tool_choice"] == choice


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
async def test_n_greater_than_one_is_rejected_before_any_request(api):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("n>1 must not reach the HTTP transport")

    async with LLMClient(
        "http://stub/v1", api=api, http_transport=httpx.MockTransport(handler)
    ) as c:
        with pytest.raises(RequestError, match="n must be 1"):
            await c.chat("m", [{"role": "user", "content": "hi"}], extra_body={"n": 2})


async def test_openai_stream_multiple_choices_are_rejected_after_recording():
    chunks = (
        b'data: {"choices":[{"index":0,"delta":{"content":"A"}},'
        b'{"index":1,"delta":{"content":"B"}}]}\n\n',
        b"data: [DONE]\n\n",
    )
    dumps: list[dict] = []
    async with _stream_client(*chunks) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="multiple choices"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1


async def test_openai_plain_multiple_choices_are_rejected_after_recording():
    body = json.dumps(
        {
            "choices": [
                {"index": 0, "message": {"content": "A"}},
                {"index": 1, "message": {"content": "B"}},
            ]
        }
    ).encode()
    dumps: list[dict] = []
    async with _stream_client(body) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="multiple choices"):
            await c.chat("m", [{"role": "user", "content": "hi"}])
    assert len(dumps) == 1


@pytest.mark.parametrize("bad_data", [{"unexpected": True}, [{"id": 1}]])
async def test_models_nested_schema_is_a_request_error(bad_data):
    body = json.dumps({"data": bad_data}).encode()
    dumps: list[dict] = []
    async with _stream_client(body) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="invalid /models response"):
            await c.models()
    assert len(dumps) == 1
    assert "invalid response" in dumps[0]["note"]


async def test_openai_plain_nested_schema_is_a_request_error():
    async with _stream_client(b'{"choices":[null]}') as c:
        with pytest.raises(RequestError, match="invalid chat response"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_anthropic_plain_nested_schema_is_a_request_error():
    async with _stream_client(b'{"content":{"unexpected":true}}', api="anthropic") as c:
        with pytest.raises(RequestError, match="content must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_responses_plain_nested_schema_is_a_request_error():
    body = b'{"status":"completed","output":{"unexpected":true}}'
    async with _stream_client(body, api="responses") as c:
        with pytest.raises(RequestError, match="output must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    ("api", "chunk"),
    [
        ("openai", b'data: {"choices":[null]}\n\n'),
        (
            "anthropic",
            b'data: {"type":"content_block_start","index":0,"content_block":[]}\n\n',
        ),
        (
            "responses",
            b'data: {"type":"response.output_item.added","output_index":0,"item":[]}\n\n',
        ),
    ],
)
async def test_stream_nested_schema_is_recorded_request_error(api, chunk):
    dumps: list[dict] = []
    async with _stream_client(chunk, api=api) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="invalid stream event"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1
    assert dumps[0]["note"].startswith("invalid stream event:")


async def test_terminal_placeholder_message_preserves_streamed_text():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"pong"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"message","role":"assistant","content":[]}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"


async def test_terminal_placeholder_reasoning_preserves_streamed_reasoning():
    chunks = (
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"thinking"}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"reasoning","summary":[]}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.reasoning_content == "thinking"


async def test_terminal_placeholder_tool_preserves_streamed_tool_calls():
    chunks = (
        b'data: {"type":"response.output_item.done","output_index":0,'
        b'"item":{"type":"function_call","call_id":"a","name":"alpha","arguments":"{}"}}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"function_call","id":"","call_id":"",'
        b'"name":"","arguments":""}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert [call.name for call in res.tool_calls] == ["alpha"]


@pytest.mark.parametrize(
    "choices",
    [
        [{"delta": {"content": "A"}}, {"delta": {"content": "B"}}],
        [
            {"index": 0, "delta": {"content": "A"}},
            {"index": 0, "delta": {"content": "B"}},
        ],
    ],
)
async def test_openai_stream_missing_or_duplicate_indexes_are_rejected(choices):
    chunks = (
        f"data: {json.dumps({'choices': choices})}\n\n".encode(),
        b"data: [DONE]\n\n",
    )
    async with _stream_client(*chunks) as c:
        with pytest.raises(RequestError, match="multiple choices"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


@pytest.mark.parametrize(
    ("api", "expected"), [("openai", True), ("anthropic", False), ("responses", False)]
)
async def test_n_one_is_only_sent_to_openai(mock_server, api, expected):
    dumps: list[dict] = []
    async with LLMClient(mock_server.base_url, "tok", api=api, dump_exchange=dumps.append) as c:
        await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            extra_body={"n": 1},
        )
    assert ("n" in dumps[0]["request"]["body"]) is expected


async def test_openai_stream_falsy_choices_schema_is_an_error():
    chunks = (b'data: {"choices":{}}\n\n', b"data: [DONE]\n\n")
    async with _stream_client(*chunks) as c:
        with pytest.raises(RequestError, match="choices must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_responses_plain_falsy_output_schema_is_an_error():
    async with _stream_client(b'{"status":"completed","output":{}}', api="responses") as c:
        with pytest.raises(RequestError, match="output must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_responses_terminal_falsy_output_schema_is_an_error():
    chunk = b'data: {"type":"response.completed","response":{"status":"completed","output":{}}}\n\n'
    async with _stream_client(chunk, api="responses") as c:
        with pytest.raises(RequestError, match="output must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_anthropic_plain_falsy_content_schema_is_an_error():
    async with _stream_client(b'{"content":{}}', api="anthropic") as c:
        with pytest.raises(RequestError, match="content must be a list"):
            await c.chat("m", [{"role": "user", "content": "hi"}])


async def test_openai_stream_non_string_tool_argument_is_recorded_error():
    chunk = (
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
        b'{"index":0,"id":"a","function":{"name":"f","arguments":{"x":1}}}]},'
        b'"finish_reason":"tool_calls"}]}\n\n'
    )
    dumps: list[dict] = []
    async with _stream_client(chunk) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="arguments must be a string"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1
    assert dumps[0]["note"].startswith("invalid stream event:")


async def test_openai_stream_mixed_tool_index_is_recorded_error():
    chunks = (
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
        b'{"index":0,"function":{"name":"f","arguments":"{}"}}]}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
        b'{"index":"1","function":{"name":"f","arguments":"{}"}}]}}]}\n\n',
    )
    dumps: list[dict] = []
    async with _stream_client(*chunks) as c:
        c._dump = dumps.append
        with pytest.raises(RequestError, match="index must be an integer"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert len(dumps) == 1
    assert dumps[0]["note"].startswith("invalid stream event:")


async def test_terminal_tool_placeholder_preserves_arguments_and_parallel_calls():
    chunks = (
        b'data: {"type":"response.output_item.done","output_index":0,'
        b'"item":{"type":"function_call","call_id":"a","name":"alpha",'
        b'"arguments":"{\\"x\\":1}"}}\n\n',
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"function_call","call_id":"a","name":"alpha","arguments":""},'
        b'{"type":"function_call","call_id":"b","name":"beta","arguments":"{}"}]}}\n\n',
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert [(call.name, call.arguments) for call in res.tool_calls] == [
        ("alpha", '{"x":1}'),
        ("beta", "{}"),
    ]


@pytest.mark.parametrize(
    "placeholder",
    [
        {"call_id": "a", "name": "alpha"},
        {"call_id": "a", "name": "alpha", "arguments": None},
    ],
)
async def test_terminal_missing_tool_arguments_preserve_streamed_arguments(placeholder):
    chunks = (
        b'data: {"type":"response.output_item.done","output_index":0,'
        b'"item":{"type":"function_call","call_id":"a","name":"alpha",'
        b'"arguments":"{\\"x\\":1}"}}\n\n',
        (
            'data: {"type":"response.completed","response":{"status":"completed","output":'
            + json.dumps([placeholder])
            + "}}\n\n"
        ).encode(),
    )
    async with _stream_client(*chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert [(call.name, call.arguments) for call in res.tool_calls] == [("alpha", '{"x":1}')]


async def test_openai_stream_null_then_numeric_choice_index_is_rejected():
    chunks = (
        b'data: {"choices":[{"index":null,"delta":{"content":"A"}}]}\n\n',
        b'data: {"choices":[{"index":1,"delta":{"content":"B"}}]}\n\n',
        b"data: [DONE]\n\n",
    )
    async with _stream_client(*chunks) as c:
        with pytest.raises(RequestError, match="multiple choices"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


# --- fingerprint fields (llmping.fingerprint) ---------------------------------
#
# Every reply carries the fingerprint fields the server sent: the top-level
# response members and the response headers named in llmping.fingerprint.
# The mock sends `system_fingerprint` on chat replies (OpenAI's shape) and a
# LiteLLM-style `llm_provider-x-litellm-model-api-base` header on every POST
# answer; canned bodies cover the member on the other two dialects.

_FP_MEMBER = MockOpenAIServer.SYSTEM_FINGERPRINT
_FP_HEADER = "llm_provider-x-litellm-model-api-base"
_FP_BASE = MockOpenAIServer.MODEL_API_BASE


@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [True, False])
async def test_fingerprint_from_mock_server(mock_server, api, stream):
    # The header is on every POST answer of every dialect; the chat dialect
    # also carries the `system_fingerprint` member — on the plain body and
    # on the streamed chunks alike.
    expected = {_FP_HEADER: _FP_BASE}
    if api == "openai":
        expected = {"system_fingerprint": _FP_MEMBER, **expected}
    async with LLMClient(mock_server.base_url, "tok", api=api) as c:
        res = await c.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=stream,
        )
    assert res.content == "pong"
    assert res.fingerprint == expected


async def test_openai_stream_fingerprint_takes_the_first_real_chunk_value():
    # OpenAI repeats system_fingerprint on every chunk, and a server that
    # has none (vLLM) sends the member as null: a null is skipped, and the
    # first real value is the reply's.
    chunks = _sse(
        {**_chat_chunk({"content": "po"}), "system_fingerprint": None},
        {**_chat_chunk({"content": "ng"}, "stop"), "system_fingerprint": "fp_first"},
        {"choices": [], "usage": {}, "system_fingerprint": "fp_later"},
        "[DONE]",
    )
    async with _stream_client(chunks) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.fingerprint == {"system_fingerprint": "fp_first"}


async def test_openai_plain_fingerprint_reads_body_member_and_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={_FP_HEADER: _FP_BASE},
            json={
                "system_fingerprint": "fp_abc",
                "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
            },
        )

    async with LLMClient("http://stub/v1", http_transport=httpx.MockTransport(handler)) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}])
    assert res.fingerprint == {"system_fingerprint": "fp_abc", _FP_HEADER: _FP_BASE}


async def test_responses_fingerprint_comes_from_the_terminal_envelope():
    # Plain: the response object. Stream: the terminal event carries the
    # whole response object, which is the reply's — not an earlier
    # lifecycle event's partial one.
    body = json.dumps(
        {"object": "response", "status": "completed", "system_fingerprint": "fp_resp", "output": []}
    ).encode()
    async with _stream_client(body, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}])
    assert res.fingerprint == {"system_fingerprint": "fp_resp"}

    chunks = _sse(
        {
            "type": "response.created",
            "response": {"status": "in_progress", "system_fingerprint": "fp_created", "output": []},
        },
        {
            "type": "response.completed",
            "response": {"status": "completed", "system_fingerprint": "fp_done", "output": []},
        },
    )
    async with _stream_client(chunks, api="responses") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.fingerprint == {"system_fingerprint": "fp_done"}


async def test_anthropic_fingerprint_comes_from_the_message_object():
    # Plain: the message body. Stream: the `message_start` event's message.
    body = json.dumps(
        {
            "content": [{"type": "text", "text": "pong"}],
            "stop_reason": "end_turn",
            "system_fingerprint": "fp_msg",
        }
    ).encode()
    async with _stream_client(body, api="anthropic") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}])
    assert res.fingerprint == {"system_fingerprint": "fp_msg"}

    chunks = _sse(
        {"type": "message_start", "message": {"content": [], "system_fingerprint": "fp_msg"}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "pong"},
        },
        {"type": "message_stop"},
    )
    async with _stream_client(chunks, api="anthropic") as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.fingerprint == {"system_fingerprint": "fp_msg"}


async def test_fingerprint_is_empty_when_the_server_sends_none():
    # A server that sends no fingerprint field is still a healthy server.
    chunk = _sse(_chat_chunk({"content": "pong"}, "stop"), "[DONE]")
    async with _stream_client(chunk) as c:
        res = await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert res.content == "pong"
    assert res.fingerprint == {}
