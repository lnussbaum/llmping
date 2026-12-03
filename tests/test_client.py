"""Client tests against the real mock server (ground-truth timing)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llmping.client import LLMClient, RequestError
from llmping.scenario import READ_FILE_TOOL
from tests.mockserver import MockOpenAIServer


class _CannedStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes, delay: float = 0.0):
        self._chunks = chunks
        self._delay = delay

    async def __aiter__(self):
        for chunk in self._chunks:
            if self._delay:
                await asyncio.sleep(self._delay)
            yield chunk


def _stream_client(
    *chunks: bytes, status: int = 200, delay: float = 0.0, timeout: float = 60.0
) -> LLMClient:
    """Client wired to a canned SSE body — lets a test cut the stream short."""
    client = LLMClient("http://stub/v1", timeout=timeout)
    client._client = httpx.AsyncClient(
        base_url="http://stub/v1",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                status,
                stream=_CannedStream(*chunks, delay=delay),
                headers={"content-type": "text/event-stream"},
            )
        ),
    )
    return client


async def test_chat_non_stream(mock_server):
    async with LLMClient(mock_server.base_url, "tok") as c:
        res = await c.chat("m", [{"role": "user", "content": "Reply with the single word: pong."}])
        assert "pong" in res.content
        assert res.e2e_ms is not None and res.e2e_ms > 0
        assert res.ttft_ms is None  # no first token without streaming
        assert res.usage_source == "server"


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


async def test_stream_malformed_frame_is_a_loss():
    async with _stream_client(b"data: not json\n\n", b"data: [DONE]\n\n") as c:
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


async def test_timeout_is_a_total_deadline():
    # Each gap stays below the per-read timeout, but the two chunks together
    # exceed the total deadline: a trickle must not keep the request alive.
    chunk = b'data: {"choices":[]}\n\n'
    async with _stream_client(chunk, chunk, delay=0.1, timeout=0.15) as c:
        with pytest.raises(RequestError, match="timeout after"):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)


async def test_request_timeout_is_a_total_deadline():
    # The non-streaming path (--list-models) gets the same total deadline.
    async with _stream_client(b"{}", delay=0.3, timeout=0.05) as c:
        with pytest.raises(RequestError, match="timeout after"):
            await c.models()


async def test_error_body_is_bounded():
    async with _stream_client(b"x" * 10_000, status=400) as c:
        with pytest.raises(RequestError) as exc_info:
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
    assert "HTTP 400" in str(exc_info.value)
    assert len(str(exc_info.value)) < 400  # the 10 kB body was truncated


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


async def test_output_tokens_none_without_usage(mock_server, monkeypatch):
    # A server that sends NO usage block reports no token count — a chunk
    # count is not a token count, and the fallback mislabeled frames as
    # tokens. output_tokens must be None instead.
    async def no_usage(payload):
        return {}

    async with LLMClient(mock_server.base_url, "tok") as c:
        orig = c._chat_stream

        async def strip_usage(payload):
            res = await orig(payload)
            res.usage = None
            res.usage_source = "none"
            return res

        monkeypatch.setattr(c, "_chat_stream", strip_usage)
        res = await c.chat(
            "m", [{"role": "user", "content": "Reply with the single word: pong."}], stream=True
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


async def test_models_list(mock_server):
    # GET {base_url}/models → the mock's advertised model IDs, in order.
    async with LLMClient(mock_server.base_url, "tok") as c:
        names = await c.models()
    assert names == MockOpenAIServer.DEFAULT_MODELS


async def test_models_list_error():
    # Unreachable endpoint → RequestError, like any other failed request.
    async with LLMClient("http://127.0.0.1:1/v1", timeout=1.0) as c:
        with pytest.raises(RequestError):
            await c.models()


async def test_connection_error():
    async with LLMClient("http://127.0.0.1:1/v1", timeout=1.0) as c:
        with pytest.raises(RequestError):
            await c.chat("m", [{"role": "user", "content": "hi"}], stream=True)
