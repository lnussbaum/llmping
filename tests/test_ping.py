"""Ping tests: loss counting, exit semantics, cadence."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from llmping.client import ChatResult, LLMClient, RequestError, ToolCall, Usage
from llmping.config import ConfigError, Target
from llmping.ping import _run_scenario, run_ping
from llmping.scenario import BUGGY_HELLO, FIXED_HELLO, HELLO_PATH, load_scenario
from tests.mockserver import MockOpenAIServer


def _cfg(model: str = "m", scenario: str = "pingpong") -> list[Target]:
    return [Target(model=model, scenario=scenario)]


async def test_extra_body_stream_false_takes_plain_path(mock_server):
    # `--extra-body '{"stream": false}'` is a legitimate override; the
    # client must follow the *payload* (plain JSON) rather than parse a
    # non-SSE body as SSE — which reported a healthy server as an
    # empty-reply loss.
    async with LLMClient(mock_server.base_url) as client:
        res = await client.chat(
            "m",
            [{"role": "user", "content": "Reply with the single word: pong."}],
            stream=True,
            extra_body={"stream": False},
        )
    assert res.content == "pong"
    assert res.streamed is False
    assert res.usage_source == "server"  # plain path parses the usage block


async def test_extra_body_stream_false_end_to_end(mock_server):
    # and through run_ping: the round is ok, not an empty-response loss
    from llmping.ping import run_ping

    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(
            client,
            [Target(model="m", extra_body={"stream": False})],
            count=1,
            interval=0,
        )
    assert stats[0].ok, stats[0].samples[0].error
    assert stats[0].samples[0].chars == 4  # "pong"


async def test_ping_all_ok(mock_server):
    cfg = _cfg()
    async with LLMClient(mock_server.base_url) as client:
        stats, interrupted = await run_ping(client, cfg, count=2, interval=0)
    assert not interrupted
    st = stats[0].stats()
    assert st["sent"] == 2
    assert st["replies"] == 2
    assert st["loss_pct"] == 0.0
    assert st["e2e"]["min"] is not None


async def test_ping_probe_max_tokens_default_4096(mock_server, monkeypatch):
    # The probe's max_tokens is a cap, not a spend — 4096 default gives
    # thinking models headroom to answer (they'd burn a tiny budget on
    # reasoning and emit nothing).
    cfg = _cfg()
    captured: list[int] = []
    async with LLMClient(mock_server.base_url) as client:
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            captured.append(kw.get("max_tokens"))
            return await orig(model, messages, **kw)

        monkeypatch.setattr(client, "chat", chat_wrapper)
        await run_ping(client, cfg, count=1, interval=0)
    assert captured == [4096]


async def test_ping_pingpong_is_a_real_scenario():
    # The plain probe is the default scenario: a registry entry with no
    # tools, and load_scenario resolves it like any other.
    sc = load_scenario("pingpong")
    assert sc.name == "pingpong"
    assert sc.tools == ()
    assert sc.required_tool is None
    assert sc.user_prompt == "Reply with the single word: pong."
    assert sc.turn_max_tokens == 4096
    assert sc.answer_checks == ()  # any non-empty reply counts


async def test_ping_scenario_tools_without_required_tool_rejected():
    # A scenario with tools must name one as required_tool — the round's
    # gate (the model must actually call it; nothing is forced at the API level).
    from llmping.scenario import READ_FILE_TOOL, Scenario, ScenarioError

    with pytest.raises(ScenarioError, match="required_tool"):
        Scenario(
            name="bad",
            description="",
            system_prompt="",
            user_prompt="",
            tools=(READ_FILE_TOOL,),
            required_tool=None,
        )
    # and required_tool must be one of the scenario's own tools
    with pytest.raises(ScenarioError, match="not one of its tools"):
        replace(load_scenario("agentic-basic"), required_tool="compile")


async def test_ping_loss_detected(mock_server_failing):
    cfg = _cfg(model="fail-model")
    async with LLMClient(mock_server_failing.base_url, timeout=5) as client:
        stats, interrupted = await run_ping(client, cfg, count=2, interval=0)
    assert not interrupted
    st = stats[0].stats()
    assert st["sent"] == 2
    assert st["replies"] == 0
    assert st["loss_pct"] == 100.0
    assert not stats[0].ok  # any loss ⇒ exit 1 in the CLI


async def test_ping_chat_round_ttft_measured(mock_server):
    cfg = _cfg()
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    ttfts = stats[0].ttfts()
    assert len(ttfts) == 1
    assert 0 < ttfts[0] < 1000


async def test_ping_round_reports_chars(mock_server):
    cfg = _cfg()
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok
    assert sample.chars is not None
    assert sample.chars > 0  # mock replies "pong"
    assert stats[0].stats()["chars"] == sample.chars


async def test_ping_round_chars_includes_reasoning(mock_server, monkeypatch):
    # Real reasoning servers emit only reasoning_content (no `content`), as
    # seen on the qwen target; chars must count it so the length isn't 0.
    # The registry is built at import time, so patch the entry, not the constant.
    from dataclasses import replace

    from llmping.scenario import SCENARIOS

    monkeypatch.setitem(
        SCENARIOS,
        "pingpong",
        replace(
            load_scenario("pingpong"),
            user_prompt="How many apples do I have left after giving 2 of 3?",
        ),
    )
    cfg = _cfg()
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    reasoning = "Let me reason: you start with 3 and give away 2, leaving 1."
    assert stats[0].samples[0].chars == len("1") + len(reasoning)


async def test_ping_empty_response_is_loss(mock_server_empty):
    # A 200 stream that produced no text at all (content AND reasoning empty —
    # the qwen thinking-starved `tokens=8 chars=0 ttft=None` signature) is a
    # loss, not a reply.
    cfg = _cfg(model="empty-model")
    async with LLMClient(mock_server_empty.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok is False
    assert sample.chars == 0
    assert sample.turns == 1
    assert sample.ttft_ms is None
    assert sample.error == "empty response (0 chars)"
    assert stats[0].stats()["loss_pct"] == 100.0
    # e2e/ttft stats exclude the lost sample
    assert stats[0].stats()["e2e"]["avg"] is None


def _agentic_cfg() -> list[Target]:
    return _cfg(scenario="agentic-basic")


async def test_ping_agentic_basic_session(mock_server, monkeypatch):
    # Mini agentic session: model must call read_file (mock emits TWO
    # parallel calls — fib.py + README.md), mocked exec returns both file
    # contents, model answers on turn 2.
    cfg = _agentic_cfg()
    async with LLMClient(mock_server.base_url) as client:
        sent: list[list[dict]] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(messages)
            return await orig(model, messages, **kw)

        monkeypatch.setattr(client, "chat", chat_wrapper)
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2  # tool turn + final answer
    assert sample.ttft_ms is not None
    assert sample.chars is not None and sample.chars > 0
    assert sample.output_tokens is not None and sample.output_tokens > 0
    # regression: the turn-2 request must hand back BOTH parallel tool
    # results (the gemma-4-31b case that left the model waiting on the
    # missing file and answered nothing).
    turn2 = sent[-1]
    tool_msgs = [m for m in turn2 if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    blob = json.dumps(turn2)
    assert "src/fib.py" in blob and "README.md" in blob


async def test_ping_tool_choice_is_auto_never_named(mock_server, monkeypatch):
    # Never a named tool_choice: thinking-mode servers (deepseek-v4.1-flash-1017)
    # reject one with HTTP 400 — the report that made ping drop forcing
    # entirely. Tool scenarios send "auto" on every turn; the tool-less
    # probe sends neither tools nor tool_choice (a tool_choice without
    # tools is itself invalid).
    async with LLMClient(mock_server.base_url) as client:
        sent: list[tuple[object, object]] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append((kw.get("tools"), kw.get("tool_choice")))
            return await orig(model, messages, **kw)

        monkeypatch.setattr(client, "chat", chat_wrapper)
        stats, _ = await run_ping(client, _cfg(scenario="agentic-basic"), count=1, interval=0)
        await run_ping(client, _cfg(), count=1, interval=0)  # the plain probe
    assert stats[0].ok, stats[0].samples[0].error
    assert len(sent) == 3  # two tool-session turns + one probe turn
    for tools, choice in sent[:2]:
        assert tools  # tools advertised...
        assert choice == "auto"  # ...with auto choice, never a named dict
    assert sent[2] == (None, None)  # the plain probe: no tools, no choice


async def test_ping_agentic_ok_against_thinking_mode_server(mock_server_no_named_tool_choice):
    # The reported bug: deepseek-v4.1-flash-1017 (thinking mode) 400s a
    # named tool_choice, so every round was a transport loss. With "auto"
    # the session runs clean against that server class — the gates, not
    # the forcing, decide the round.
    async with LLMClient(mock_server_no_named_tool_choice.base_url) as client:
        stats, _ = await run_ping(
            client,
            _cfg(model="deepseek-v4.1-flash-1017", scenario="agentic-basic"),
            count=1,
            interval=0,
        )
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2  # tool turn + final answer


async def test_ping_agentic_ok_against_full_thinking_mode_server(mock_server_factory):
    # The real deepseek-v4.1-flash-1017 thinking mode chains BOTH validations:
    # a named tool_choice → 400 (fixed by sending auto), and a continuation
    # that drops the reasoning_content field → 400 (fixed by passing the
    # channel back — the mock streams it EMPTY on tool turns, since the
    # model narrates and calls without thinking). Both presets on one model
    # = the actual server; the session must run clean end to end.
    srv = mock_server_factory(
        no_named_tool_choice_models={"deepseek-v4.1-flash-1017"},
        reasoning_passthrough_models={"deepseek-v4.1-flash-1017"},
    )
    async with LLMClient(srv.base_url) as client:
        stats, _ = await run_ping(
            client,
            _cfg(model="deepseek-v4.1-flash-1017", scenario="agentic-basic"),
            count=1,
            interval=0,
        )
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2  # channel + tool turn → final answer
    assert sample.chars is not None and sample.chars > 0  # the answer's content


async def test_ping_agentic_ok_against_content_chunk_server(
    mock_server_content_chunks, monkeypatch
):
    # The zai-glm-5-4 report: Mistral answers with typed chunks, which the
    # client concatenated onto a string ("can only concatenate str (not
    # "list") to str") — every tool round was a protocol loss. The chunks
    # are parsed, and the trace is handed back as a thinking chunk: the
    # field-style passback is a 422 on this server class, so only parsing
    # the chunks would move the loss to the next turn.
    async with LLMClient(mock_server_content_chunks.base_url) as client:
        sent: list[list[dict]] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(list(messages))  # snapshot: `messages` is mutated between turns
            return await orig(model, messages, **kw)

        monkeypatch.setattr(client, "chat", chat_wrapper)
        stats, _ = await run_ping(
            client, _cfg(model="zai-glm-5-4", scenario="agentic"), count=1, interval=0
        )
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 5  # read → write → compile → run → answer
    assert sample.ttft_ms is not None  # the first thinking text is the first token
    # every continuation hands the turn's trace back as ONE thinking chunk
    # in the assistant content — never as a reasoning_content field
    for request in sent[1:]:
        assistants = [m for m in request if m.get("role") == "assistant"]
        assert len(assistants) == len([m for m in request if m.get("role") == "tool"])
        for assistant in assistants:
            assert "reasoning_content" not in assistant
            assert [chunk["type"] for chunk in assistant["content"]] == ["thinking"]
        assert "reasoning_content" not in json.dumps(request)
    # chars counts the trace of all five turns plus the final answer
    first = next(m for m in sent[1] if m.get("role") == "assistant")
    trace = first["content"][0]["thinking"][0]["text"]
    assert sample.chars == 5 * len(trace) + len("The fixed program prints Hello, world!")


async def test_ping_content_chunk_server_plain_path(mock_server_content_chunks):
    # `--extra-body '{"stream": false}'`: the whole message arrives as one
    # chunk list on the plain path, and its trace is replayed the same way.
    async with LLMClient(mock_server_content_chunks.base_url) as client:
        stats, _ = await run_ping(
            client,
            [Target(model="zai-glm-5-4", scenario="agentic-basic", extra_body={"stream": False})],
            count=1,
            interval=0,
        )
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2
    assert sample.ttft_ms is None  # the plain path has no first-token time


async def test_ping_agentic_multi_turn_single_file_per_turn(mock_server_serial_reader, monkeypatch):
    # qwen scenario: the model reads ONE file per tool turn (fib.py, then
    # README.md) and only answers on turn 3. The loop must carry the
    # session through to the answer.
    cfg = _cfg(model="qwen-serial", scenario="agentic-basic")
    async with LLMClient(mock_server_serial_reader.base_url) as client:
        sent: list[list[dict]] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(list(messages))  # snapshot: `messages` is mutated between turns
            return await orig(model, messages, **kw)

        monkeypatch.setattr(client, "chat", chat_wrapper)
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 3  # read fib.py → read README.md → answer
    assert len(sent) == 3
    # turn-2 request carries ONE tool result (only fib.py); turn-3 carries both
    assert len([m for m in sent[1] if m.get("role") == "tool"]) == 1
    assert len([m for m in sent[2] if m.get("role") == "tool"]) == 2
    blob = json.dumps(sent[2])
    assert "src/fib.py" in blob and "README.md" in blob


async def test_ping_agentic_turn_cap_is_loss(mock_server_serial_reader):
    # A model that keeps calling the tool without ever answering hits the
    # turn cap → loss, not an infinite loop. max_turns=2 cuts the session off
    # right after the second tool turn (README.md still unread → no answer).
    target = Target(model="qwen-serial", scenario="agentic-basic")
    cap_scenario = replace(load_scenario("agentic-basic"), max_turns=2)
    async with LLMClient(mock_server_serial_reader.base_url) as client:
        probe = await _run_scenario(client, target, cap_scenario)
    assert probe["ok"] is False
    assert probe["turns"] == 2  # the cap cut it off before answering
    assert "max_turns=2" in probe["error"]


async def test_ping_agentic_thinking_only_is_loss(mock_server_think_only):
    # qwen-3.8-27b failure mode: the model calls read_file (tool gate ok),
    # then on turn 2 streams ONLY reasoning_content and stops — no visible
    # final answer. Reasoning alone must NOT satisfy the ok gate.
    cfg = _cfg(model="qwen-thinker", scenario="agentic-basic")
    async with LLMClient(mock_server_think_only.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok is False
    assert sample.turns == 2  # tool turn + the empty thinking-only turn
    assert "no final answer" in sample.error
    # reasoning WAS streamed (chars sum it), yet the round is still a loss
    assert sample.chars is not None and sample.chars > 0


async def test_ping_agentic_wrong_answer_is_loss(mock_server_wrong_answer):
    # The model calls read_file and produces non-empty text, but it never
    # mentions the file facts (no fib, no 42) — the scenario's fuzzy answer
    # validation must reject it as a loss, not count it as a reply.
    cfg = _cfg(model="wrong-answer", scenario="agentic-basic")
    async with LLMClient(mock_server_wrong_answer.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok is False
    assert "answer missing" in sample.error
    assert "fib function" in sample.error
    assert "magic constant" in sample.error
    assert stats[0].stats()["loss_pct"] == 100.0


class _ImmediateClient:
    async def chat(self, *args, **kwargs):
        return ChatResult(content="pong", ttft_ms=1.0, e2e_ms=1.0)


async def test_finite_runs_skip_only_the_trailing_sleep(monkeypatch):
    sleeps: list[float] = []

    async def spy(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("llmping.ping.asyncio.sleep", spy)
    client = _ImmediateClient()
    await run_ping(client, _cfg(), count=1, interval=60)
    assert sleeps == []

    await run_ping(client, _cfg(), count=2, interval=60)
    assert len(sleeps) == 1
    assert sleeps[0] > 0  # cadence between rounds is preserved


async def test_ping_count_inf_cancel_returns_partial_stats(mock_server):
    # Ctrl-C under `asyncio.run` (3.11+) arrives as CancelledError on the main
    # task (its SIGINT handler cancels it), not KeyboardInterrupt. run_ping
    # must absorb it and return the partial stats with interrupted=True so the
    # CLI can still print the summary (and the JSON report on stdout)
    # before exit 130.
    import asyncio

    cfg = _cfg()
    async with LLMClient(mock_server.base_url) as client:
        task = asyncio.create_task(run_ping(client, cfg, count=None, interval=0.01))
        # the mock takes ~100 ms per round; let at least one complete
        await asyncio.sleep(0.3)
        task.cancel()
        stats, interrupted = await task  # no CancelledError escapes
        # run_ping acknowledged the cancellation, so the task is not left cancelled.
        assert task.cancelling() == 0
    assert interrupted is True
    assert stats[0].stats()["sent"] >= 1  # partial results survived the cancel


# --- agentic pipeline: read → write → compile → run ---------------------------------


class _ScriptedClient:
    """A stand-in LLMClient that replays scripted ChatResults (tool calls then a
    final answer), so the scenario pipeline gates are testable without a server."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    async def chat(self, model, messages, **kw):  # type: ignore[no-untyped-def]
        self.requests.append(list(messages))  # snapshot: `messages` is mutated between turns
        return self.replies.pop(0)


def _tool_reply(name: str, args: dict) -> ChatResult:
    return ChatResult(
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args))],
        ttft_ms=1.0,
        e2e_ms=1.0,
        streamed=True,
    )


def _thinking_tool_reply(name: str, args: dict, reasoning: str) -> ChatResult:
    # A thinking model's tool-call turn: reasoning_content precedes the call
    # (the deepseek-v4.1-flash-1017 signature).
    return ChatResult(
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args))],
        reasoning_content=reasoning,
        reasoning_channel=True,
        ttft_ms=1.0,
        e2e_ms=1.0,
        streamed=True,
    )


def _channel_tool_reply(name: str, args: dict) -> ChatResult:
    # The thinking-mode marker WITHOUT thinking: the server streamed the
    # reasoning channel empty on the tool turn (deepseek flash,
    # reasoning_tokens: 0) — the field must still be passed back.
    return ChatResult(
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args))],
        reasoning_channel=True,
        ttft_ms=1.0,
        e2e_ms=1.0,
        streamed=True,
    )


def _answer_reply(text: str) -> ChatResult:
    return ChatResult(content=text, ttft_ms=1.0, e2e_ms=1.0, streamed=True)


async def test_ping_agentic_full_pipeline_ok():
    # An honest agent walks the whole read → write → compile → run pipeline,
    # then answers with the program output. Every ping-side gate must pass.
    client = _ScriptedClient(
        [
            _tool_reply("read_source", {"path": HELLO_PATH}),
            _tool_reply("write_source", {"path": HELLO_PATH, "content": FIXED_HELLO}),
            _tool_reply("compile", {"path": HELLO_PATH}),
            _tool_reply("run", {"path": HELLO_PATH}),
            _answer_reply("The fixed program prints Hello, world!"),
        ]
    )
    target = Target(model="m", scenario="agentic")
    probe = await _run_scenario(client, target, load_scenario("agentic"))
    assert probe["ok"] is True, probe["error"]
    assert probe["turns"] == 5  # read → write → compile → run → answer
    # every pipeline step was actually executed by the ping side
    last = client.requests[-1]
    assert len([m for m in last if m.get("role") == "tool"]) == 4


async def test_ping_agentic_skipped_steps_is_loss():
    # The model only reads (and never touches write/compile/run) then answers
    # — agentic requires the whole pipeline; reading alone is not enough.
    # required_tools must reject it.
    client = _ScriptedClient(
        [
            _tool_reply("read_source", {"path": HELLO_PATH}),
            _answer_reply("The fixed program prints Hello, world!"),
        ]
    )
    target = Target(model="m", scenario="agentic")
    probe = await _run_scenario(client, target, load_scenario("agentic"))
    assert probe["ok"] is False
    assert probe["turns"] == 2
    assert probe["error"] == "required tools not used: write_source, compile, run"


async def test_ping_agentic_compile_failure_is_loss():
    # The model "writes" the BUGGY source: the mocked compile rejects it and run
    # refuses to run. The final answer looks right (mentions the output) and
    # answer_checks pass — but required_success (compile must be ok) must still
    # make it a loss. This is what makes the pipeline gate more than cosmetic.
    client = _ScriptedClient(
        [
            _tool_reply("read_source", {"path": HELLO_PATH}),
            _tool_reply("write_source", {"path": HELLO_PATH, "content": BUGGY_HELLO}),
            _tool_reply("compile", {"path": HELLO_PATH}),
            _tool_reply("run", {"path": HELLO_PATH}),
            _answer_reply("The fixed program prints Hello, world!"),
        ]
    )
    target = Target(model="m", scenario="agentic")
    probe = await _run_scenario(client, target, load_scenario("agentic"))
    assert probe["ok"] is False
    assert "compile did not succeed" in probe["error"]
    assert "pritn" in probe["error"]  # surfaced the mocked compiler's error


async def test_ping_continuation_passes_reasoning_back():
    # Thinking-mode wire contract (deepseek-v4.1-flash-1017): the assistant
    # tool_calls message handed back must carry the turn's reasoning_content
    # — dropping it is a 400 ("The `reasoning_content` in the thinking mode
    # must be passed back to the API"). The FIELD's presence is the
    # contract: even a tool turn that didn't think (empty channel,
    # reasoning_tokens: 0) must pass an empty string back. Classic models
    # expose no channel, so the field must stay absent for them.
    target = Target(model="m", scenario="agentic-basic")
    thinking = _ScriptedClient(
        [
            _thinking_tool_reply(
                "read_file", {"path": "src/fib.py"}, "I should read the file first."
            ),
            _answer_reply("src/fib.py defines fib; the magic constant is 42."),
        ]
    )
    probe = await _run_scenario(thinking, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    assistant = [m for m in thinking.requests[1] if m.get("role") == "assistant"][0]
    assert assistant["reasoning_content"] == "I should read the file first."
    assert assistant["tool_calls"]
    # ... a thinking-mode turn that DIDN'T think still must carry the field
    channel_only = _ScriptedClient(
        [
            _channel_tool_reply("read_file", {"path": "src/fib.py"}),
            _answer_reply("src/fib.py defines fib; the magic constant is 42."),
        ]
    )
    probe = await _run_scenario(channel_only, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    assistant = [m for m in channel_only.requests[1] if m.get("role") == "assistant"][0]
    assert assistant["reasoning_content"] == ""
    # ... and a classic (channel-less) turn adds no field at all
    classic = _ScriptedClient(
        [
            _tool_reply("read_file", {"path": "src/fib.py"}),
            _answer_reply("src/fib.py defines fib; the magic constant is 42."),
        ]
    )
    probe = await _run_scenario(classic, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    assistant = [m for m in classic.requests[1] if m.get("role") == "assistant"][0]
    assert "reasoning_content" not in assistant


async def test_ping_reasoning_required_is_sticky_per_session():
    # The channel marker is sticky for the session: once ANY reply exposes
    # the reasoning channel, every later continuation carries the field —
    # earlier continuations were already sent and stay field-less (a
    # classic turn followed by a thinking turn can't be rewritten).
    client = _ScriptedClient(
        [
            _tool_reply("read_file", {"path": "src/fib.py"}),  # classic turn
            _channel_tool_reply("read_file", {"path": "README.md"}),  # channel turn
            _answer_reply("src/fib.py defines fib; the magic constant is 42."),
        ]
    )
    target = Target(model="m", scenario="agentic-basic")
    probe = await _run_scenario(client, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    turn3 = client.requests[2]
    assistants = [m for m in turn3 if m.get("role") == "assistant"]
    assert "reasoning_content" not in assistants[0]  # sent before the channel appeared
    assert assistants[1]["reasoning_content"] == ""  # sticky: present from here on


async def test_ping_continuation_replays_thinking_chunks():
    # Typed-chunk reasoning (Mistral's reasoning models, the GLM models it
    # hosts) goes back as the chunks the client parsed, in the assistant
    # `content`: these servers have no `reasoning_content` member on an
    # assistant message and reject one with a 422. There is no presence
    # contract here — a later turn that didn't think carries neither the
    # chunks nor the field — and chunk-delivered reasoning never arms the
    # sticky field for the session.
    trace = [{"type": "thinking", "thinking": [{"type": "text", "text": "read it first"}]}]
    answer = "src/fib.py defines fib; the magic constant is 42."
    client = _ScriptedClient(
        [
            ChatResult(
                tool_calls=[
                    ToolCall(id="call_a", name="read_file", arguments='{"path":"src/fib.py"}')
                ],
                reasoning_content="read it first",
                thinking_chunks=trace,
                ttft_ms=1.0,
                e2e_ms=1.0,
                streamed=True,
            ),
            _tool_reply("read_file", {"path": "README.md"}),  # this turn didn't think
            _answer_reply(answer),
        ]
    )
    target = Target(model="m", scenario="agentic-basic")
    probe = await _run_scenario(client, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    turn3 = client.requests[2]
    assistants = [m for m in turn3 if m.get("role") == "assistant"]
    assert assistants[0]["content"] == trace
    assert "reasoning_content" not in assistants[0]
    assert assistants[1]["content"] is None
    assert "reasoning_content" not in assistants[1]
    # the trace still counts toward chars
    assert probe["chars"] == len("read it first") + len(answer)


async def test_ping_agentic_pipeline_session(mock_server):
    # End-to-end through the real mock server: it plays the ideal agent over
    # the whole pipeline (one step per turn), the ping side executes each
    # mocked step and the gates require all four tools + compile/run success.
    cfg = _cfg(scenario="agentic")
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, cfg, count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 5  # read → write → compile → run → answer
    assert sample.ttft_ms is not None
    assert sample.chars is not None and sample.chars > 0
    assert stats[0].stats()["loss_pct"] == 0.0


class _TwoTurnClient:
    def __init__(self):
        self.calls = 0

    async def chat(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return ChatResult(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments='{"path":"src/fib.py"}')],
                e2e_ms=1.0,
                ttft_ms=1.0,
            )
        # Inter-turn work is part of the session, not of any request.
        await asyncio.sleep(0.05)
        return ChatResult(content="fib and 42", e2e_ms=1.0, ttft_ms=1.0)


async def test_scenario_e2e_is_session_wall_time():
    client = _TwoTurnClient()
    result = await _run_scenario(
        client, Target(model="m", scenario="agentic-basic"), load_scenario("agentic-basic")
    )
    assert result["ok"]
    assert result["turns"] == 2
    assert result["e2e_ms"] is not None and result["e2e_ms"] >= 40


async def test_ping_anthropic_pingpong(mock_server):
    async with LLMClient(mock_server.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg(), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.chars == 4  # "pong"


async def test_ping_anthropic_agentic_basic(mock_server):
    # Two parallel read_file tool_use blocks, then the answer: the wire
    # translation must survive tool_use/tool_result round-tripping.
    async with LLMClient(mock_server.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic-basic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2


async def test_ping_anthropic_agentic_pipeline(mock_server):
    async with LLMClient(mock_server.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 5  # read → write → compile → run → answer
    assert sample.input_tokens is not None and sample.input_tokens > 0


async def test_ping_anthropic_thinking_only(mock_server_think_only):
    # A thinking block with no visible text is still proof of life for the
    # plain probe; chars counts the thinking channel.
    async with LLMClient(mock_server_think_only.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg("qwen-thinker"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.chars is not None and sample.chars > 0


async def test_ping_anthropic_empty(mock_server_empty):
    async with LLMClient(mock_server_empty.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg("empty-model"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert not sample.ok
    assert "empty response" in (sample.error or "")


async def test_ping_anthropic_serial_reader(mock_server_serial_reader):
    # One file read per turn, as qwen does; the tool loop must keep going.
    async with LLMClient(mock_server_serial_reader.base_url, api="anthropic") as client:
        stats, _ = await run_ping(client, _cfg("qwen-serial", "agentic-basic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 3  # fib, README, answer


async def test_ping_responses_pingpong(mock_server):
    async with LLMClient(mock_server.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg(), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.chars == 4  # "pong"


async def test_ping_responses_agentic_basic(mock_server):
    async with LLMClient(mock_server.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic-basic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 2


async def test_ping_responses_agentic_pipeline(mock_server):
    async with LLMClient(mock_server.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 5  # read → write → compile → run → answer
    assert sample.input_tokens is not None and sample.input_tokens > 0


async def test_ping_responses_thinking_only(mock_server_think_only):
    async with LLMClient(mock_server_think_only.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg("qwen-thinker"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.chars is not None and sample.chars > 0


async def test_ping_responses_empty(mock_server_empty):
    async with LLMClient(mock_server_empty.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg("empty-model"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert not sample.ok
    assert "empty response" in (sample.error or "")


async def test_ping_responses_serial_reader(mock_server_serial_reader):
    async with LLMClient(mock_server_serial_reader.base_url, api="responses") as client:
        stats, _ = await run_ping(client, _cfg("qwen-serial", "agentic-basic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.turns == 3  # fib, README, answer


# --- --pad: inert padding grows the prompt; input tokens are reported ------


@pytest.mark.parametrize("api", ["openai", "anthropic"])
async def test_ping_pad_grows_prompt_tokens(mock_server, api):
    # The mock counts 4 chars ≈ 1 token, so 4000 pad chars ≈ +1000 tokens.
    # Baseline vs padded input_tokens must differ by that much (rounded
    # by the mock's integer counting). Anthropic reports the prompt split
    # across cache buckets, so this also guards the summed total.
    async with LLMClient(mock_server.base_url, api=api) as client:
        base, _ = await run_ping(client, _cfg(), count=1, interval=0)
        padded, _ = await run_ping(client, [Target(model="m", padding=4000)], count=1, interval=0)
    b = base[0].samples[0].input_tokens
    p = padded[0].samples[0].input_tokens
    assert b is not None and p is not None
    assert p - b >= 950  # 4000/4, minus counting noise
    assert padded[0].samples[0].ok  # the reply is unaffected by padding
    assert padded[0].stats()["input_tokens"] == p  # summed into the report


async def test_ping_pad_zero_is_identity(mock_server):
    # padding=0 (the default) must not alter the conversation at all.
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, [Target(model="m", padding=0)], count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok
    unpadded, _ = await run_ping(client, _cfg(), count=1, interval=0)
    assert sample.input_tokens == unpadded[0].samples[0].input_tokens


async def test_ping_pad_across_scenarios(mock_server):
    # Padding wraps the FIRST user message of any scenario, so an agentic
    # session's turn-2 prompt carries the padding too (all turns sum).
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(
            client,
            [Target(model="m", scenario="agentic-basic", padding=2000)],
            count=1,
            interval=0,
        )
    sample = stats[0].samples[0]
    assert sample.ok, sample.error
    assert sample.input_tokens is not None and sample.input_tokens > 500


def test_target_padding_validation():
    import pytest

    with pytest.raises(ConfigError, match="padding"):
        Target(model="m", padding=-1)  # type: ignore[arg-type]


# --- --nonce / cached tokens -------------------------------------------------


async def test_ping_nonce_varies_first_message(mock_server):
    # Each nonced round must start with a DIFFERENT nonce line — the whole
    # point is busting the sequential prefix KV-cache. Spy on what the
    # client sends in two rounds.
    async with LLMClient(mock_server.base_url) as client:
        sent: list[str] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(messages[0]["content"] if messages else "")
            return await orig(model, messages, **kw)

        client.chat = chat_wrapper
        await run_ping(client, [Target(model="m", nonce=True)], count=2, interval=0)
    assert all(c.startswith("[nonce ") for c in sent)
    assert sent[0].splitlines()[0] != sent[1].splitlines()[0]  # per-round unique
    # the scenario prompt is still there, under the nonce line
    assert all("pong" in c for c in sent)


async def test_ping_no_nonce_is_deterministic(mock_server):
    # Without nonce, rounds send byte-identical prompts (cacheable prefix).
    async with LLMClient(mock_server.base_url) as client:
        sent: list[str] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(messages[0]["content"] if messages else "")
            return await orig(model, messages, **kw)

        client.chat = chat_wrapper
        await run_ping(client, _cfg(), count=2, interval=0)
    assert sent[0] == sent[1]
    assert not sent[0].startswith("[nonce ")


async def test_ping_reports_cached_tokens(mock_server):
    # agentic-basic sends a system prompt → the mock's usage reports the
    # system chars as cached_tokens, which the session must sum and the
    # sample must carry.
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic-basic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok
    assert sample.cached_tokens is not None
    assert stats[0].stats()["cached_tokens"] == sample.cached_tokens


async def test_ping_nonce_with_pad_compose(mock_server):
    # nonce first, padding second: [nonce line]\n<prompt>\n<padding...>
    async with LLMClient(mock_server.base_url) as client:
        sent: list[str] = []
        orig = client.chat

        async def chat_wrapper(model, messages, **kw):  # type: ignore[no-untyped-def]
            sent.append(messages[0]["content"] if messages else "")
            return await orig(model, messages, **kw)

        client.chat = chat_wrapper
        await run_ping(client, [Target(model="m", nonce=True, padding=200)], count=1, interval=0)
    c = sent[0]
    assert c.startswith("[nonce ")
    assert "Reply with the single word: pong." in c
    assert "Padding begins" in c  # pad applied after the (nonced) prompt


async def test_ping_missing_usage_stays_none(mock_server):
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(
            client,
            [Target(model="m", extra_body={"stream_options": {"include_usage": False}})],
            count=1,
            interval=0,
        )
    sample = stats[0].samples[0]
    assert sample.ok
    assert sample.output_tokens is None
    assert sample.input_tokens is None
    assert sample.cached_tokens is None
    summary = stats[0].stats()
    assert summary["tokens"] is None
    assert summary["input_tokens"] is None
    assert summary["cached_tokens"] is None


class _UsageToggleClient:
    def __init__(self):
        self.calls = 0

    async def chat(self, *args, **kwargs):
        self.calls += 1
        usage = (
            Usage(prompt_tokens=10, completion_tokens=5, cached_tokens=2)
            if self.calls == 1
            else None
        )
        return ChatResult(content="pong", usage=usage, ttft_ms=1.0, e2e_ms=1.0)


async def test_ping_sums_only_turns_and_rounds_that_report_usage():
    stats, _ = await run_ping(_UsageToggleClient(), _cfg(), count=2, interval=0)
    assert stats[0].samples[0].output_tokens == 5
    assert stats[0].samples[1].output_tokens is None
    summary = stats[0].stats()
    assert summary["tokens"] == 5
    assert summary["input_tokens"] == 10
    assert summary["cached_tokens"] == 2


# --- fingerprint fields (llmping.fingerprint) ---------------------------------

_A = {"system_fingerprint": "fp_a", "llm_provider-x-litellm-model-api-base": "http://a.invalid/v1"}
_B = {"system_fingerprint": "fp_b", "llm_provider-x-litellm-model-api-base": "http://b.invalid/v1"}


async def test_ping_keeps_the_turns_fingerprints_apart():
    # Every turn is its own request, and a gateway may route the turns of
    # one session to different upstreams: the round then carries both
    # fingerprints, in the order they answered — not one merged, not the
    # last one only.
    answer = "src/fib.py defines fib; the magic constant is 42."
    target = Target(model="m", scenario="agentic-basic")
    rerouted = _ScriptedClient(
        [
            replace(_tool_reply("read_file", {"path": "src/fib.py"}), fingerprint=_A),
            replace(_answer_reply(answer), fingerprint=_B),
        ]
    )
    probe = await _run_scenario(rerouted, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    assert probe["fingerprints"] == [_A, _B]
    # One backend for both turns: its fingerprint once per turn (the tally
    # counts turns, and the display drops the repeats)
    same = _ScriptedClient(
        [
            replace(_tool_reply("read_file", {"path": "src/fib.py"}), fingerprint=_A),
            replace(_answer_reply(answer), fingerprint=_A),
        ]
    )
    probe = await _run_scenario(same, target, load_scenario("agentic-basic"))
    assert probe["ok"] is True, probe["error"]
    assert probe["fingerprints"] == [_A, _A]


class _DroppingTurnClient(_ScriptedClient):
    """Scripted replies until a given turn, which fails like a dead request."""

    def __init__(self, replies, fail_at: int):
        super().__init__(replies)
        self.fail_at = fail_at

    async def chat(self, model, messages, **kw):  # type: ignore[no-untyped-def]
        if len(self.requests) + 1 == self.fail_at:
            raise RequestError("HTTP 503: model is loading", status=503)
        return await super().chat(model, messages, **kw)


async def test_ping_lost_round_keeps_the_fingerprints_that_answered():
    # A round lost on turn 3 still names the backends that answered turns 1
    # and 2: they did reply — and which backend is the flaky one is exactly
    # the question a fingerprint answers.
    client = _DroppingTurnClient(
        [
            replace(_tool_reply("read_source", {"path": HELLO_PATH}), fingerprint=_A),
            replace(
                _tool_reply("write_source", {"path": HELLO_PATH, "content": FIXED_HELLO}),
                fingerprint=_B,
            ),
        ],
        fail_at=3,
    )
    stats, _ = await run_ping(client, _cfg(scenario="agentic"), count=1, interval=0)
    sample = stats[0].samples[0]
    assert sample.ok is False
    assert sample.turns == 2
    assert "turn 3 failed" in (sample.error or "")
    assert sample.fingerprints == [_A, _B]
    assert stats[0].fingerprints() == [
        {"fingerprint": _A, "turns": 1},
        {"fingerprint": _B, "turns": 1},
    ]


async def test_ping_fingerprints_are_tallied_per_turn_in_first_seen_order():
    # Three rounds answered by A, B, then A again: two distinct
    # fingerprints, in the order first seen, counted per turn that carried
    # them. A fingerprint is the same whatever order its fields come in.
    same_a_other_order = dict(reversed(list(_A.items())))
    client = _ScriptedClient(
        [
            replace(_answer_reply("pong"), fingerprint=_A),
            replace(_answer_reply("pong"), fingerprint=_B),
            replace(_answer_reply("pong"), fingerprint=same_a_other_order),
        ]
    )
    stats, _ = await run_ping(client, _cfg(), count=3, interval=0)
    assert [s.fingerprints for s in stats[0].samples] == [[_A], [_B], [same_a_other_order]]
    assert stats[0].fingerprints() == [
        {"fingerprint": _A, "turns": 2},
        {"fingerprint": _B, "turns": 1},
    ]


async def test_ping_fingerprints_from_mock_server(mock_server):
    # Through the real mock: agentic-basic is two turns on one backend — one
    # distinct fingerprint, carried by both turns.
    expected = {
        "system_fingerprint": MockOpenAIServer.SYSTEM_FINGERPRINT,
        "llm_provider-x-litellm-model-api-base": MockOpenAIServer.MODEL_API_BASE,
    }
    async with LLMClient(mock_server.base_url) as client:
        stats, _ = await run_ping(client, _cfg(scenario="agentic-basic"), count=1, interval=0)
    assert stats[0].samples[0].ok, stats[0].samples[0].error
    assert stats[0].samples[0].fingerprints == [expected, expected]  # once per turn
    assert stats[0].fingerprints() == [{"fingerprint": expected, "turns": 2}]


async def test_ping_without_fingerprint_fields():
    # A server that sends no fingerprint field: nothing to report, and the
    # round is no less of a reply.
    stats, _ = await run_ping(_ScriptedClient([_answer_reply("pong")]), _cfg(), count=1, interval=0)
    assert stats[0].ok
    assert stats[0].samples[0].fingerprints == []
    assert stats[0].fingerprints() == []
