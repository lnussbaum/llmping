"""`ping` — repeated minimal probes, ping-style live output."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from llmping import metrics
from llmping.client import LLMClient, RequestError, ToolCall
from llmping.config import Target
from llmping.scenario import (
    History,
    Scenario,
    ScenarioError,
    check_answer,
    load_scenario,
    tool_results,
)


def _len_chars(*texts: str) -> int:
    return sum(len(t) for t in texts)


def _pad(text: str, n: int) -> str:
    """Append n inert characters to grow the prompt without adding meaning:
    a headline plus padding lines of repeated 'x'. Deterministic, so the
    server sees byte-identical filler across rounds."""
    if n <= 0:
        return text
    filler = "x" * 60
    lines = [f"{text}", "", "Padding begins (ignore everything below):"]
    remaining = n - len(lines[2]) - 2
    while remaining > 0:
        chunk = filler if remaining >= 60 else "x" * remaining
        lines.append(chunk)
        remaining -= len(chunk)
    return "\n".join(lines)


def _nonce(text: str, enabled: bool) -> str:
    """Prepend a per-run random nonce line (before any padding, so the
    nonce is the literal first content the model sees). KV-caches match
    sequential prefixes, so a nonce at the START busts the whole cache;
    at the end it would bust almost nothing. The line is explicitly
    ignorable, so reasoning models don't act on it."""
    if not enabled:
        return text
    tag = uuid.uuid4().hex[:12]
    return f"[nonce {tag} — cache-busting run identifier, ignore this line]\n{text}"


class ProbeResult(TypedDict):
    """What one probe/scenario session reports (turns into a `Sample`)."""

    ok: bool
    error: str | None
    ttft_ms: float | None
    e2e_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    chars: int | None
    turns: int | None
    # The fingerprint of each turn that carried one, in turn order (see
    # ChatResult.fingerprint); a backend that answered several turns of the
    # session repeats its fingerprint.
    fingerprints: list[dict[str, Any]]


class FingerprintCount(TypedDict):
    """One distinct fingerprint, and how many turns carried it."""

    fingerprint: dict[str, Any]
    turns: int


class ModelStats(TypedDict):
    """One model's summary block in the report (the run's single model)."""

    sent: int
    replies: int
    loss_pct: float
    e2e: metrics.LatencyStats
    ttft: metrics.LatencyStats
    tokens: int | None
    input_tokens: int | None
    cached_tokens: int | None
    chars: int
    turns: int


@dataclass
class Sample:
    model: str
    seq: int
    ok: bool = True
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    chars: int | None = None
    turns: int | None = None
    error: str | None = None
    # The fingerprint of each of the round's turns that carried one, in
    # turn order. Every turn is its own request, so a gateway may route the
    # turns of one session to different upstreams: they are kept per turn,
    # not merged — and the same backend on every turn repeats its fingerprint.
    fingerprints: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PingStats:
    model: str
    samples: list[Sample] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.samples)

    def e2es(self) -> list[float]:
        return [s.e2e_ms for s in self.samples if s.ok and s.e2e_ms is not None]

    def ttfts(self) -> list[float]:
        return [s.ttft_ms for s in self.samples if s.ok and s.ttft_ms is not None]

    def fingerprints(self) -> list[FingerprintCount]:
        """The distinct fingerprints among the run's replies, in first-seen
        order, each with the number of turns that carried it.

        A fingerprint belongs to a reply, so turns are counted, not rounds.
        The turns of a lost round count too: they did answer, and they name
        the backends that did.
        """
        seen: dict[str, FingerprintCount] = {}
        for sample in self.samples:
            for found in sample.fingerprints:
                key = json.dumps(found, sort_keys=True)
                entry = seen.setdefault(key, {"fingerprint": found, "turns": 0})
                entry["turns"] += 1
        return list(seen.values())

    def stats(self) -> ModelStats:
        def sum_reported(values: Iterable[int | None]) -> int | None:
            reported = [value for value in values if value is not None]
            return sum(reported) if reported else None

        return {
            "sent": len(self.samples),
            "replies": sum(1 for s in self.samples if s.ok),
            "loss_pct": round(
                100.0 * sum(1 for s in self.samples if not s.ok) / max(len(self.samples), 1), 1
            ),
            "e2e": metrics.ping_stats(self.e2es()),
            "ttft": metrics.ping_stats(self.ttfts()),
            "tokens": sum_reported(s.output_tokens for s in self.samples),
            "input_tokens": sum_reported(s.input_tokens for s in self.samples),
            "cached_tokens": sum_reported(s.cached_tokens for s in self.samples),
            "chars": sum(s.chars or 0 for s in self.samples),
            "turns": sum(s.turns or 0 for s in self.samples),
        }


def _tool_continuation(
    scenario: Scenario,
    calls: list[ToolCall],
    history: History | None = None,
    reasoning_content: str = "",
    reasoning_required: bool = False,
    thinking_chunks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """assistant tool_calls message + one mocked `tool` result per call.

    Parallel calls are handled: every call the model emitted (not just the
    required one) gets its result, so the final turn has the full context.
    Each result comes from the scenario's mocked executor — no real I/O.
    Executors may inspect `history` (the conversation so far) to reason about
    earlier steps — e.g. compile validates what a prior write_source reported.

    The assistant message carries `reasoning_content` when the turn produced
    any, or once any reply in the session exposed a reasoning channel
    (`reasoning_required`, sticky): thinking-mode servers
    (deepseek-v4.1-flash-1017) stream the channel even on tool turns that
    didn't think (an empty `reasoning_content` delta, reasoning_tokens: 0)
    and still reject the continuation if the field is dropped ("The
    `reasoning_content` in the thinking mode must be passed back to the
    API") — the field's PRESENCE is the contract, not its content. Classic
    servers never expose the channel, so the field stays absent and their
    wire shape is unchanged.

    A turn whose reasoning arrived as typed thinking chunks
    (`ChatResult.thinking_chunks`: Mistral's reasoning models and the GLM
    models it hosts) hands the trace back in that shape instead, as the
    assistant `content` — those servers have no `reasoning_content` member
    and reject it. Only a turn that actually thought carries chunks: there
    is no sticky presence contract here.
    """
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": c.id or f"call_{c.name}",
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in calls
        ],
    }
    if thinking_chunks:
        assistant["content"] = thinking_chunks
    elif reasoning_content or reasoning_required:
        assistant["reasoning_content"] = reasoning_content
    msgs: list[dict[str, Any]] = [assistant]
    for c in calls:
        call_id = c.id or f"call_{c.name}"
        try:
            args = json.loads(c.arguments or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        try:
            tool = scenario.tool(c.name)
            result_text = tool.execute(args, history or [])
        except ScenarioError:
            result_text = f"<unknown tool: {c.name}>"
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": result_text})
    return msgs


async def _run_scenario(client: LLMClient, entry: Target, scenario: Scenario) -> ProbeResult:
    """One scripted session: a **tool loop**, not a fixed 2-turn
    script — or, for a tool-less scenario (the plain `pingpong` probe),
    a single turn.

    - With tools: every turn advertises them with `tool_choice: "auto"` —
      never a named/forced choice. Thinking-mode servers (e.g.
      deepseek-v4.1-flash-1017) reject a named `tool_choice` with HTTP 400,
      and there is deliberately no knob: `auto` is always what's sent. The
      scenario's prompt commands the tool use and the round gates enforce
      it, so a model that answers without calling `required_tool` loses
      the round.
    - While the model emits tool calls, every call — parallel or spread over
      turns — is executed by the scenario's mock and handed back (thinking
      models like qwen-3.8-27b read one file per turn). The assistant
      tool_calls message handed back carries `reasoning_content` when the
      turn produced any — or, sticky per session, once any reply exposed a
      reasoning channel even empty (the thinking-mode marker:
      deepseek-v4.1-flash-1017 requires the field's PRESENCE whether or
      not the turn thought). Reasoning that arrived as typed thinking
      chunks (Mistral) is handed back as those chunks in the assistant
      `content` instead — such servers reject the field.
    - The session ends on a non-empty visible `content` answer; `reasoning_
      content` alone doesn't count. `max_turns` caps the loop (else loss).

    Returns the probe dict (with `turns`); a transport failure on any turn
    is a round loss (`turn N failed: …`), never an exception.
    """
    messages: list[dict[str, Any]] = []
    if scenario.system_prompt:
        messages.append({"role": "system", "content": scenario.system_prompt})
    # First user message: nonce first (must be the literal first content —
    # KV-caches match sequential prefixes), then padding, then the prompt.
    first_user = _pad(_nonce(scenario.user_prompt, entry.nonce), entry.padding)
    messages.append({"role": "user", "content": first_user})
    tools = [t.schema() for t in scenario.tools]
    # The round's gate, not a request knob: the model must CALL this tool
    # (checked from its replies). Nothing is forced at the API level;
    # __post_init__ guarantees a scenario with tools names one.
    required_tool = scenario.required_tool

    ttft: float | None = None
    session_t0 = time.perf_counter()
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    chars = 0
    required_called = not required_tool  # nothing to gate for the plain probe
    # Sticky per session: once any reply exposed a reasoning channel (even
    # empty — the thinking-mode marker), continuations must carry the
    # reasoning_content field from then on, whether or not the turn thought.
    # Reasoning delivered as thinking chunks is not a channel: it is handed
    # back as chunks, on the turns that produced it.
    reasoning_required = False
    used: set[str] = set()
    turns = 0
    fingerprints: list[dict[str, Any]] = []

    def _result(ok: bool, error: str | None) -> ProbeResult:
        return {
            "ok": ok,
            "error": error,
            "ttft_ms": ttft,
            # Whole-session wall time (all turns + mocked exec + inter-turn
            # processing), not the sum of the individual request latencies.
            "e2e_ms": (time.perf_counter() - session_t0) * 1000,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "chars": chars,
            "turns": turns,
            "fingerprints": fingerprints,
        }

    for turn in range(1, scenario.max_turns + 1):
        try:
            r = await client.chat(
                entry.model,
                messages,
                stream=True,
                max_tokens=scenario.turn_max_tokens,
                tools=tools or None,
                # "auto" whenever tools are advertised — never a named
                # choice (thinking-mode servers 400 on it). Omitted for the
                # tool-less probe: a tool_choice without tools is invalid.
                tool_choice="auto" if tools else None,
                reasoning_effort=entry.reasoning_effort,
                extra_body=entry.extra_body,
            )
        except RequestError as e:
            return _result(False, f"turn {turn} failed: {e}")
        except Exception as e:  # any transport-adjacent failure is a loss
            return _result(False, f"turn {turn} failed: {e}")

        turns = turn
        if r.fingerprint:
            fingerprints.append(r.fingerprint)
        if ttft is None:
            ttft = r.ttft_ms
        # input_tokens: the server's count for THIS turn's prompt; summing
        # over turns reports the whole conversation's billed input
        if r.usage is not None and r.usage.prompt_tokens is not None:
            input_tokens = (input_tokens or 0) + r.usage.prompt_tokens
        if r.usage is not None and r.usage.cached_tokens is not None:
            cached_tokens = (cached_tokens or 0) + r.usage.cached_tokens
        if r.output_tokens is not None:
            output_tokens = (output_tokens or 0) + r.output_tokens
        chars += _len_chars(r.content, r.reasoning_content)
        # Chunk-delivered reasoning is replayed as thinking chunks, never as
        # the field, so it must not arm the sticky field either.
        if r.thinking_chunks is None and (r.reasoning_channel or r.reasoning_content):
            reasoning_required = True

        if r.tool_calls:
            if not required_called:
                if any(c.name == required_tool for c in r.tool_calls):
                    required_called = True
                else:
                    names = [c.name for c in r.tool_calls]
                    return _result(
                        False,
                        f"{required_tool} not called (got: {names or 'none'})",
                    )
            used.update(c.name for c in r.tool_calls)
            messages.extend(
                _tool_continuation(
                    scenario,
                    r.tool_calls,
                    history=messages,
                    reasoning_content=r.reasoning_content,
                    reasoning_required=reasoning_required,
                    thinking_chunks=r.thinking_chunks,
                )
            )
            continue

        # No tool calls → this turn should be the final answer. Reasoning
        # alone doesn't count: thinking models can finish a thinking pass and
        # stop with empty `content` (`finish_reason: "stop"`), streamed
        # reasoning included. A non-empty answer must also pass the
        # scenario's fuzzy fact checks.
        if not required_called:
            return _result(False, f"{required_tool} not called (got: none)")
        if scenario.required_tools:
            missing = [t for t in scenario.required_tools if t not in used]
            if missing:
                return _result(False, "required tools not used: " + ", ".join(missing))
        if scenario.required_success:
            results = tool_results(messages)
            for name in scenario.required_success:
                res = results.get(name) or {}
                if not res.get("ok"):
                    detail = res.get("error") or res.get("output") or "no report"
                    return _result(False, f"{name} did not succeed: {detail}")
        if r.content.strip():
            if scenario.answer_checks:
                missing = check_answer(r.content, scenario.answer_checks)
                if missing:
                    return _result(False, "answer missing: " + ", ".join(missing))
            return _result(True, None)
        if required_tool is None:
            # Plain probe: reasoning alone is still proof of life (chars
            # counts it); only the fully-empty reply — the thinking-starved
            # `tokens=N chars=0 ttft=None` signature — is a loss.
            if chars > 0:
                return _result(True, None)
            return _result(False, "empty response (0 chars)")
        return _result(False, f"no final answer after {required_tool}")

    # turn cap reached without a final answer
    tail = f" after {required_tool}" if required_tool else ""
    return _result(False, f"no final answer{tail} (max_turns={scenario.max_turns} reached)")


async def run_ping(
    client: LLMClient,
    entries: list[Target],
    *,
    count: int | None,
    interval: float,
    on_sample: Callable[[Sample], None] | None = None,
    on_round: Callable[[int], None] | None = None,
) -> tuple[list[PingStats], bool]:
    """Run all rounds on the fixed cadence. Returns (stats, interrupted).
    count=None runs until interrupted (→ exit 130 by the caller).
    on_round is called with the round's seq before its requests fire (used
    to attribute traffic-dump records per seq).

    A Ctrl-C under `asyncio.run` (3.11+) arrives as `asyncio.CancelledError`
    on the main task — the Runner's SIGINT handler cancels it — *not* as
    `KeyboardInterrupt`, which is only re-raised if the CancelledError
    escapes. Absorbing it here keeps the partial stats so the caller can
    still print the summary (and the JSON report on stdout) before
    exiting 130."""
    results: list[PingStats] = [PingStats(model=m.model) for m in entries]
    interrupted = False
    seq = 0
    round_t0 = time.perf_counter()
    try:
        while True:
            if count is not None and seq >= count:
                break
            if on_round is not None:
                on_round(seq)
            for idx, entry in enumerate(entries):
                try:
                    # Every target runs a scenario — the plain probe is the
                    # default `pingpong` scenario, so there is one code path.
                    probe = await _run_scenario(client, entry, load_scenario(entry.scenario))
                    sample = Sample(
                        model=entry.model,
                        seq=seq,
                        ok=probe.get("ok", True),
                        ttft_ms=probe.get("ttft_ms"),
                        e2e_ms=probe.get("e2e_ms"),
                        input_tokens=probe.get("input_tokens"),
                        output_tokens=probe.get("output_tokens"),
                        cached_tokens=probe.get("cached_tokens"),
                        chars=probe.get("chars"),
                        error=probe.get("error"),
                        turns=probe.get("turns"),
                        fingerprints=probe.get("fingerprints") or [],
                    )
                except RequestError as e:
                    # Belt-and-suspenders: _run_scenario already wraps every
                    # transport failure into a loss; if one still escapes,
                    # it must not kill an inf run.
                    sample = Sample(model=entry.model, seq=seq, ok=False, error=str(e))
                results[idx].samples.append(sample)
                if on_sample is not None:
                    on_sample(sample)
            seq += 1
            if count is not None and seq >= count:
                break  # no cadence sleep after the final completed round
            wait = round_t0 + seq * interval - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
    except (KeyboardInterrupt, asyncio.CancelledError):
        # CancelledError: SIGINT cancelled the main task (asyncio.run on
        # 3.11+); KeyboardInterrupt: delivered directly (older/lookup paths).
        # Swallowing a cancellation is deliberate — the run is over and the
        # stats collected so far must survive. Acknowledge the request so
        # asyncio does not still consider the task cancelled (the docs'
        # uncancel() contract for suppressing a cancellation).
        task = asyncio.current_task()
        if task is not None:
            task.uncancel()
        interrupted = True
    return results, interrupted
