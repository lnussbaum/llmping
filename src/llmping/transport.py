"""Shared async HTTP transport for all LLM wire dialects.

Owns the httpx client, authentication, request deadlines, error conversion,
and optional exchange recording. It deliberately has no dialect, scenario,
or filesystem run-directory knowledge.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from llmping.headers import merge_headers
from llmping.models import ExchangeSink, RequestError
from llmping.recording import redact_headers
from llmping.sse import DataLine, iter_events

DEFAULT_TIMEOUT = 60.0
ANTHROPIC_VERSION = "2023-06-01"
ERROR_BODY_LIMIT = 64 * 1024


@dataclass
class StreamTrace:
    """What the transport knows about one stream, for the dialect reading it:
    the response headers (filled in before the first event is yielded) and,
    once the stream completes normally, the moment it ended."""

    headers: dict[str, str] = field(default_factory=dict)
    end_t: float | None = None


class HttpTransport:
    """One lazily-created httpx client with llmping's request semantics."""

    def __init__(
        self,
        base_url: str,
        token: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        api: str = "openai",
        dump_exchange: ExchangeSink | None = None,
        headers: Mapping[str, str] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.api = api
        self.headers = dict(headers or {})
        self._dump = dump_exchange
        self._client: httpx.AsyncClient | None = None
        self._http_transport = http_transport

    def _record_exchange(
        self,
        path: str,
        payload: dict | None,
        status: int | None,
        resp_headers: dict[str, str],
        body_raw: str | None,
        decoded: Any = None,
        *,
        method: str = "POST",
        note: str | None = None,
    ) -> None:
        """One JSONL exchange line (opt-in via --dump-traffic).

        Bodies appear twice: `body_raw` (whatever hit the wire — SSE frames
        as text) and `body` (decoded — parsed JSON dict, or a list of parsed
        frames for streams). Credential-bearing headers are masked. GETs
        (e.g. `/models`) pass `method="GET"` and no request body.
        """
        if self._dump is None:
            return
        request_headers: dict[str, str] = {}
        if self.token:
            request_headers["authorization"] = "***"
            if self.api == "anthropic":
                request_headers["x-api-key"] = "***"
        request_headers = merge_headers(request_headers, self.headers)
        request: dict[str, Any] = {
            "method": method,
            "url": self.base_url + path,
            "headers": redact_headers(request_headers),
        }
        if payload is not None:
            request["body"] = payload
        self._dump(
            {
                "kind": path.strip("/").replace("/", "."),
                "request": request,
                "response": {
                    "status": status,
                    "headers": redact_headers(resp_headers),
                    "body_raw": body_raw,
                    "body": decoded,
                },
                "note": note,
            }
        )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers: dict[str, str] = {}
            if self.api == "anthropic":
                headers["anthropic-version"] = ANTHROPIC_VERSION
                if self.token:
                    headers["x-api-key"] = self.token
                    # Some OpenAI-compatible gateways accept Anthropic
                    # Messages only with Bearer auth; native Anthropic uses
                    # x-api-key. Send both so either contract works.
                    headers["Authorization"] = f"Bearer {self.token}"
            elif self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            # Custom headers come last so an explicit provider header wins
            # case-insensitively over built-in auth/protocol defaults.
            headers = merge_headers(headers, self.headers)
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                transport=self._http_transport,
                # httpx never retries by default; explicit here for emphasis.
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(
        self, method: Literal["GET", "POST"], path: str, payload: dict | None = None
    ) -> httpx.Response:
        """One non-streaming request, sharing timeout/HTTP error handling
        (no retries, like the stream path). Failures are recorded."""
        http = await self._get_client()
        try:
            # --timeout is the whole request, not a per-read inactivity gap:
            # a trickle would otherwise keep the request alive forever.
            async with asyncio.timeout(self.timeout):
                if method == "GET":
                    stream = http.stream("GET", path)
                else:
                    stream = http.stream("POST", path, json=payload)
                async with stream as resp:
                    if resp.status_code >= 400:
                        body = await self._error_body(resp)
                        self._record_exchange(
                            path,
                            payload,
                            resp.status_code,
                            dict(resp.headers),
                            body,
                            method=method,
                        )
                        raise RequestError(
                            f"HTTP {resp.status_code}: {body}", status=resp.status_code
                        )
                    # Successful JSON responses are still read in full and
                    # remain usable after the stream context closes.
                    await resp.aread()
        except (httpx.TimeoutException, TimeoutError) as e:
            self._record_exchange(
                path,
                payload,
                None,
                {},
                None,
                method=method,
                note=f"timeout after {self.timeout}s",
            )
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            self._record_exchange(
                path,
                payload,
                None,
                {},
                None,
                method=method,
                note=f"{type(e).__name__}: {e}",
            )
            raise RequestError(f"{type(e).__name__}: {e}") from e
        return resp

    @asynccontextmanager
    async def _stream_events(
        self, path: str, payload: dict, frames: list[Any]
    ) -> AsyncIterator[tuple[AsyncIterator[DataLine], StreamTrace]]:
        """Own one streaming HTTP exchange and its complete transport envelope.

        The dialect consumes decoded SSE events and fills ``frames`` with its
        desired decoded dump entries. This method owns request creation,
        deadlines, HTTP errors, raw capture, transport exception conversion,
        and exactly-once exchange finalization. Protocol errors are evaluated
        by the caller after this context has finalized the exchange.
        """
        raw_lines: list[str] = []
        status = 200
        resp_headers: dict[str, str] = {}
        trace = StreamTrace()
        recorded = False

        def record(
            *,
            note: str | None = None,
            timed: bool = False,
            body: str | None = None,
            include_frames: bool = True,
        ) -> None:
            nonlocal recorded
            if recorded:
                return
            if timed:
                trace.end_t = time.perf_counter()
            self._record_exchange(
                path,
                payload,
                status,
                resp_headers,
                body if body is not None else "\n".join(raw_lines),
                decoded=frames if include_frames else None,
                note=note,
            )
            recorded = True

        http = await self._get_client()
        try:
            async with (
                asyncio.timeout(self.timeout),
                http.stream("POST", path, json=payload) as resp,
            ):
                status = resp.status_code
                resp_headers = dict(resp.headers)
                trace.headers = resp_headers
                if resp.status_code >= 400:
                    body = await self._error_body(resp)
                    record(body=body, include_frames=False)
                    raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
                yield (
                    iter_events(
                        resp.aiter_lines(),
                        on_line=raw_lines.append if self._dump is not None else None,
                    ),
                    trace,
                )
            record(timed=True)
        except (httpx.TimeoutException, TimeoutError) as e:
            record(note=f"timeout after {self.timeout}s")
            raise RequestError(f"timeout after {self.timeout}s") from e
        except httpx.HTTPError as e:
            record(note=f"{type(e).__name__}: {e}")
            raise RequestError(f"{type(e).__name__}: {e}") from e
        except (ValueError, AttributeError, TypeError, KeyError, IndexError) as e:
            # Wrongly shaped but syntactically valid remote events are still
            # protocol failures, and their exchange must remain diagnosable.
            record(note=f"invalid stream event: {e}")
            raise RequestError(f"invalid stream event: {e}") from e

    async def _error_body(self, resp: httpx.Response) -> str:
        """Read an error body while retaining at most ERROR_BODY_LIMIT bytes.

        Wrapped proxy errors often put the useful upstream/model detail in the
        tail. Keep that tail with an explicit size marker instead of allowing
        a broken or hostile endpoint to grow memory without a byte bound.
        """
        total = 0
        tail = bytearray()
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if len(chunk) >= ERROR_BODY_LIMIT:
                tail = bytearray(chunk[-ERROR_BODY_LIMIT:])
            else:
                tail.extend(chunk)
                if len(tail) > ERROR_BODY_LIMIT:
                    del tail[:-ERROR_BODY_LIMIT]
        text = bytes(tail).decode(errors="replace")
        if total > ERROR_BODY_LIMIT:
            omitted = total - ERROR_BODY_LIMIT
            return f"[truncated {omitted} bytes; kept last {ERROR_BODY_LIMIT}]\n{text}"
        return text

    def _decode_json(
        self,
        resp: httpx.Response,
        path: str,
        payload: dict | None,
        *,
        method: str = "POST",
    ) -> dict[str, Any]:
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
        except ValueError as e:
            self._record_exchange(
                path,
                payload,
                resp.status_code,
                dict(resp.headers),
                resp.text,
                method=method,
                note=f"invalid response: {e}",
            )
            raise RequestError(f"invalid {path} response: {e}") from e
        return data
