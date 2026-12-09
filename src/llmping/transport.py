"""Shared async HTTP transport for all LLM wire dialects.

Owns the httpx client, authentication, request deadlines, error conversion,
and optional exchange recording. It deliberately has no dialect, scenario,
or filesystem run-directory knowledge.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Literal

import httpx

from llmping.headers import merge_headers
from llmping.models import ExchangeSink, RequestError
from llmping.recording import redact_headers

DEFAULT_TIMEOUT = 60.0
ANTHROPIC_VERSION = "2023-06-01"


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
        auth_header = "x-api-key" if self.api == "anthropic" else "authorization"
        request_headers: dict[str, str] = {auth_header: "***"} if self.token else {}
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
                    resp = await http.get(path)
                else:
                    resp = await http.post(path, json=payload)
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
        if resp.status_code >= 400:
            body = resp.text
            self._record_exchange(
                path, payload, resp.status_code, dict(resp.headers), body, method=method
            )
            raise RequestError(f"HTTP {resp.status_code}: {body}", status=resp.status_code)
        return resp

    async def _error_body(self, resp: httpx.Response) -> str:
        """Read the whole error body: its tail carries the useful part (the
        upstream/model group in a proxy's wrapped error), and --dump-traffic
        records it verbatim for diagnosis. The request's total deadline
        bounds the read, not an arbitrary byte cut."""
        chunks = [chunk async for chunk in resp.aiter_bytes()]
        return b"".join(chunks).decode(errors="replace")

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
