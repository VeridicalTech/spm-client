"""Client for the hosted SPM memory plane (MCP tools over Streamable HTTP).

The gateway path needs no client: point an OpenAI- or Anthropic-compatible SDK at
/v1 and chat works. What it does not give you is the memory tools themselves, and
that is what this covers - remember / recall / read / delete / status against
https://api.spmos.ai/mcp, with the evidence handles returned by recall resolvable
through read.

The transport shape follows the adapter that already talks to this server
(integrations/aml/adapter.py): one JSON-RPC tools/call per request, structured
output preferred over the text payload, and failures mapped to categories a
caller can branch on rather than opaque exceptions. It is written fresh instead
of imported because the adapter is coupled to evaluation configuration and lives
in a frozen submission lineage.

Failure policy: nothing is swallowed. Every transport, HTTP or tool failure
raises SPMError with a stable category, and retryable ones carry retry_after.
Retries are bounded and only apply to backpressure and transport faults; an auth
rejection is never retried.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import httpx

DEFAULT_MCP_URL = "https://api.spmos.ai/mcp"
DEFAULT_GATEWAY_URL = "https://api.spmos.ai"
RETRYABLE_CATEGORIES = frozenset({"backpressure", "unavailable", "timeout"})


class SPMError(RuntimeError):
    """One client-visible failure, with a category a caller can branch on.

    Categories: auth, backpressure, unavailable, timeout, invalid_input,
    not_found, failed.
    """

    def __init__(
        self,
        category: str,
        detail: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.category = category
        self.detail = detail
        self.retry_after = retry_after
        self.status_code = status_code


@dataclass(frozen=True)
class SPMConfig:
    api_key: str
    mcp_url: str = DEFAULT_MCP_URL
    gateway_url: str = DEFAULT_GATEWAY_URL
    timeout_seconds: float = 150.0
    user_agent: str = "SPM-Python-SDK/0.1"
    max_attempts: int = 3
    backoff_seconds: float = 0.5
    backoff_cap_seconds: float = 8.0
    user_partition: str = ""

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("SPMConfig.api_key is required")
        if not self.mcp_url.startswith(("http://", "https://")):
            raise ValueError("SPMConfig.mcp_url must be an http(s) URL")
        if not self.gateway_url.startswith(("http://", "https://")):
            raise ValueError("SPMConfig.gateway_url must be an http(s) URL")
        if self.max_attempts < 1:
            raise ValueError("SPMConfig.max_attempts must be at least 1")


@dataclass(frozen=True)
class EvidenceRef:
    """One recall evidence item, with the handle that resolves it to source text."""

    source_id: str
    read_token: str
    # Console URL for this source, for handing the human back to it.
    console_url: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecallResult:
    answer: str
    status: str
    evidence: tuple[EvidenceRef, ...]
    # What the memory plane did: "recalled" or "empty". Typed because the
    # alternative is digging into raw, and an empty result with no stated
    # state reads as a bug on the caller's side.
    memory_state: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return self.status == "supported"



@dataclass(frozen=True)
class RequestReceipt:
    """One gateway request receipt: what each stage did for a single request.

    Mirrors RequestReceiptView (integrations/gateway/runtime.py). Only the fields
    a caller branches on are typed; everything else stays on raw.
    """

    receipt_id: str
    request_id: str
    protocol: str
    model: str
    compression_mode: str
    memory_mode: str
    request_state: str
    billing_state: str
    memory_state: str
    bytes_sent: int
    provider_usage_state: str
    error_code: str
    created_at: str
    updated_at: str
    terminal_at: str
    raw: Mapping[str, Any] = field(default_factory=dict)


def _to_receipt(payload: Mapping[str, Any]) -> RequestReceipt:
    def value(name: str) -> str:
        raw = payload.get(name)
        return "" if raw is None else str(raw)

    return RequestReceipt(
        receipt_id=value("receipt_id"),
        request_id=value("request_id"),
        protocol=value("protocol"),
        model=value("model"),
        compression_mode=value("compression_mode"),
        memory_mode=value("memory_mode"),
        request_state=value("request_state"),
        billing_state=value("billing_state"),
        memory_state=value("memory_state"),
        bytes_sent=int(payload.get("bytes_sent") or 0),
        provider_usage_state=value("provider_usage_state"),
        error_code=value("error_code"),
        created_at=value("created_at"),
        updated_at=value("updated_at"),
        terminal_at=value("terminal_at"),
        raw=dict(payload),
    )


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _tool_error_category(text: str) -> str:
    lowered = (text or "").lower()
    for needle, category in (
        ("auth", "auth"),
        ("permission", "auth"),
        ("scope", "auth"),
        ("rate", "backpressure"),
        ("validation", "invalid_input"),
        ("invalid", "invalid_input"),
    ):
        if needle in lowered:
            return category
    return "failed"


def decode_response(response: Any, tool: str) -> dict[str, Any]:
    """Turn one HTTP response into a tool payload, or raise a categorised SPMError.

    Shared by both clients so the error taxonomy exists in exactly one place.
    """
    status = response.status_code
    if status == 429:
        raise SPMError(
            "backpressure",
            f"{tool}: rate limited",
            retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            status_code=status,
        )
    if status == 404:
        raise SPMError("not_found", f"{tool}: not found", status_code=status)
    if status in (401, 403):
        raise SPMError("auth", f"{tool}: credential rejected (HTTP {status})", status_code=status)
    if status >= 500:
        raise SPMError("unavailable", f"{tool}: upstream HTTP {status}", status_code=status)
    if status != 200:
        raise SPMError("failed", f"{tool}: unexpected HTTP {status}", status_code=status)

    try:
        envelope = response.json()
        result = envelope["result"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SPMError("failed", f"{tool}: malformed JSON-RPC envelope") from exc

    text_payload = ""
    if isinstance(result, dict):
        for item in result.get("content", []) or []:
            if isinstance(item, dict) and item.get("type") == "text":
                text_payload = str(item.get("text", ""))
                break
        if result.get("isError"):
            raise SPMError(_tool_error_category(text_payload), f"{tool}: {text_payload[:200]}")
        structured = result.get("structuredContent")
        if isinstance(structured, dict) and structured:
            return dict(structured)
    if text_payload:
        try:
            parsed = json.loads(text_payload)
        except ValueError as exc:
            raise SPMError("failed", f"{tool}: non-JSON tool payload") from exc
        if isinstance(parsed, dict):
            return parsed
    return {}


def _to_recall(payload: Mapping[str, Any]) -> RecallResult:
    refs: list[EvidenceRef] = []
    for item in payload.get("evidence_refs", []) or []:
        if isinstance(item, Mapping):
            refs.append(
                EvidenceRef(
                    source_id=str(item.get("source_id", "")),
                    read_token=str(item.get("read_token", "")),
                    console_url=str(item.get("console_url", "")),
                    raw=dict(item),
                )
            )
    decision = payload.get("evidence_decision") or {}
    status = str(decision.get("status") or payload.get("status") or "unknown")
    return RecallResult(
        answer=str(payload.get("answer", "")),
        status=status,
        evidence=tuple(refs),
        memory_state=str(payload.get("memory_state", "")),
        raw=dict(payload),
    )


def decode_json_response(response: Any, what: str) -> dict[str, Any]:
    """Same taxonomy as decode_response, for the gateway's plain-JSON endpoints.

    The gateway answers with JSON bodies rather than JSON-RPC envelopes, so the
    status mapping is shared but the unwrapping is not.
    """
    status = response.status_code
    if status == 429:
        raise SPMError(
            "backpressure",
            f"{what}: rate limited",
            retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            status_code=status,
        )
    if status == 404:
        raise SPMError("not_found", f"{what}: not found", status_code=status)
    if status in (401, 403):
        raise SPMError("auth", f"{what}: credential rejected (HTTP {status})", status_code=status)
    if status >= 500:
        raise SPMError("unavailable", f"{what}: upstream HTTP {status}", status_code=status)
    if status != 200:
        raise SPMError("failed", f"{what}: unexpected HTTP {status}", status_code=status)
    try:
        payload = response.json()
    except ValueError as exc:
        raise SPMError("failed", f"{what}: non-JSON response body") from exc
    if not isinstance(payload, dict):
        raise SPMError("failed", f"{what}: unexpected response shape")
    return payload


def _delay_for(attempt: int, config: SPMConfig, retry_after: float | None) -> float:
    if retry_after is not None:
        delay = min(retry_after, config.backoff_cap_seconds)
    else:
        delay = min(config.backoff_seconds * (2**attempt), config.backoff_cap_seconds)
    return delay * (0.5 + random.random() / 2)


def _sleep_for(attempt: int, config: SPMConfig, retry_after: float | None) -> None:
    time.sleep(_delay_for(attempt, config, retry_after))


async def _async_sleep_for(attempt: int, config: SPMConfig, retry_after: float | None) -> None:
    await asyncio.sleep(_delay_for(attempt, config, retry_after))


class AsyncSPMMemoryClient:
    """Async client. Use as a context manager so the connection pool is closed."""

    def __init__(
        self,
        config: SPMConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Any = None,
    ) -> None:
        self._config = config
        self._sleep = sleep or _async_sleep_for
        self._counter = 0
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds),
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Accept": "application/json, text/event-stream",
                "User-Agent": config.user_agent,
            },
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncSPMMemoryClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            self._counter += 1
            try:
                response = await self._client.post(
                    self._config.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": self._counter,
                        "method": "tools/call",
                        "params": {"name": tool, "arguments": dict(arguments)},
                    },
                )
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{tool}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{tool}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_response(response, tool)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                await self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    async def remember(
        self,
        *,
        text: str,
        idempotency_key: str,
        source_id: str = "",
        topic: str = "general",
        source_timestamp: str = "",
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        return await self.call(
            "remember",
            {
                "text": text,
                "idempotency_key": idempotency_key,
                "source_id": source_id,
                "topic": topic,
                "source_timestamp": source_timestamp,
                "user_partition": self._partition(user_partition),
            },
        )

    async def recall(
        self,
        question: str,
        *,
        top_k: int = 20,
        depth: str | None = None,
        lane_policy: str | None = None,
        user_partition: str | None = None,
    ) -> RecallResult:
        arguments: dict[str, Any] = {
            "question": question,
            "top_k": top_k,
            "user_partition": self._partition(user_partition),
        }
        if depth:
            arguments["depth"] = depth
        if lane_policy:
            arguments["lane_policy"] = lane_policy
        return _to_recall(await self.call("recall", arguments))

    async def read(self, read_tokens: Sequence[str], *, user_partition: str | None = None) -> dict[str, Any]:
        """Resolve recall evidence handles back to source text.

        The server parameter is an array even for one token; expired or altered
        tokens come back under not_found rather than raising.
        """
        return await self.call(
            "read",
            {"read_tokens": list(read_tokens), "user_partition": self._partition(user_partition)},
        )

    async def delete(self, *, source_id: str, idempotency_key: str) -> dict[str, Any]:
        return await self.call("delete", {"source_id": source_id, "idempotency_key": idempotency_key})

    async def status(self, *, source_ids: Sequence[str] = ()) -> dict[str, Any]:
        return await self.call("status", {"source_ids": list(source_ids)})

    async def get_receipt(self, receipt_id: str) -> RequestReceipt:
        """Fetch the gateway's receipt for one request (needs the receipt:read scope)."""
        return _to_receipt(
            await self._gateway_get(f"/v1/spm/requests/{receipt_id}", f"receipt {receipt_id}")
        )

    async def list_receipts(self, *, cursor: str | None = None, limit: int = 50) -> dict[str, Any]:
        query = f"?limit={int(limit)}" + (f"&cursor={cursor}" if cursor else "")
        return await self._gateway_get(f"/v1/spm/requests{query}", "receipt list")

    async def _data_plane(
        self, method: str, path: str, what: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            try:
                response = await self._client.request(
                    method, f"{self._config.gateway_url.rstrip('/')}{path}", json=body
                )
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{what}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{what}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_json_response(response, what)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                await self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    async def _gateway_get(self, path: str, what: str) -> dict[str, Any]:
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            try:
                response = await self._client.get(f"{self._config.gateway_url.rstrip('/')}{path}")
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{what}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{what}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_json_response(response, what)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                await self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    # -- owner control, hand-off and operations (2026-12) -------------
    async def lesson_list(self, *, state: str = "pending", user_partition: str | None = None) -> dict[str, Any]:
        return await self.call("lesson_list", {"state": state, "user_partition": self._partition(user_partition)})

    async def lesson_propose(self, *, text: str, user_partition: str | None = None, applies_to: str = "",
                     evidence_ids: Sequence[str] = ()) -> dict[str, Any]:
        return await self.call("lesson_propose", {
            "text": text, "user_partition": self._partition(user_partition),
            "applies_to": applies_to, "evidence_ids": list(evidence_ids),
        })

    async def lesson_review(self, *, source_id: str, action: str, target_partition: str = "",
                      note: str = "") -> dict[str, Any]:
        return await self.call("lesson_review", {
            "source_id": source_id, "action": action,
            "target_partition": target_partition, "note": note,
        })

    async def session_commit(self, *, session_id: str, summary: str, turns: Sequence[dict[str, str]],
                        user_partition: str | None = None) -> dict[str, Any]:
        return await self.call("session_commit", {
            "session_id": session_id, "summary": summary, "turns": list(turns),
            "user_partition": self._partition(user_partition),
        })

    async def session_distill(self, *, summary_source_id: str, user_partition: str | None = None,
                         max_lessons: int = 5) -> dict[str, Any]:
        return await self.call("session_distill", {
            "summary_source_id": summary_source_id, "max_lessons": max_lessons,
            "user_partition": self._partition(user_partition),
        })

    async def skill_list(self, *, state: str = "published") -> dict[str, Any]:
        return await self.call("skill_list", {"state": state})

    async def skill_apply(self, *, source_id: str, inputs: Mapping[str, str] | None = None) -> dict[str, Any]:
        return await self.call("skill_apply", {"source_id": source_id, "inputs": dict(inputs or {})})

    async def skill_create(self, *, name: str, description: str, body: str,
                      user_partition: str | None = None) -> dict[str, Any]:
        return await self.call("skill_create", {
            "name": name, "description": description, "body": body,
            "user_partition": self._partition(user_partition),
        })

    async def skill_publish(self, *, source_id: str) -> dict[str, Any]:
        return await self.call("skill_publish", {"source_id": source_id})

    async def team_list(self) -> dict[str, Any]:
        return await self.call("team_list", {})

    async def team_create(self, *, name: str) -> dict[str, Any]:
        return await self.call("team_create", {"name": name})

    async def team_add_member(self, *, team_id: str, actor_id: str, role: str = "member") -> dict[str, Any]:
        return await self.call("team_member_add", {"team_id": team_id, "actor_id": actor_id, "role": role})

    async def team_add_partition(self, *, team_id: str, partition: str) -> dict[str, Any]:
        return await self.call("team_partition_add", {"team_id": team_id, "partition": partition})

    async def team_delete(self, *, team_id: str) -> dict[str, Any]:
        return await self.call("team_delete", {"team_id": team_id})

    async def agent_heartbeat(self, *, actor_id: str, status: str = "online") -> dict[str, Any]:
        return await self.call("agent_heartbeat", {"actor_id": actor_id, "status": status})

    async def agent_list(self) -> dict[str, Any]:
        return await self.call("agent_list", {})

    async def artifact_add(self, *, case: str, text: str, uri: str = "",
                       user_partition: str | None = None) -> dict[str, Any]:
        return await self.call("artifact_add", {
            "case": case, "text": text, "uri": uri, "user_partition": self._partition(user_partition),
        })

    async def case_timeline(self, *, case: str) -> dict[str, Any]:
        return await self.call("case_timeline", {"case": case})

    async def delegate_key(self, *, scopes: Sequence[str], user_partition: str | None = None,
                      ttl_seconds: int = 3600, depth: int = 1, team_id: str = "") -> dict[str, Any]:
        return await self.call("delegate_key", {
            "scopes": list(scopes), "user_partition": self._partition(user_partition),
            "ttl_seconds": ttl_seconds, "depth": depth, "team_id": team_id,
        })

    async def list_sources(
        self,
        *,
        state: str = "",
        limit: int = 50,
        offset: int = 0,
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        query = [f"limit={int(limit)}", f"offset={int(offset)}"]
        if state:
            query.append(f"state={state}")
        partition = self._partition(user_partition)
        if partition:
            query.append(f"user_partition={partition}")
        return await self._data_plane("GET", "/v2/sources?" + "&".join(query), "source list")

    async def edit_source(
        self, source_id: str, *, text: str | None = None, topic: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if text is not None:
            body["text"] = text
        if topic is not None:
            body["topic"] = topic
        return await self._data_plane("PATCH", f"/v2/sources/{source_id}", f"source {source_id}", body)

    async def feedback(
        self,
        source_id: str,
        *,
        useful: bool,
        note: str = "",
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        return await self._data_plane(
            "POST",
            "/v2/feedback",
            "feedback",
            {
                "source_id": source_id,
                "useful": useful,
                "note": note,
                "user_partition": self._partition(user_partition),
            },
        )

    async def export_partition(self, partition: str) -> dict[str, Any]:
        return await self._data_plane("POST", f"/v2/partitions/{partition}/export", "partition export")

    async def import_bundle(
        self, bundle: dict[str, Any], *, user_partition: str | None = None
    ) -> dict[str, Any]:
        return await self._data_plane(
            "POST",
            "/v2/import",
            "bundle import",
            {"bundle": bundle, "user_partition": self._partition(user_partition)},
        )

    async def wipe_partition(self, partition: str) -> dict[str, Any]:
        return await self._data_plane("POST", f"/v2/partitions/{partition}/wipe", "partition wipe")

    async def subscribe_events(self, url: str, events: Sequence[str]) -> dict[str, Any]:
        return await self._data_plane(
            "POST", "/v2/events/subscriptions", "event subscription", {"url": url, "events": list(events)}
        )

    async def list_event_subscriptions(self) -> dict[str, Any]:
        return await self._data_plane("GET", "/v2/events/subscriptions", "subscription list")

    async def unsubscribe_events(self, identifier: str) -> dict[str, Any]:
        return await self._data_plane("DELETE", f"/v2/events/subscriptions/{identifier}", "unsubscribe")

    async def usage(self) -> dict[str, Any]:
        return await self.call("usage", {})

    def _partition(self, override: str | None) -> str:
        return self._config.user_partition if override is None else override


class SPMMemoryClient:
    """Blocking client with the same surface and the same error taxonomy."""

    def __init__(
        self,
        config: SPMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Any = None,
    ) -> None:
        self._config = config
        self._sleep = sleep or _sleep_for
        self._counter = 0
        self._client = httpx.Client(
            timeout=httpx.Timeout(config.timeout_seconds),
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Accept": "application/json, text/event-stream",
                "User-Agent": config.user_agent,
            },
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SPMMemoryClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def call(self, tool: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            self._counter += 1
            try:
                response = self._client.post(
                    self._config.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": self._counter,
                        "method": "tools/call",
                        "params": {"name": tool, "arguments": dict(arguments)},
                    },
                )
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{tool}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{tool}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_response(response, tool)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    # The blocking surface mirrors the async one signature for signature, so a
    # caller can switch between them without re-reading the arguments. Passing
    # **kwargs straight through let the two drift (status() sent {} here and
    # {"source_ids": []} there), which a test caught.
    def remember(
        self,
        *,
        text: str,
        idempotency_key: str,
        source_id: str = "",
        topic: str = "general",
        source_timestamp: str = "",
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "remember",
            {
                "text": text,
                "idempotency_key": idempotency_key,
                "source_id": source_id,
                "topic": topic,
                "source_timestamp": source_timestamp,
                "user_partition": self._partition(user_partition),
            },
        )

    def recall(
        self,
        question: str,
        *,
        top_k: int = 20,
        depth: str | None = None,
        lane_policy: str | None = None,
        user_partition: str | None = None,
    ) -> RecallResult:
        arguments: dict[str, Any] = {
            "question": question,
            "top_k": top_k,
            "user_partition": self._partition(user_partition),
        }
        if depth:
            arguments["depth"] = depth
        if lane_policy:
            arguments["lane_policy"] = lane_policy
        return _to_recall(self.call("recall", arguments))

    def read(self, read_tokens: Sequence[str], *, user_partition: str | None = None) -> dict[str, Any]:
        return self.call(
            "read",
            {"read_tokens": list(read_tokens), "user_partition": self._partition(user_partition)},
        )

    def delete(self, *, source_id: str, idempotency_key: str) -> dict[str, Any]:
        return self.call("delete", {"source_id": source_id, "idempotency_key": idempotency_key})

    def status(self, *, source_ids: Sequence[str] = ()) -> dict[str, Any]:
        return self.call("status", {"source_ids": list(source_ids)})

    def get_receipt(self, receipt_id: str) -> RequestReceipt:
        """Fetch the gateway's receipt for one request (needs the receipt:read scope)."""
        return _to_receipt(self._gateway_get(f"/v1/spm/requests/{receipt_id}", f"receipt {receipt_id}"))

    def list_receipts(self, *, cursor: str | None = None, limit: int = 50) -> dict[str, Any]:
        query = f"?limit={int(limit)}" + (f"&cursor={cursor}" if cursor else "")
        return self._gateway_get(f"/v1/spm/requests{query}", "receipt list")

    def _data_plane(
        self, method: str, path: str, what: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Call the REST data plane (`/v2`), which the MCP tools wrap.

        Same retry and error mapping as the tool calls; the endpoints here are
        the ones with no MCP counterpart (source edits, feedback, partition
        export/wipe, event subscriptions).
        """
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            try:
                response = self._client.request(
                    method, f"{self._config.gateway_url.rstrip('/')}{path}", json=body
                )
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{what}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{what}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_json_response(response, what)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    def list_sources(
        self,
        *,
        state: str = "",
        limit: int = 50,
        offset: int = 0,
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        """Live sources in scope, with `state` and the capture `origin`."""
        query = [f"limit={int(limit)}", f"offset={int(offset)}"]
        if state:
            query.append(f"state={state}")
        partition = self._partition(user_partition)
        if partition:
            query.append(f"user_partition={partition}")
        return self._data_plane("GET", "/v2/sources?" + "&".join(query), "source list")

    def edit_source(
        self, source_id: str, *, text: str | None = None, topic: str | None = None
    ) -> dict[str, Any]:
        """Correct a source in place; the previous body stays as a version."""
        body: dict[str, Any] = {}
        if text is not None:
            body["text"] = text
        if topic is not None:
            body["topic"] = topic
        return self._data_plane("PATCH", f"/v2/sources/{source_id}", f"source {source_id}", body)

    def feedback(
        self,
        source_id: str,
        *,
        useful: bool,
        note: str = "",
        user_partition: str | None = None,
    ) -> dict[str, Any]:
        """Record whether an evidence item helped."""
        return self._data_plane(
            "POST",
            "/v2/feedback",
            "feedback",
            {
                "source_id": source_id,
                "useful": useful,
                "note": note,
                "user_partition": self._partition(user_partition),
            },
        )

    def export_partition(self, partition: str) -> dict[str, Any]:
        """Export every source in one partition as a checksummed bundle."""
        return self._data_plane("POST", f"/v2/partitions/{partition}/export", "partition export")

    def import_bundle(self, bundle: dict[str, Any], *, user_partition: str | None = None) -> dict[str, Any]:
        """Load an export bundle; ids get a tag so a re-import is safe."""
        return self._data_plane(
            "POST",
            "/v2/import",
            "bundle import",
            {"bundle": bundle, "user_partition": self._partition(user_partition)},
        )

    def wipe_partition(self, partition: str) -> dict[str, Any]:
        """Delete every source in one partition, leaving siblings alone."""
        return self._data_plane("POST", f"/v2/partitions/{partition}/wipe", "partition wipe")

    def subscribe_events(self, url: str, events: Sequence[str]) -> dict[str, Any]:
        """Subscribe a webhook to lifecycle events (needs `audit`)."""
        return self._data_plane(
            "POST", "/v2/events/subscriptions", "event subscription", {"url": url, "events": list(events)}
        )

    def list_event_subscriptions(self) -> dict[str, Any]:
        return self._data_plane("GET", "/v2/events/subscriptions", "subscription list")

    def unsubscribe_events(self, identifier: str) -> dict[str, Any]:
        return self._data_plane("DELETE", f"/v2/events/subscriptions/{identifier}", "unsubscribe")

    def _gateway_get(self, path: str, what: str) -> dict[str, Any]:
        last: SPMError | None = None
        for attempt in range(self._config.max_attempts):
            try:
                response = self._client.get(f"{self._config.gateway_url.rstrip('/')}{path}")
            except httpx.TimeoutException as exc:
                last = SPMError("timeout", f"{what}: request timed out")
                last.__cause__ = exc
            except httpx.HTTPError as exc:
                last = SPMError("unavailable", f"{what}: transport failure {type(exc).__name__}")
                last.__cause__ = exc
            else:
                try:
                    return decode_json_response(response, what)
                except SPMError as error:
                    if error.category not in RETRYABLE_CATEGORIES:
                        raise
                    last = error
            if attempt + 1 < self._config.max_attempts:
                self._sleep(attempt, self._config, last.retry_after if last else None)
        assert last is not None
        raise last

    # -- owner control, hand-off and operations (2026-12) -------------
    def lesson_list(self, *, state: str = "pending", user_partition: str | None = None) -> dict[str, Any]:
        return self.call("lesson_list", {"state": state, "user_partition": self._partition(user_partition)})

    def lesson_propose(self, *, text: str, user_partition: str | None = None, applies_to: str = "",
                     evidence_ids: Sequence[str] = ()) -> dict[str, Any]:
        return self.call("lesson_propose", {
            "text": text, "user_partition": self._partition(user_partition),
            "applies_to": applies_to, "evidence_ids": list(evidence_ids),
        })

    def lesson_review(self, *, source_id: str, action: str, target_partition: str = "",
                      note: str = "") -> dict[str, Any]:
        return self.call("lesson_review", {
            "source_id": source_id, "action": action,
            "target_partition": target_partition, "note": note,
        })

    def session_commit(self, *, session_id: str, summary: str, turns: Sequence[dict[str, str]],
                        user_partition: str | None = None) -> dict[str, Any]:
        return self.call("session_commit", {
            "session_id": session_id, "summary": summary, "turns": list(turns),
            "user_partition": self._partition(user_partition),
        })

    def session_distill(self, *, summary_source_id: str, user_partition: str | None = None,
                         max_lessons: int = 5) -> dict[str, Any]:
        return self.call("session_distill", {
            "summary_source_id": summary_source_id, "max_lessons": max_lessons,
            "user_partition": self._partition(user_partition),
        })

    def skill_list(self, *, state: str = "published") -> dict[str, Any]:
        return self.call("skill_list", {"state": state})

    def skill_apply(self, *, source_id: str, inputs: Mapping[str, str] | None = None) -> dict[str, Any]:
        return self.call("skill_apply", {"source_id": source_id, "inputs": dict(inputs or {})})

    def skill_create(self, *, name: str, description: str, body: str,
                      user_partition: str | None = None) -> dict[str, Any]:
        return self.call("skill_create", {
            "name": name, "description": description, "body": body,
            "user_partition": self._partition(user_partition),
        })

    def skill_publish(self, *, source_id: str) -> dict[str, Any]:
        return self.call("skill_publish", {"source_id": source_id})

    def team_list(self) -> dict[str, Any]:
        return self.call("team_list", {})

    def team_create(self, *, name: str) -> dict[str, Any]:
        return self.call("team_create", {"name": name})

    def team_add_member(self, *, team_id: str, actor_id: str, role: str = "member") -> dict[str, Any]:
        return self.call("team_member_add", {"team_id": team_id, "actor_id": actor_id, "role": role})

    def team_add_partition(self, *, team_id: str, partition: str) -> dict[str, Any]:
        return self.call("team_partition_add", {"team_id": team_id, "partition": partition})

    def team_delete(self, *, team_id: str) -> dict[str, Any]:
        return self.call("team_delete", {"team_id": team_id})

    def agent_heartbeat(self, *, actor_id: str, status: str = "online") -> dict[str, Any]:
        return self.call("agent_heartbeat", {"actor_id": actor_id, "status": status})

    def agent_list(self) -> dict[str, Any]:
        return self.call("agent_list", {})

    def artifact_add(self, *, case: str, text: str, uri: str = "",
                       user_partition: str | None = None) -> dict[str, Any]:
        return self.call("artifact_add", {
            "case": case, "text": text, "uri": uri, "user_partition": self._partition(user_partition),
        })

    def case_timeline(self, *, case: str) -> dict[str, Any]:
        return self.call("case_timeline", {"case": case})

    def delegate_key(self, *, scopes: Sequence[str], user_partition: str | None = None,
                      ttl_seconds: int = 3600, depth: int = 1, team_id: str = "") -> dict[str, Any]:
        return self.call("delegate_key", {
            "scopes": list(scopes), "user_partition": self._partition(user_partition),
            "ttl_seconds": ttl_seconds, "depth": depth, "team_id": team_id,
        })

    def usage(self) -> dict[str, Any]:
        return self.call("usage", {})

    def _partition(self, override: str | None) -> str:
        return self._config.user_partition if override is None else override
