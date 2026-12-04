"""REST data-plane helpers: the endpoints with no MCP counterpart."""

import json

import httpx
import pytest

from spm_client.memory import AsyncSPMMemoryClient, SPMConfig, SPMMemoryClient

CONFIG = SPMConfig(api_key="k", user_partition="proj")


def _handler(seen: list[tuple[str, str, dict]]):
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path + ("?" + request.url.query.decode() if request.url.query else ""), body))
        return httpx.Response(200, json={"ok": True})

    return handle


def test_source_listing_edit_and_feedback_carry_the_partition():
    seen: list[tuple[str, str, dict]] = []
    with SPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        client.list_sources(state="active")
        client.edit_source("src-1", text="fixed")
        client.feedback("src-1", useful=True, note="helped")

    assert seen[0][0] == "GET"
    assert seen[0][1] == "/v2/sources?limit=50&offset=0&state=active&user_partition=proj"
    assert seen[1] == ("PATCH", "/v2/sources/src-1", {"text": "fixed"})
    assert seen[2][0] == "POST" and seen[2][1] == "/v2/feedback"
    assert seen[2][2]["useful"] is True and seen[2][2]["user_partition"] == "proj"


def test_partition_move_and_event_subscriptions():
    seen: list[tuple[str, str, dict]] = []
    with SPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        client.export_partition("proj")
        client.import_bundle({"format": "spm.bundle/v1", "sources": [], "checksum": "c"})
        client.wipe_partition("proj")
        client.subscribe_events("https://hooks.test/x", ["recall"])
        client.list_event_subscriptions()
        client.unsubscribe_events("sub-1")

    assert [item[:2] for item in seen] == [
        ("POST", "/v2/partitions/proj/export"),
        ("POST", "/v2/import"),
        ("POST", "/v2/partitions/proj/wipe"),
        ("POST", "/v2/events/subscriptions"),
        ("GET", "/v2/events/subscriptions"),
        ("DELETE", "/v2/events/subscriptions/sub-1"),
    ]
    assert seen[1][2]["user_partition"] == "proj"
    assert seen[3][2] == {"url": "https://hooks.test/x", "events": ["recall"]}


@pytest.mark.asyncio
async def test_async_client_uses_the_same_data_plane_surface():
    seen: list[tuple[str, str, dict]] = []
    async with AsyncSPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        await client.list_sources()
        await client.edit_source("src-2", topic="billing")

    assert seen[0][0] == "GET" and "user_partition=proj" in seen[0][1]
    assert seen[1] == ("PATCH", "/v2/sources/src-2", {"topic": "billing"})


def test_data_plane_error_is_mapped_and_not_retried_on_4xx():
    calls = {"n": 0}

    def handle(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, json={"detail": {"code": "SOURCE_NOT_FOUND"}})

    with SPMMemoryClient(CONFIG, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(Exception) as excinfo:
            client.edit_source("missing", text="x")

    assert calls["n"] == 1
    assert getattr(excinfo.value, "category", "") in {"not_found", "invalid", "denied"}
