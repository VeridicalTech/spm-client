import asyncio

import httpx

from spm_client.memory import AsyncSPMMemoryClient, SPMConfig

CONFIG = SPMConfig(api_key="spm_live_test", mcp_url="https://memory.test/mcp", max_attempts=2)


def test_async_client_retries_a_rate_limit_with_its_own_sleep():
    """The default sleep must be awaitable; the sync helper is not."""

    calls = {"n": 0}

    async def counted(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"ok": True}}}
        )

    async def run():
        # No sleep= argument: exercises the default path that raised TypeError.
        async with AsyncSPMMemoryClient(CONFIG, transport=httpx.MockTransport(counted)) as client:
            return await client.call("recall", {"question": "q"})

    assert asyncio.run(run()) == {"ok": True}


def test_sync_client_still_uses_the_sync_sleep():
    from spm_client.memory import SPMMemoryClient

    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429) if calls["n"] == 1 else httpx.Response(
            200, json={"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"ok": True}}}
        )

    client = SPMMemoryClient(CONFIG, transport=httpx.MockTransport(handler), sleep=lambda *_: None)
    assert client.call("recall", {"question": "q"}) == {"ok": True}
    assert calls["n"] == 2
