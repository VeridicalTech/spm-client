"""The owner-control and hand-off tools map to the hosted MCP tool names."""

import json

import httpx
import pytest

from spm_client.memory import AsyncSPMMemoryClient, SPMConfig, SPMMemoryClient

CONFIG = SPMConfig(api_key="k", user_partition="proj")


def _handler(seen: list[dict]):
    def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload["params"])
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"ok": True}}})

    return handle


def test_lesson_and_session_tools_carry_partition():
    seen: list[dict] = []
    with SPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        client.lesson_propose(text="经验", applies_to="proj")
        client.lesson_review(source_id="lesson_1", action="promote", note="ok")
        client.session_commit(session_id="s1", summary="sum", turns=[{"role": "user", "text": "q"}])
        client.session_distill(summary_source_id="sess_1", max_lessons=2)

    assert [item["name"] for item in seen] == [
        "lesson_propose",
        "lesson_review",
        "session_commit",
        "session_distill",
    ]
    assert seen[0]["arguments"]["user_partition"] == "proj"
    assert seen[1]["arguments"]["action"] == "promote"
    assert seen[3]["arguments"]["max_lessons"] == 2


def test_skill_team_and_delegation_tools():
    seen: list[dict] = []
    with SPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        client.skill_apply(source_id="skill_1", inputs={"owner": "wang"})
        client.team_add_member(team_id="team_1", actor_id="a", role="reviewer")
        client.team_add_partition(team_id="team_1", partition="proj")
        client.team_delete(team_id="team_1")
        client.delegate_key(scopes=["recall"], team_id="team_1", ttl_seconds=120)
        client.usage()

    names = [item["name"] for item in seen]
    assert names == ["skill_apply", "team_member_add", "team_partition_add", "team_delete", "delegate_key", "usage"]
    assert seen[0]["arguments"]["inputs"] == {"owner": "wang"}
    assert seen[4]["arguments"]["ttl_seconds"] == 120


@pytest.mark.asyncio
async def test_async_client_mirrors_the_new_tools():
    seen: list[dict] = []
    async with AsyncSPMMemoryClient(CONFIG, transport=httpx.MockTransport(_handler(seen))) as client:
        await client.agent_heartbeat(actor_id="a", status="working")
        await client.case_timeline(case="case-1")
        await client.team_delete(team_id="team_1")

    assert [item["name"] for item in seen] == ["agent_heartbeat", "case_timeline", "team_delete"]
    assert seen[1]["arguments"]["case"] == "case-1"
