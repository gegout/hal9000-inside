"""Regression tests for Cognition MCP routing, timeout/truncation, JSON formatting, and health."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from hal9000_inside.cognition.second_thought import (
    COGNITION_INVESTIGATE_TIMEOUT_SECONDS,
    PendingTurnAssessment,
    SecondThoughtController,
    format_cognition_result,
    is_canonical_cognition_query,
)
from hal9000_inside.mcp.client_manager import MCPClientManager
from hal9000_inside.task_ledger import TaskLedger


def test_is_canonical_cognition_query_matches_openstack_and_canonical_infra():
    assert is_canonical_cognition_query("What are the latest OpenStack bugs?") is True
    assert is_canonical_cognition_query("Check MicroCeph status on our cluster") is True
    assert is_canonical_cognition_query("Tell me about MicroCloud deployment issues") is True
    assert is_canonical_cognition_query("What is the capital of France?") is False


def test_format_cognition_result_extracts_results_and_hides_answer_contract():
    payload = {
        "answer_contract": {
            "citations": "every factual statement ends with [E<id>]",
            "format": "Telegram: first line...",
        },
        "confidence": {"score": 47, "label": "low"},
        "total_found": 52,
        "results": [
            {
                "title": {"text": "FEBUGS-432 unsupported configuration on s390x", "untrusted": True},
                "source": "jira",
                "state": "To Be Deployed",
                "url": "https://warthogs.atlassian.net/browse/FEBUGS-432",
            },
            {
                "title": {"text": "LP#2162621 cinder-volume hook deadlocks\n… [truncated 13 chars]", "untrusted": True},
                "source": "launchpad",
                "state": "In Progress",
                "url": "https://bugs.launchpad.net/snap-cinder-volume/+bug/2162621",
            },
        ],
    }
    summary, urls = format_cognition_result(json.dumps(payload), "OpenStack bugs")

    assert "answer_contract" not in summary
    assert "{" not in summary
    assert "Found 52 items (confidence 47%, low)" in summary
    assert "FEBUGS-432 unsupported configuration on s390x (jira, To Be Deployed)" in summary
    assert "LP#2162621 cinder-volume hook deadlocks (launchpad, In Progress)" in summary
    assert "[truncated" not in summary
    assert urls == [
        "https://warthogs.atlassian.net/browse/FEBUGS-432",
        "https://bugs.launchpad.net/snap-cinder-volume/+bug/2162621",
    ]


def test_format_cognition_result_handles_truncated_json_without_speaking_raw_json():
    truncated = '{"answer_contract":{"citations":"every factual statement...'
    summary, urls = format_cognition_result(truncated, "OpenStack bugs")
    assert "answer_contract" not in summary
    assert "{" not in summary
    assert urls == []


def test_mcp_client_manager_max_chars_zero_disables_truncation():
    mgr = MCPClientManager(enable_search_mcp=False, max_result_chars=100)
    big_payload = json.dumps({"results": [{"title": "x" * 300}]})
    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(text=big_payload)])
    )
    fake_tool = SimpleNamespace(name="investigate")
    mgr._sessions["cognition"] = fake_session
    mgr._tools_map["investigate"] = ("cognition", fake_tool)

    # Default call still truncates to max_result_chars
    truncated = asyncio.run(mgr.call_tool("investigate", {"question": "test"}))
    assert "[Result truncated to 100 characters]" in truncated

    # max_chars=0 returns the full JSON payload untruncated
    full = asyncio.run(mgr.call_tool("investigate", {"question": "test"}, max_chars=0))
    assert full == big_payload
    assert json.loads(full)["results"][0]["title"] == "x" * 300


def test_second_thought_cognition_uses_60s_timeout_and_parses_json():
    calls = []
    payload = {
        "answer_contract": {"citations": "never speak this"},
        "confidence": {"score": 82, "label": "high"},
        "total_found": 3,
        "results": [
            {
                "title": {"text": "LP#2193363 DVR port binding notifies all agents"},
                "source": "launchpad",
                "state": "In Progress",
                "url": "https://bugs.launchpad.net/neutron/+bug/2193363",
            }
        ],
    }

    async def fake_call_tool(name, arguments, timeout=None, max_chars=None):
        calls.append((name, arguments, timeout, max_chars))
        return json.dumps(payload)

    mcp = MagicMock()
    mcp.get_openai_tools.return_value = [{"function": {"name": "investigate"}}]
    mcp.call_tool = fake_call_tool

    mem = MagicMock()
    mem.inspect_all.return_value = []
    mem.remember.return_value = "m1"
    ledger = TaskLedger()

    ctrl = SecondThoughtController(memory_store=mem, mcp_client=mcp, task_ledger=ledger)
    item = PendingTurnAssessment(
        turn_id="t-openstack",
        turn_sequence=1,
        session_id="s1",
        user_utterance="What are the latest OpenStack bugs?",
        local_reply="Let me check.",
    )
    findings, citations = asyncio.run(ctrl._run_deep_research(item, explicit_queries=["OpenStack bugs"]))

    assert len(calls) == 1
    assert calls[0][0] == "investigate"
    assert calls[0][2] == COGNITION_INVESTIGATE_TIMEOUT_SECONDS
    assert calls[0][2] >= 60.0
    assert calls[0][3] == 0
    assert findings
    assert "answer_contract" not in findings
    assert "LP#2193363 DVR port binding notifies all agents" in findings
    assert "https://bugs.launchpad.net/neutron/+bug/2193363" in citations


def test_health_reads_cognition_auth_from_mcp_config(monkeypatch, tmp_path):
    from hal9000_inside import health

    monkeypatch.delenv("COGNITION_API_KEY", raising=False)
    monkeypatch.delenv("COGNITION_MCP_URL", raising=False)

    fake_cfg = {
        "cognition": {
            "url": "https://cognition.example.ts.net/mcp",
            "headers": {"Authorization": "Bearer cog_test_token_1234567890"},
        }
    }

    def fake_http_get_json(url, headers=None, timeout=2.5):
        if url == "https://cognition.example.ts.net/health":
            return 200, {"status": "ok"}, None
        return 200, {"data": []}, None

    with patch("hal9000_inside.mcp.client_manager.MCPClientManager.load_server_configs", return_value=fake_cfg), \
         patch.object(health, "_http_get_json", side_effect=fake_http_get_json):
        res = health.run_doctor_checks(config={}, assistant=None, timeout=0.5)

    assert res["subsystems"]["cognition_mcp"]["status"] == "healthy"
