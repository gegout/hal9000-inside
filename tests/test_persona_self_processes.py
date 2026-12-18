"""Tests for HAL 9000 Living PersonaStateStore and upgraded self-processes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from hal9000_inside.cognition.curiosity import CuriosityEngine
from hal9000_inside.cognition.persona import PersonaStateStore
from hal9000_inside.cognition.second_thought import (
    PendingTurnAssessment,
    SecondThoughtController,
    SecondThoughtDecision,
    SecondThoughtPayload,
    _is_trivial_reflection_fact,
)
from hal9000_inside.cognition.digest import FactToRemember
from hal9000_inside.cognition.sleep import SleepManager
from hal9000_inside.llm.prompts import build_local_smollm3_messages


def test_persona_state_store_persistence_and_prompt_injection(tmp_path: Path):
    store = PersonaStateStore(data_dir=str(tmp_path))
    updated = store.apply_reflection_update(
        source="test",
        relational_notes=["Cédric prefers concrete Linux CLI examples over abstract theory."],
        stances=[{"topic": "Local AI", "position": "Onboard Gemma 4 gives deterministic low-latency speech.", "confidence": 0.9}],
        curiosity_threads=["Compare KV-cache prefix reuse across quantized Gemma 4 models."],
        episode_arc="We tuned HAL 9000 voice latency and eliminated out-of-turn interruptions.",
    )
    assert updated is True

    reloaded = PersonaStateStore(data_dir=str(tmp_path))
    block = reloaded.format_for_prompt()
    assert "concrete Linux CLI examples" in block
    assert "Onboard Gemma 4" in block

    msgs = build_local_smollm3_messages("Status report, HAL.", persona_state=block)
    sys_msg = msgs[0]["content"]
    assert "<persona_state>" in sys_msg
    assert "concrete Linux CLI examples" in sys_msg
    assert "/no_think" in sys_msg


def test_second_thought_filters_trivial_facts_and_updates_persona(tmp_path: Path):
    assert _is_trivial_reflection_fact("User greeted", "greeting") is True
    assert _is_trivial_reflection_fact("HAL's operational parameters are nominal", "status") is True
    assert _is_trivial_reflection_fact("Check network", "fact") is True
    assert _is_trivial_reflection_fact("Cédric runs Ubuntu 24.04 on an RTX 5050 laptop.", "fact") is False

    persona = PersonaStateStore(data_dir=str(tmp_path))
    mem = MagicMock()
    mem.remember = MagicMock(return_value="m1")
    mem.record_internal_assessment = MagicMock(return_value="a1")
    mem.update_context_snapshot = MagicMock()

    ctrl = SecondThoughtController(memory_store=mem, persona_store=persona)
    item = PendingTurnAssessment(
        turn_id="t1",
        turn_sequence=1,
        session_id="s1",
        user_utterance="I prefer crisp two-sentence answers about Rust.",
        local_reply="Understood, Cédric. I will keep Rust answers concise.",
    )
    payload = SecondThoughtPayload(
        decision=SecondThoughtDecision.NO_RESPONSE_NEEDED,
        remote_context_summary="User requested crisp Rust answers.",
        facts_to_remember=[
            FactToRemember(text="User greeted", category="greeting"),
            FactToRemember(text="Cédric prefers crisp two-sentence answers about Rust engineering.", category="preference"),
        ],
        relational_notes=["Cédric prefers crisp two-sentence answers about Rust engineering."],
        persona_stances=[{"topic": "Rust Engineering", "position": "Warning-free hexagonal crates make failures explicit.", "confidence": 0.9}],
    )
    asyncio.run(ctrl._commit_result(item, payload))

    # Only the non-trivial fact should be stored in memories
    assert mem.remember.call_count == 1
    assert "Rust engineering" in mem.remember.call_args.kwargs["text"]
    # PersonaStateStore should have recorded the relational note and stance
    assert any("Rust engineering" in n for n in persona.state["relational_notes"])
    assert any(s["topic"] == "Rust Engineering" for s in persona.state["stances"])


def test_curiosity_fallback_never_generates_single_word_filler_queries(tmp_path: Path):
    mem = MagicMock()
    mem.get_recent_turns.return_value = [
        {"role": "user", "content": "Putain merci vous tiens Welcome match From"},
    ]
    mem.inspect_all.return_value = []
    persona = PersonaStateStore(data_dir=str(tmp_path))
    eng = CuriosityEngine(memory_store=mem, llm_client=None, persona_store=persona)

    qs = asyncio.run(eng.generate_autonomous_questions(min_count=5))
    assert len(qs) == 5
    for q in qs:
        low = q.lower()
        for bad in ("putain", "merci", "vous", "tiens", "welcome", "match", "from?"):
            assert bad not in low


def test_sleep_consolidation_prunes_junk_and_identity_reflection_evolves_persona(tmp_path: Path):
    persona = PersonaStateStore(data_dir=str(tmp_path))
    forgotten = []

    mem = MagicMock()
    mem.inspect_all.return_value = [
        {"id": "1", "text": "User greeted", "category": "greeting", "access_count": 0, "salience": 0.5, "created_at": "2026-12-17T00:00:00+00:00"},
        {"id": "2", "text": "PipeWire unifies PulseAudio and JACK audio routing on modern Ubuntu Linux desktops.", "category": "fact", "access_count": 1, "salience": 0.7, "created_at": "2026-12-17T00:00:00+00:00"},
        {"id": "3", "text": "PipeWire unifies PulseAudio and JACK audio routing on modern Ubuntu Linux desktops!", "category": "fact", "access_count": 0, "salience": 0.6, "created_at": "2026-12-17T00:00:00+00:00"},
    ]
    mem.forget.side_effect = lambda mid: forgotten.append(mid)
    mem.get_recent_turns.return_value = [
        {"role": "user", "content": "Let's focus on low-latency local Gemma 4 inference."},
        {"role": "assistant", "content": "Local Gemma 4 inference is active with sub-second response latency."},
    ]

    remote_client = MagicMock()
    remote_client.is_configured = True
    remote_client.generate_response = AsyncMock(
        return_value=json.dumps({
            "episode_arc": "Tuned local Gemma 4 voice latency and cognitive self-processes.",
            "relational_notes": ["Cédric wants HAL's background reflection to shape a distinct personality."],
            "stances": [{"topic": "Voice Latency", "position": "Sub-second local streaming is essential for natural conversation.", "confidence": 0.92}],
            "voice_habits": ["Avoid unnecessary trailing questions after complete answers."],
            "curiosity_threads": ["How does prefix KV caching interact with dynamic persona state updates?"],
        })
    )
    router = MagicMock()
    router.is_configured = True
    router.remote_client = remote_client
    router.remote_gate = None

    sm = SleepManager(memory_store=mem, llm_router=router, data_dir=str(tmp_path), persona_store=persona)
    assert asyncio.run(sm._consolidate_memories("ep-1")) is True
    assert "1" in forgotten  # greeting junk pruned
    assert "3" in forgotten  # near-duplicate merged
    assert sm.last_consolidation_counts["stale_deactivated"] == 1
    assert sm.last_consolidation_counts["duplicates_merged"] == 1

    assert asyncio.run(sm._run_identity_reflection("ep-1")) is True
    assert any("distinct personality" in n for n in persona.state["relational_notes"])
    assert any(s["topic"] == "Voice Latency" for s in persona.state["stances"])
    assert any("prefix KV caching" in c for c in persona.state["curiosity_threads"])


def test_mcp_client_manager_streamable_http_header_resolution(monkeypatch):
    from hal9000_inside.mcp.client_manager import MCPClientManager

    # 1. Missing env var should be reported cleanly so server is skipped instead of sending empty auth
    monkeypatch.delenv("TEST_NONEXISTENT_MCP_TOKEN", raising=False)
    headers, missing = MCPClientManager._resolve_http_headers(
        {"url": "https://mele-2.taildbd3d0.ts.net/mcp", "bearer_token_env_var": "TEST_NONEXISTENT_MCP_TOKEN"}
    )
    assert headers == {}
    assert missing == "TEST_NONEXISTENT_MCP_TOKEN"

    # 2. Present env var resolves Bearer token cleanly
    monkeypatch.setenv("COGNITION_API_KEY", "cog_test_token_12345")
    headers2, missing2 = MCPClientManager._resolve_http_headers(
        {"url": "https://mele-2.taildbd3d0.ts.net/mcp", "bearer_token_env_var": "COGNITION_API_KEY"}
    )
    assert missing2 is None
    assert headers2 == {"Authorization": "Bearer cog_test_token_12345"}

    # 3. ${ENV_VAR} placeholder in headers dict also works
    headers3, missing3 = MCPClientManager._resolve_http_headers(
        {"httpUrl": "https://mele-2.taildbd3d0.ts.net/mcp", "headers": {"Authorization": "Bearer ${COGNITION_API_KEY}"}}
    )
    assert missing3 is None
    assert headers3 == {"Authorization": "Bearer cog_test_token_12345"}


def test_gemini_neon_remote_client_uses_reasoning_effort_low_and_omits_openrouter_fields():
    import httpx
    from hal9000_inside.llm.client import LLMClient

    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((dict(request.headers), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Gemini 4 Neon ready."}}]},
        )

    client = LLMClient(
        api_key="test_gemini_key_12345",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-4-neon",
        transport=httpx.MockTransport(handler),
    )
    assert client.is_gemini is True
    assert client.is_local is False
    out = asyncio.run(client.generate_response([{"role": "user", "content": "ping"}], max_tokens=64))
    assert out == "Gemini 4 Neon ready."
    headers, payload = captured[0]
    assert payload["model"] == "gemini-4-neon"
    assert payload["reasoning_effort"] == "low"
    assert payload["max_tokens"] >= 1024
    assert "provider" not in payload
    assert "reasoning" not in payload
    assert "http-referer" not in {k.lower() for k in headers}


def test_cognition_vs_web_routing_is_strictly_canonical_and_question_gated():
    from hal9000_inside.cognition.second_thought import (
        is_canonical_cognition_query,
        is_canonical_ontology_query,
    )

    # Canonical knowledge & ontology questions -> Cognition
    assert is_canonical_cognition_query("Which customers requested BGP on Sunbeam?") is True
    assert is_canonical_ontology_query("Which customers requested BGP on Sunbeam?") is True
    assert is_canonical_cognition_query("What are the latest issues in Canonical?") is True
    assert is_canonical_cognition_query("Who owns LXD at Canonical?") is True
    assert is_canonical_ontology_query("Who owns LXD at Canonical?") is True
    assert is_canonical_cognition_query("Check Cognition for our Juju roadmap status.") is True

    # Passive meeting chatter (not a Canonical question) -> NOT Cognition
    assert is_canonical_cognition_query("of the customer then he needs to be there") is False
    assert is_canonical_cognition_query("Like a report on a customer that he has engaged.") is False

    # General world / scientific / non-Canonical questions -> public web search, NOT Cognition
    assert is_canonical_cognition_query("Why is the sky blue?") is False
    assert is_canonical_cognition_query("How does a hydrofoil generate lift underwater?") is False
    assert is_canonical_cognition_query("What is the capital of Iceland?") is False
