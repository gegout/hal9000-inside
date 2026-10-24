from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from hal9000_inside.cognition.context_summaries import (
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_REMOTE_CONTEXT,
    MAX_CONTEXT_SUMMARY_TOKENS,
    ContextSummaryManager,
    compress_to_token_budget,
)
from hal9000_inside.cognition.second_thought import (
    PendingTurnAssessment,
    RemoteCallGate,
    SecondThoughtController,
    SecondThoughtDecision,
)
from hal9000_inside.cognition.sleep import SleepBudget, SleepManager
from hal9000_inside.llm.prompts import build_local_smollm3_messages
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.speech_norm import (
    finalize_complete_sentences,
    strip_reasoning_delimiters,
    validate_substantive_local_answer,
)
from hal9000_inside.task_ledger import TaskExecutionStatus, TaskLedger
from tests.fakes.fake_embedder import FakeEmbedder


class FakeRemoteReflectionLLM:
    def __init__(self, responses: List[Dict[str, Any]], delay_s: float = 0.0) -> None:
        self.model = "openrouter/test-reflection-model"
        self.responses = list(responses)
        self.delay_s = delay_s
        self.calls: List[List[Dict[str, Any]]] = []

    async def generate_response(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        self.calls.append(messages)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.responses:
            payload = self.responses.pop(0)
        else:
            payload = {
                "decision": "NO_RESPONSE_NEEDED",
                "remote_context_summary": "Continuing dialogue with Cédric.",
                "spoken_followup": None,
            }
        return json.dumps(payload)


def test_stage3_segregated_internal_assessments_and_no_reasoning_leakage(tmp_path: Path) -> None:
    """Stage 3: Verify instant_thought and second_thought are stored in internal_assessments,
    never in turns or semantic memories, and reasoning delimiters are stripped."""
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    try:
        turn_id = store.record_turn("user", "What is our local inference engine?", session_id="s1")
        asst_id = store.record_turn("assistant", "We run SmolLM3 locally via llama-server.", session_id="s1")
        assert turn_id != asst_id

        # Record instant_thought and second_thought
        ia_1 = store.record_internal_assessment(
            turn_id=turn_id,
            session_id="s1",
            kind="instant_thought",
            decision="LOCAL_ANSWERED",
            model_id="smollm3-3b",
            payload={"active_topic": "local inference", "style_preference": "concise"},
        )
        ia_2 = store.record_internal_assessment(
            turn_id=turn_id,
            session_id="s1",
            kind="second_thought",
            decision="NO_RESPONSE_NEEDED",
            model_id="openrouter/gemini-2.5-flash-lite",
            payload={"remote_context_summary": "Topic: local SmolLM3 inference on System76."},
        )
        assert ia_1 and ia_2

        # Verify internal assessments are queryable by kind and never leak into turns or memories
        instant_list = store.get_internal_assessments(kind="instant_thought", turn_id=turn_id)
        second_list = store.get_internal_assessments(kind="second_thought", turn_id=turn_id)
        assert len(instant_list) == 1
        assert instant_list[0]["payload"]["active_topic"] == "local inference"
        assert len(second_list) == 1
        assert second_list[0]["decision"] == "NO_RESPONSE_NEEDED"

        recent_turns = store.get_recent_turns(limit=10, session_id="s1")
        assert len(recent_turns) == 2
        for t in recent_turns:
            assert "LOCAL_ANSWERED" not in t["content"]
            assert "NO_RESPONSE_NEEDED" not in t["content"]

        assert len(store.inspect_all()) == 0

        # Verify strip_reasoning_delimiters removes <think> blocks and /no_think tags cleanly
        raw_with_think = "<think>\n hidden internal reasoning \n</think>\n\n/no_think\nWe run SmolLM3-3B locally."
        cleaned, extracted = strip_reasoning_delimiters(raw_with_think)
        assert extracted is not None and "hidden internal reasoning" in extracted
        assert "<think>" not in cleaned
        assert "/no_think" not in cleaned
        assert cleaned == "We run SmolLM3-3B locally."
    finally:
        store.close()


def test_stage4_bounded_context_summaries_token_budget_persistence_and_purge(tmp_path: Path) -> None:
    """Stage 4: Verify remote_context and local_context stay <=64 tokens, end at complete clauses,
    persist across restarts, keep previous snapshot on invalid update, and purge on correct()/forget()."""
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    try:
        mgr = ContextSummaryManager(memory_store=store, max_tokens=64)

        # Oversized 150-word update must be compressed to <= 64 tokens and end cleanly
        huge_summary = (
            "Cédric is planning a diving trip in Cancun with deep reef exploration. "
            "He prefers Intel CPU and Intel Vulkan GPU acceleration on his System76 laptop without NVIDIA dependencies. "
            "We also discussed wingfoil wind thresholds, meditation breathing cadence, product strategy roadmaps, "
            "and bounded memory consolidation during sleep mode across multiple extended sessions. "
        ) * 3

        r_snap = mgr.update_remote_context(huge_summary, source_turn_id="t-100")
        assert 0 < r_snap.token_count <= MAX_CONTEXT_SUMMARY_TOKENS
        assert r_snap.summary_text[-1] in ".!?"

        l_snap = mgr.synthesize_local_context(
            user_utterance="I am planning a diving trip in Cancun.",
            local_reply="I have noted your Cancun diving trip. Which dive sites are you considering?",
            active_topic="Cancun diving trip",
            source_turn_id="t-100",
        )
        assert 0 < l_snap.token_count <= MAX_CONTEXT_SUMMARY_TOKENS
        assert l_snap.summary_text[-1] in ".!?"

        # Empty/invalid updates must preserve the previous valid snapshot
        prev_remote = mgr.remote_context
        mgr.update_remote_context("   ")
        assert mgr.remote_context == prev_remote

        # Persistence across restart
        mgr_reloaded = ContextSummaryManager(memory_store=store, max_tokens=64)
        assert mgr_reloaded.remote_context == prev_remote
        assert mgr_reloaded.local_context == l_snap.summary_text

        # Immediate propagation of memory correction and forgetting into both context summaries
        mem_id = store.remember(
            "Cancun diving trip",
            category="preference",
            provenance="user",
        )
        store.correct(mem_id, "Cancale diving trip")
        assert "cancun" not in mgr.remote_context.lower()
        assert "cancale" in mgr.remote_context.lower()
        assert "cancun" not in mgr.local_context.lower()
        assert "cancale" in mgr.local_context.lower()

        # Explicit forgetting removes the sentence mentioning the forgotten fact
        store.forget(mem_id)
        assert "cancale" not in mgr.remote_context.lower()
        assert "cancale" not in mgr.local_context.lower()
    finally:
        store.close()


def test_stage5_local_smollm3_prompt_contract_order_and_isolation() -> None:
    """Stage 5: Verify exact local SmolLM3 prompt order:
    1) <remote_context>...</remote_context>
    2) <local_context>...</local_context>
    3) /no_think
    4) <HAL persona>
    5) Separate authoritative memory message with source IDs
    6) Current user question in its own final user message.
    """
    memories = [
        {
            "id": "mem-987654321",
            "text": "Cédric prefers Intel-only local inference and concise answers.",
            "provenance": "user",
            "created_at": "2026-10-20T10:00:00Z",
        }
    ]
    recent_turns = [
        {"role": "user", "content": "I am testing my System76 laptop."},
        {"role": "assistant", "content": "Understood. Your System76 laptop is ready for testing."},
    ]
    messages = build_local_smollm3_messages(
        remote_context="Active topic: System76 local inference.",
        local_context="Topic: System76 laptop. Style: concise.",
        persona_instructions="You are HAL 9000. Be calm and concise.",
        retrieved_memories=memories,
        recent_turns=recent_turns,
        research_status_note="Research on 'Vulkan vs OpenVINO' succeeded.",
        user_utterance="Which backend should we pick?",
    )

    assert len(messages) == 5
    sys_msg = messages[0]["content"]
    lines = sys_msg.splitlines()
    assert lines[0] == "<remote_context>Active topic: System76 local inference.</remote_context>"
    assert lines[1] == "<local_context>Topic: System76 laptop. Style: concise.</local_context>"
    assert lines[2] == "/no_think"
    assert "You are HAL 9000" in "\n".join(lines[3:])

    # Separate authoritative memory message
    mem_msg = messages[1]
    assert mem_msg["role"] == "system"
    assert "id=mem-9876" in mem_msg["content"]
    assert "source=user" in mem_msg["content"]
    assert "date=2026-10-20" in mem_msg["content"]
    assert "Research on 'Vulkan vs OpenVINO' succeeded." in mem_msg["content"]

    # Final message is strictly the current user question
    assert messages[-1] == {"role": "user", "content": "Which backend should we pick?"}


@pytest.mark.asyncio
async def test_stage6_remote_call_gate_30s_cadence_and_slot_replacement(tmp_path: Path) -> None:
    """Stage 6: Verify single-flight lock, minimum 30-second interval, newest-turn slot replacement,
    cancellation of superseded pending assessments, and shared gate with SleepManager."""
    fake_now = 1000.0
    sleep_delays: List[float] = []

    def fake_clock() -> float:
        return fake_now

    async def fake_sleep(dt: float) -> None:
        nonlocal fake_now
        sleep_delays.append(dt)
        fake_now += dt
        await asyncio.sleep(0)

    gate = RemoteCallGate(min_interval_s=30.0, clock=fake_clock, sleep_fn=fake_sleep)
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    try:
        ctx_mgr = ContextSummaryManager(memory_store=store)
        ledger = TaskLedger()
        spoken_followups: List[tuple[int, str]] = []

        async def on_followup(turn_seq: int, text: str, payload: Any) -> bool:
            spoken_followups.append((turn_seq, text))
            return True

        remote_llm = FakeRemoteReflectionLLM(
            responses=[
                {
                    "decision": "NO_RESPONSE_NEEDED",
                    "remote_context_summary": "Turn 1 processed.",
                    "spoken_followup": None,
                },
                {
                    "decision": "NECESSARY_CORRECTION",
                    "remote_context_summary": "Turn 3 corrected diving location to Cancale.",
                    "spoken_followup": "Let me correct that: Cancale is in Brittany, France, known for strong tides.",
                },
            ]
        )

        controller = SecondThoughtController(
            remote_llm_client=remote_llm,
            memory_store=store,
            context_manager=ctx_mgr,
            task_ledger=ledger,
            gate=gate,
            on_speak_followup=on_followup,
        )

        # Turn 1 executes immediately at t=1000.0
        t1_task = controller.submit_turn(
            PendingTurnAssessment(
                turn_id="turn-1",
                turn_sequence=1,
                session_id="s1",
                user_utterance="I am planning a trip.",
                local_reply="I have noted your upcoming trip.",
            )
        )
        res1 = await t1_task
        assert res1 is not None
        assert res1.decision == SecondThoughtDecision.NO_RESPONSE_NEEDED
        assert gate.total_calls_started == 1
        assert "Turn 1 processed." in ctx_mgr.remote_context

        # Advance clock by only 5 seconds (t=1005.0); 25s left until next 30s slot.
        fake_now += 5.0

        # Submit Turn 2, then immediately submit Turn 3 before the 30s window opens.
        # Turn 3 must supersede Turn 2 so Turn 2 is cancelled and never calls OpenRouter.
        t2_task = controller.submit_turn(
            PendingTurnAssessment(
                turn_id="turn-2",
                turn_sequence=2,
                session_id="s1",
                user_utterance="I am going to Cancun.",
                local_reply="Cancun has warm Caribbean reefs.",
            )
        )
        t3_task = controller.submit_turn(
            PendingTurnAssessment(
                turn_id="turn-3",
                turn_sequence=3,
                session_id="s1",
                user_utterance="Sorry, I meant Cancale.",
                local_reply="Understood, Cancale instead of Cancun.",
            )
        )
        res3 = await asyncio.gather(t2_task, t3_task)
        assert "turn-2" in controller.cancelled_turn_ids
        assert gate.total_calls_started == 2
        # Verify >= 30s between remote call start timestamps
        assert gate.call_start_timestamps[1] - gate.call_start_timestamps[0] >= 30.0
        assert "Cancale" in ctx_mgr.remote_context
        assert len(spoken_followups) == 1
        assert spoken_followups[0][0] == 3
        assert "correct" in spoken_followups[0][1].lower()

        # Verify SleepManager shares the same RemoteCallGate
        sleep_mgr = SleepManager(
            memory_store=store,
            curiosity_engine=None,
            prediction_engine=None,
            mcp_client=None,
            budget=SleepBudget(max_minutes=1.0),
            remote_gate=gate,
        )
        assert sleep_mgr.remote_gate is gate
    finally:
        store.close()


@pytest.mark.asyncio
async def test_stage7_deep_research_failure_taxonomy_and_truthfulness(tmp_path: Path) -> None:
    """Stage 7: Verify research failure taxonomy (no_matches, blocked_provider, quota_error,
    extraction_failed, synthesis_failed) and truthful status reporting."""
    ledger = TaskLedger()

    # 1. Quota error (429)
    t_quota = ledger.create_task("turn-q", "Compare Vulkan and OpenVINO", "Vulkan vs OpenVINO")
    ledger.record_execution_start(t_quota.task_id)
    ledger.add_evidence(
        t_quota.task_id,
        "knowledge_search",
        {"query": "Vulkan"},
        None,
        error=RuntimeError("HTTP 429 rate limit quota exceeded"),
    )
    ledger.complete_task(t_quota.task_id, limitations="Provider rate limit hit.")
    assert t_quota.execution_status == TaskExecutionStatus.FAILED
    assert t_quota.evidence_records[0].status == "quota_error"
    assert "quota_error" in ledger.describe_truthful_status(t_quota.task_id)

    # 2. Blocked provider (403 / timeout)
    t_block = ledger.create_task("turn-b", "Search blocked site", "blocked topic")
    ledger.record_execution_start(t_block.task_id)
    ledger.add_evidence(
        t_block.task_id,
        "web_fetch",
        {"url": "https://example.com"},
        None,
        error=RuntimeError("HTTP 403 Forbidden / captcha blocked"),
    )
    ledger.complete_task(t_block.task_id)
    assert t_block.evidence_records[0].status == "blocked_provider"

    # 3. Extraction failed & Synthesis failed
    t_ext = ledger.create_task("turn-e", "Parse broken HTML", "broken html")
    ledger.add_evidence(
        t_ext.task_id,
        "web_fetch",
        {},
        None,
        error=ValueError("Failed to parse and extract HTML body"),
    )
    ledger.add_evidence(
        t_ext.task_id,
        "remote_synthesis",
        {},
        None,
        error=RuntimeError("OpenRouter LLM synthesis failed"),
    )
    assert t_ext.evidence_records[0].status == "extraction_failed"
    assert t_ext.evidence_records[1].status == "synthesis_failed"

    # 4. No matches
    t_empty = ledger.create_task("turn-m", "Search nonexistent term", "nonexistent")
    ledger.add_evidence(t_empty.task_id, "wikipedia", {"query": "xyz123none"}, "[]")
    ledger.complete_task(t_empty.task_id)
    assert t_empty.evidence_records[0].status == "no_matches"
    assert "no matching records" in ledger.describe_truthful_status(t_empty.task_id)


def test_stage8_complete_sentences_and_substantive_local_validation() -> None:
    """Stage 8: Verify local answers never end mid-sentence or collapse to bare 'Affirmative.' on compound questions."""
    # Truncated mid-sentence text is trimmed back to last complete sentence or finalized cleanly
    raw_truncated = "Cancale is a coastal commune in Ille-et-Vilaine, Brittany. It is famous for oyster farming and strong tidal currents that"
    finalized = finalize_complete_sentences(raw_truncated, max_sentences=2, max_words=35)
    assert finalized == "Cancale is a coastal commune in Ille-et-Vilaine, Brittany."
    assert finalized.endswith(".")

    # Solitary filler on a compound question is rejected by validate_substantive_local_answer
    compound_q = "Can you explain why Cancale has strong currents and what precautions divers take?"
    assert validate_substantive_local_answer("Affirmative.", user_utterance=compound_q) is None
    assert validate_substantive_local_answer("One moment.", user_utterance=compound_q) is None

    valid_compound = validate_substantive_local_answer(
        "Cancale experiences extreme tidal ranges in the Bay of Mont-Saint-Michel, so divers must plan around slack water and carry surface marker buoys.",
        user_utterance=compound_q,
    )
    assert valid_compound is not None
    assert valid_compound.endswith(".")
