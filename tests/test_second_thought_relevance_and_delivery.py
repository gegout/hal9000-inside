"""Regression tests for public search relevance filtering, pending-work delivery dedup, and Silent Chat TurnDeliveryReport."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.cognition.context_summaries import ContextSummaryManager
from hal9000_inside.cognition.second_thought import (
    PendingTurnAssessment,
    SecondThoughtController,
    SecondThoughtDecision,
    SecondThoughtPayload,
    _is_public_result_relevant,
)
from hal9000_inside.llm.turn_context import determine_research_need
from hal9000_inside.task_ledger import TaskDeliveryStatus, TaskLedger
from hal9000_inside.tts.streaming import TurnDeliveryReport
from hal9000_inside.turn_pipeline import (
    _parse_multipage_request,
    _reply_expresses_inability,
    _resolve_bare_lookup_request,
    _run_foreground_knowledge_precheck,
)


def test_public_result_relevance_rejects_unrelated_wikipedia_hits():
    assert not _is_public_result_relevant(
        "I want to have the latest issue for Kubernetes",
        "Google Gemini",
        "Gemini, sometimes marketed as Google Gemini and originally known as Bard, is a generative AI chatbot.",
    )
    assert not _is_public_result_relevant(
        "Yeah, added Kubernetes to the routing.",
        "Google Cloud Platform",
        "Google Cloud is a suite of cloud computing services offered by Google.",
    )
    assert _is_public_result_relevant(
        "I want to have the latest issue for Kubernetes",
        "Kubernetes",
        "Kubernetes is an open-source container orchestration system.",
    )
    assert _is_public_result_relevant(
        "size of the universe",
        "Observable universe",
        "The observable universe is a ball-shaped region of the universe.",
    )


def test_build_pending_work_speech_respects_no_response_needed():
    ledger = TaskLedger()
    task = ledger.create_task(
        originating_turn_id="t1",
        originating_request="I want to have the latest issue for Kubernetes.",
        topic="Kubernetes",
        required_tools=["knowledge_search"],
    )
    ledger.add_evidence(
        task.task_id,
        "knowledge_client",
        {"query": "Kubernetes"},
        {"title": "Kubernetes", "url": "https://example.org/k8s", "text": "Kubernetes overview."},
    )
    ledger.complete_task(task.task_id, findings="Kubernetes: Kubernetes overview.")

    ctrl = SecondThoughtController(
        remote_llm=None,
        memory_store=MagicMock(),
        context_manager=ContextSummaryManager(),
        task_ledger=ledger,
    )
    item = PendingTurnAssessment(
        turn_id="t1",
        session_id="s1",
        turn_sequence=1,
        user_utterance="I want to have the latest issue for Kubernetes.",
        local_reply="Checking.",
        needs_research=True,
        task_id=task.task_id,
    )
    payload = SecondThoughtPayload(
        decision=SecondThoughtDecision.NO_RESPONSE_NEEDED,
        spoken_followup="",
        remote_context_summary="Already addressed.",
    )
    assert ctrl._build_pending_work_speech(item, "", payload) == ""


def test_commit_result_skips_already_delivered_pending_work():
    ledger = TaskLedger()
    task = ledger.create_task(
        originating_turn_id="t2",
        originating_request="Check Kubernetes on cognition",
        topic="Kubernetes",
        required_tools=["cognition_mcp"],
    )
    ledger.add_evidence(
        task.task_id,
        "cognition_mcp",
        {"query": "Kubernetes"},
        {"title": "Cognition: Kubernetes", "url": "https://example.org/pf", "text": "Found PF-6469."},
    )
    ledger.complete_task(task.task_id, findings="Found PF-6469.")
    ledger.mark_delivery(task.task_id, TaskDeliveryStatus.DELIVERED)

    spoken = []

    async def _speak_pending(turn_seq, task_id, text, payload):
        spoken.append((turn_seq, task_id, text))
        return True

    ctrl = SecondThoughtController(
        remote_llm=None,
        memory_store=MagicMock(),
        context_manager=ContextSummaryManager(),
        task_ledger=ledger,
        on_speak_pending_work=_speak_pending,
    )
    item = PendingTurnAssessment(
        turn_id="t2",
        session_id="s1",
        turn_sequence=2,
        user_utterance="Check Kubernetes on cognition",
        local_reply="Checking.",
        needs_research=True,
        task_id=task.task_id,
    )
    payload = SecondThoughtPayload(
        decision=SecondThoughtDecision.USEFUL_ADDITION,
        spoken_followup="Found PF-6469.",
        remote_context_summary="Found PF-6469.",
    )
    asyncio.run(ctrl._commit_result(item, payload))
    assert spoken == []


def test_silent_chat_speak_text_via_streaming_pipeline_returns_valid_report():
    events = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, **_kwargs):
            events.append((event_type, payload))

    assistant = SimpleNamespace(
        silent_chat=SimpleNamespace(active=True),
        ipc_server=FakeIpc(),
        memory=MagicMock(),
        current_episode_id="ep1",
    )
    report = asyncio.run(
        Hal9000Assistant._speak_text_via_streaming_pipeline(
            assistant,
            "Verified findings.",
            turn_id="pw_1",
            turn_sequence=7,
            route="remote_pending_work",
            persist_turn=True,
        )
    )
    assert isinstance(report, TurnDeliveryReport)
    assert report.turn_id == "pw_1"
    assert report.proposed_text == "Verified findings."
    assert report.delivered_text == "Verified findings."
    assert report.delivery_status == "completed"
    assert report.interrupted is False
    assert len(events) == 1
    assistant.memory.add_turn.assert_called_once()


def test_wikipedia_check_first_research_detection_and_subquery():
    utterance = "Okay, but check on Wikipedia what is the bigger planetary systems in the galaxy."
    assert determine_research_need(utterance, "request_action") is True
    queries = SecondThoughtController._decompose_subqueries(utterance)
    assert queries[0].lower().startswith("bigger planetary systems")


def test_foreground_knowledge_precheck_returns_verified_hit_or_truthful_failure():
    class FakeKnowledge:
        def __init__(self, res):
            self._res = res

        async def search_and_fetch_best(self, query, source="auto", overall_timeout=None):
            return self._res

    ledger = TaskLedger()
    task = ledger.create_task("t3", "Check on Wikipedia what is the biggest planetary system", "planetary system", ["knowledge_search"])
    assistant = SimpleNamespace(
        knowledge=FakeKnowledge(
            {
                "status": "ok",
                "title": "List of multiplanetary systems",
                "url": "https://en.wikipedia.org/wiki/List_of_multiplanetary_systems",
                "text": "Kepler-90 and HD 10180 are among the largest known planetary systems.",
            }
        ),
        wiki=None,
        task_ledger=ledger,
    )
    note, found = asyncio.run(
        _run_foreground_knowledge_precheck(
            assistant,
            "Okay, but check on Wikipedia what is the bigger planetary systems in the galaxy.",
            task,
        )
    )
    assert found is True
    assert note and "Kepler-90" in note

    # Irrelevant hit is rejected and returns truthful failure note
    assistant_bad = SimpleNamespace(
        knowledge=FakeKnowledge(
            {
                "status": "ok",
                "title": "Google Gemini",
                "url": "https://en.wikipedia.org/wiki/Google_Gemini",
                "text": "Gemini is a chatbot developed by Google.",
            }
        ),
        wiki=None,
        task_ledger=ledger,
    )
    note_bad, found_bad = asyncio.run(
        _run_foreground_knowledge_precheck(
            assistant_bad,
            "Check on Wikipedia what is the latest issue for Kubernetes.",
            task,
        )
    )
    assert found_bad is False
    assert note_bad and "returned no verified match" in note_bad


def test_reply_expresses_inability_detection():
    assert _reply_expresses_inability("I cannot directly access external websites such as Wikipedia.") is True
    assert _reply_expresses_inability("My current data set focuses on our solar system.") is True
    assert _reply_expresses_inability("There are eight recognized planets within our solar system.") is False


def test_bare_wikipedia_command_carries_over_previous_topic_and_rejects_planetary_boundaries():
    recent = [
        {"role": "user", "content": "Search on Wikipedia how many known planetary systems we have."},
        {"role": "assistant", "content": "Checking."},
        {"role": "user", "content": "Check on Wikipedia."},
    ]
    resolved = _resolve_bare_lookup_request("Check on Wikipedia.", recent, active_topic="Wikipedia")
    assert "how many known planetary systems" in resolved.lower()

    # Subquery strips "how many known ... we have"
    queries = SecondThoughtController._decompose_subqueries(
        "Search on Wikipedia how many known planetary systems we have."
    )
    assert queries[0].lower() == "planetary systems"

    # Stricter relevance rejects "Planetary boundaries" for "planetary systems"
    assert not _is_public_result_relevant(
        "planetary systems",
        "Planetary boundaries",
        "Planetary boundaries are a framework to describe limits to human impacts on the Earth.",
    )
    assert _is_public_result_relevant(
        "planetary systems",
        "Planetary system",
        "A planetary system consists of a set of non-stellar bodies orbiting a star.",
    )


def test_commit_result_still_delivers_necessary_correction_after_precheck():
    ledger = TaskLedger()
    task = ledger.create_task("t4", "Check on Wikipedia.", "Wikipedia", ["knowledge_search"])
    ledger.add_evidence(
        task.task_id,
        "knowledge_client",
        {"query": "planetary systems"},
        {"title": "Planetary system", "url": "https://en.wikipedia.org/wiki/Planetary_system", "text": "Overview."},
    )
    ledger.complete_task(task.task_id, findings="Planetary system: Overview.")
    ledger.mark_delivery(task.task_id, TaskDeliveryStatus.DELIVERED)

    spoken = []

    async def _speak_pending(turn_seq, task_id, text, payload):
        spoken.append(text)
        return True

    ctrl = SecondThoughtController(
        remote_llm=None,
        memory_store=MagicMock(),
        context_manager=ContextSummaryManager(),
        task_ledger=ledger,
        on_speak_pending_work=_speak_pending,
    )
    item = PendingTurnAssessment(
        turn_id="t4",
        session_id="s1",
        turn_sequence=4,
        user_utterance="Check on Wikipedia.",
        local_reply="I do not have a Wikipedia MCP server.",
        needs_research=True,
        task_id=task.task_id,
    )
    payload = SecondThoughtPayload(
        decision=SecondThoughtDecision.NECESSARY_CORRECTION,
        spoken_followup="Let me refine that: I can look up topics on Wikipedia for you.",
        remote_context_summary="Corrected local HAL claim about Wikipedia.",
    )
    asyncio.run(ctrl._commit_result(item, payload))
    assert len(spoken) == 1
    assert "Wikipedia" in spoken[0]


def test_multipage_search_default_top_5_and_expand_for_more_pages():
    # Default multi-page request -> top 5
    is_mp, lim, is_more = _parse_multipage_request("Can you search all the pages on Wikipedia which speak about planetary system?")
    assert (is_mp, lim, is_more) == (True, 5, False)

    # Explicit count -> requested count
    is_mp2, lim2, is_more2 = _parse_multipage_request("Find 10 Wikipedia pages about planetary systems")
    assert (is_mp2, lim2, is_more2) == (True, 10, False)

    # Follow-up "more pages" -> expands from 5 to 10
    is_mp3, lim3, is_more3 = _parse_multipage_request(
        "Search for more pages",
        last_search={"query": "planetary system", "limit": 5, "titles": ["P1", "P2", "P3", "P4", "P5"]},
    )
    assert (is_mp3, lim3, is_more3) == (True, 10, True)

    # Subquery cleanly extracts topic from multi-page phrasing
    queries = SecondThoughtController._decompose_subqueries(
        "Can you search all the pages on Wikipedia which uh speak about planetary system?"
    )
    assert queries[0].lower() == "planetary system"

    # End-to-end foreground precheck with fake multi-page KnowledgeClient
    all_pages = [
        {"title": f"Planetary system {i}", "url": f"https://en.wikipedia.org/wiki/PS_{i}", "snippet": f"Planetary system details {i}.", "identifier": str(i)}
        for i in range(1, 11)
    ]

    class FakeMultiKnowledge:
        def __init__(self):
            self.calls = []

        async def search_multiple(self, query, limit=5, source="auto", overall_timeout=None):
            self.calls.append((query, limit, source))
            return {"status": "ok", "source": source, "query": query, "limit": limit, "count": min(limit, len(all_pages)), "items": all_pages[:limit]}

    fk = FakeMultiKnowledge()
    ledger = TaskLedger()
    t1 = ledger.create_task("m1", "Search all the pages on Wikipedia about planetary system", "planetary system", ["knowledge_search"])
    assistant = SimpleNamespace(knowledge=fk, wiki=None, task_ledger=ledger)

    # First call: default top 5
    note1, found1 = asyncio.run(
        _run_foreground_knowledge_precheck(
            assistant,
            "Can you search all the pages on Wikipedia which speak about planetary system?",
            t1,
        )
    )
    assert found1 is True
    assert fk.calls[-1] == ("planetary system", 5, "wikipedia")
    assert "Planetary system 1" in note1 and "Planetary system 5" in note1

    # Second call: user asks for more pages -> expands to 10 and surfaces pages 6..10
    t2 = ledger.create_task("m2", "Search for more pages", "planetary system", ["knowledge_search"])
    note2, found2 = asyncio.run(
        _run_foreground_knowledge_precheck(
            assistant,
            "Search for more pages",
            t2,
        )
    )
    assert found2 is True
    assert fk.calls[-1] == ("planetary system", 10, "wikipedia")
    assert "additional" in note2
    assert "Planetary system 6" in note2 and "Planetary system 10" in note2
