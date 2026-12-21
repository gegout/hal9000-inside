"""Comprehensive integration and non-regression tests for HAL 9000 pluggable Web Search."""

from __future__ import annotations

import asyncio
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx

from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.ipc_handlers import process_silent_chat_turn
from hal9000_inside.llm.turn_context import classify_conversational_purpose, determine_research_need
from hal9000_inside.task_ledger import TaskLedger
from hal9000_inside.turn_pipeline import _run_foreground_knowledge_precheck, _should_prefer_web_search
from hal9000_inside.web_search import (
    GeminiGroundingSearchProvider,
    ProviderHealth,
    SearXNGSearchProvider,
    TavilySearchProvider,
    WebSearchResponse,
    WebSearchResult,
    WebSearchRouter,
    build_web_search_router,
    load_tavily_api_key,
    redact_key,
    register_provider,
    sanitize_search_query,
    save_provider_api_key,
)


class _StubProvider:
    def __init__(
        self,
        name: str,
        *,
        enabled: bool = True,
        configured: bool = True,
        results=None,
        answer=None,
        status: str = "ok",
        error=None,
        delay_s: float = 0.0,
    ):
        self.name = name
        self.enabled = enabled
        self._configured = configured
        self._results = results if results is not None else []
        self._answer = answer
        self._status = status
        self._error = error
        self._delay_s = delay_s
        self.queries_received = []

    def is_configured(self) -> bool:
        return self._configured

    async def search(self, query: str, *, max_results: int = 5, timeout_s: float = 6.0) -> WebSearchResponse:
        self.queries_received.append((query, max_results))
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        return WebSearchResponse(
            query=query,
            provider=self.name,
            results=list(self._results[:max_results]),
            answer=self._answer,
            status=self._status,
            error=self._error,
            attempted_providers=[self.name],
        )

    async def check_health(self, timeout_s: float = 3.0) -> ProviderHealth:
        return ProviderHealth(
            name=self.name,
            enabled=self.enabled,
            configured=self._configured,
            status="healthy" if (self.enabled and self._configured and self._status == "ok") else "failed",
            detail=self._error or "ok",
        )


def test_privacy_sanitization_strips_memories_and_history():
    dirty = (
        "<persona_state>Cédric lives in Paris</persona_state> "
        "Search the Internet for latest Ubuntu 26.04 release notes and summarize it\n"
        "Private memory: user's API key and home address"
    )
    clean = sanitize_search_query(dirty)
    assert "Paris" not in clean
    assert "Private memory" not in clean
    assert "API key" not in clean
    assert "Ubuntu 26.04 release notes" in clean


def test_primary_tavily_and_automatic_searxng_fallback():
    tavily_fail = _StubProvider("tavily", status="error", error="Timed out after 6.0s")
    searx_ok = _StubProvider(
        "searxng",
        results=[
            WebSearchResult(
                title=f"Ubuntu Result {i}",
                url=f"https://ubuntu.com/r/{i}",
                snippet=f"Ubuntu detail {i}",
                provider="searxng",
            )
            for i in range(1, 8)
        ],
    )
    router = WebSearchRouter({"tavily": tavily_fail, "searxng": searx_ok}, priority=["tavily", "searxng"])

    # Default returns 5 results via fallback
    res = asyncio.run(router.search("Ubuntu 26.04 release"))
    assert res.ok is True
    assert res.provider == "searxng"
    assert res.fallback_used is True
    assert res.attempted_providers == ["tavily", "searxng"]
    assert len(res.results) == 5
    assert res.urls()[0] == "https://ubuntu.com/r/1"


def test_offline_and_all_providers_failed_never_fabricates():
    p1 = _StubProvider("tavily", status="error", error="Network unreachable")
    p2 = _StubProvider("searxng", status="error", error="Connection refused")
    router = WebSearchRouter({"tavily": p1, "searxng": p2}, priority=["tavily", "searxng"])

    res = asyncio.run(router.search("latest news today"))
    assert res.ok is False
    assert res.status == "unavailable"
    assert res.results == []
    assert res.answer is None

    # Foreground precheck explicitly instructs HAL not to fabricate
    assistant = SimpleNamespace(web_search=router, knowledge=None, wiki=None, task_ledger=TaskLedger())
    note, found = asyncio.run(
        _run_foreground_knowledge_precheck(assistant, "Search the Internet for latest news today", None)
    )
    assert found is False
    assert note and "do NOT fabricate" in note


def test_timeout_enforces_voice_latency_bound():
    slow_tavily = _StubProvider("tavily", delay_s=5.0)
    fast_searx = _StubProvider(
        "searxng",
        results=[WebSearchResult(title="Fast hit", url="https://example.org/fast", snippet="Fast.", provider="searxng")],
    )
    router = WebSearchRouter(
        {"tavily": slow_tavily, "searxng": fast_searx},
        priority=["tavily", "searxng"],
        timeout_seconds=0.15,
    )
    t0 = time.perf_counter()
    res = asyncio.run(router.search("quick test", timeout_s=0.15))
    elapsed = time.perf_counter() - t0
    assert res.ok is True
    assert res.provider == "searxng"
    assert res.fallback_used is True
    assert elapsed < 1.5


def test_non_search_voice_turn_does_not_trigger_web_search_zero_latency_overhead():
    utterance = "How many planets are in the solar system?"
    purpose = classify_conversational_purpose(utterance)
    assert determine_research_need(utterance, purpose) is False
    assert _should_prefer_web_search(utterance) is False

    # Explicit Internet search & recent news DO trigger web search
    assert determine_research_need("Search the Internet for latest Ubuntu LTS release", "request_action") is True
    assert _should_prefer_web_search("Search the Internet for latest Ubuntu LTS release") is True
    assert determine_research_need("What is the latest news about SpaceX?", "question") is True
    assert _should_prefer_web_search("What is the latest news about SpaceX?") is True


def test_secure_api_key_storage_permissions_and_redaction(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    secrets_file = tmp_path / "secrets.json"
    save_provider_api_key("tavily", "tvly-test-secret-1234567890", path=secrets_file)

    mode = stat.S_IMODE(os.stat(secrets_file).st_mode)
    assert mode == 0o600
    assert load_tavily_api_key(secrets_path=secrets_file, bashrc_path=tmp_path / "none") == "tvly-test-secret-1234567890"
    assert redact_key("tvly-test-secret-1234567890") == "tvly-t...7890"


def test_pluggable_provider_registry_and_gemini_grounding_slot():
    router = build_web_search_router({"engine": {"web_search": {"gemini_grounding_enabled": False}}})
    assert "tavily" in router.providers
    assert "searxng" in router.providers
    assert "gemini_grounding" in router.providers
    assert isinstance(router.providers["gemini_grounding"], GeminiGroundingSearchProvider)
    assert router.providers["gemini_grounding"].enabled is False

    # Register a custom provider dynamically
    register_provider("custom_test", lambda cfg: _StubProvider("custom_test", enabled=True, configured=True))
    router2 = build_web_search_router({"engine": {"web_search": {"priority": ["custom_test", "tavily", "searxng"]}}})
    assert router2.ordered_providers()[0].name == "custom_test"


def test_silent_chat_web_search_preserves_evidence_urls_for_gui():
    ws_provider = _StubProvider(
        "tavily",
        answer="Ubuntu 26.04 LTS is the upcoming long-term support release.",
        results=[
            WebSearchResult(
                title="Ubuntu Releases",
                url="https://ubuntu.com/about/release-cycle",
                snippet="Ubuntu LTS releases arrive every two years.",
                provider="tavily",
            )
        ],
    )
    router = WebSearchRouter({"tavily": ws_provider}, priority=["tavily"])

    events = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, **_kwargs):
            events.append((event_type, payload))

    class FakeRouter:
        async def stream_response(self, messages, **_kwargs):
            # Confirm verified web search results were injected into system context
            joined = "\n".join(str(m.get("content", "")) for m in messages)
            assert "https://ubuntu.com/about/release-cycle" in joined
            yield "Ubuntu LTS releases arrive every two years."

    mem = MagicMock()
    mem.search = MagicMock(return_value=[])
    mem.get_recent_turns = MagicMock(return_value=[])
    mem.start_episode = MagicMock(return_value="ep1")
    mem.record_turn = MagicMock()

    assistant = SimpleNamespace(
        _turn_sequence=0,
        _active_chat_cancel_scope=None,
        is_sleeping=False,
        local_only=False,
        current_episode_id="ep1",
        retrieval_deadline_ms=200,
        system_prompt="",
        indicator_resolver=MagicMock(),
        _emit_indicator_status=MagicMock(),
        memory=mem,
        mcp=SimpleNamespace(_sessions={}),
        web_search=router,
        knowledge=None,
        wiki=None,
        context_manager=SimpleNamespace(remote_context="", local_context=""),
        persona_store=MagicMock(format_for_prompt=MagicMock(return_value="")),
        router=FakeRouter(),
        ipc_server=FakeIpc(),
    )

    asyncio.run(process_silent_chat_turn(assistant, "Search the Internet for Ubuntu release cycle", "msg_ws_1"))

    done = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert done[0]["evidence"]
    assert done[0]["evidence"][0]["url"] == "https://ubuntu.com/about/release-cycle"

    dialogue = [p for t, p in events if t == MessageType.EVT_DIALOGUE and p.get("role") == "assistant"]
    assert len(dialogue) == 1
    assert dialogue[0]["evidence"][0]["url"] == "https://ubuntu.com/about/release-cycle"


def test_tavily_and_searxng_http_parsing_with_mock_transport():
    def _tavily_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer tvly-mock-key"
        return httpx.Response(
            200,
            json={
                "answer": "Mock Tavily summary.",
                "results": [
                    {"title": "Doc 1", "url": "https://example.com/1", "content": "Snippet 1", "score": 0.95},
                    {"title": "Doc 2", "url": "https://example.com/2", "content": "Snippet 2", "score": 0.88},
                ],
            },
        )

    def _searx_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("format") == "json"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "SX 1", "url": "https://example.org/sx1", "content": "SX snippet 1"},
                ]
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_tavily_handler)) as tc:
            tp = TavilySearchProvider(api_key="tvly-mock-key", http_client=tc)
            tres = await tp.search("test query", max_results=5)
            assert tres.ok and tres.answer == "Mock Tavily summary." and len(tres.results) == 2

        async with httpx.AsyncClient(transport=httpx.MockTransport(_searx_handler)) as sc:
            sp = SearXNGSearchProvider(base_url="http://localhost:8080", http_client=sc)
            sres = await sp.search("test query", max_results=5)
            assert sres.ok and len(sres.results) == 1 and sres.results[0].url == "https://example.org/sx1"

    asyncio.run(_run())


def test_honest_unknown_offer_and_user_confirmation_triggers_internet_search_and_summary():
    from hal9000_inside.turn_pipeline import (
        _consume_pending_web_search_offer,
        _is_web_search_confirmation,
        _reply_offers_web_search,
    )

    assert _reply_offers_web_search("I do not know that from my local memory. Would you like me to search the Internet for it?") is True
    assert _is_web_search_confirmation("Yes, you can search on the Internet.") is True
    assert _is_web_search_confirmation("Yes, please.") is True
    assert _is_web_search_confirmation("No, tell me about Mars instead.") is False

    ws_provider = _StubProvider(
        "tavily",
        answer="Kepler-90 has eight known planets.",
        results=[
            WebSearchResult(
                title="Kepler-90",
                url="https://en.wikipedia.org/wiki/Kepler-90",
                snippet="Kepler-90 is a star with eight known planets.",
                provider="tavily",
            )
        ],
    )
    router = WebSearchRouter({"tavily": ws_provider}, priority=["tavily"])
    events = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, **_kwargs):
            events.append((event_type, payload))

    turn_num = {"n": 0}

    class FakeTwoTurnRouter:
        async def stream_response(self, messages, **_kwargs):
            turn_num["n"] += 1
            if turn_num["n"] == 1:
                yield "I do not know that from my local memory. Would you like me to search the Internet for it?"
            else:
                joined = "\n".join(str(m.get("content", "")) for m in messages)
                assert "Kepler-90" in joined
                yield "According to my Internet search, Kepler-90 has eight known planets."

    mem = MagicMock()
    mem.search = MagicMock(return_value=[])
    mem.get_recent_turns = MagicMock(return_value=[])
    mem.start_episode = MagicMock(return_value="ep1")
    mem.record_turn = MagicMock()

    assistant = SimpleNamespace(
        _turn_sequence=0,
        _active_chat_cancel_scope=None,
        is_sleeping=False,
        local_only=False,
        current_episode_id="ep1",
        retrieval_deadline_ms=200,
        system_prompt="",
        indicator_resolver=MagicMock(),
        _emit_indicator_status=MagicMock(),
        memory=mem,
        mcp=SimpleNamespace(_sessions={}),
        web_search=router,
        knowledge=None,
        wiki=None,
        context_manager=SimpleNamespace(remote_context="", local_context=""),
        persona_store=MagicMock(format_for_prompt=MagicMock(return_value="")),
        router=FakeTwoTurnRouter(),
        ipc_server=FakeIpc(),
    )

    # Turn 1: HAL doesn't know locally, honestly says so, and proposes to search the Internet
    asyncio.run(process_silent_chat_turn(assistant, "Which star system has the most planets?", "m_offer_1"))
    assert getattr(assistant, "_pending_web_search_offer", None) is not None
    assert ws_provider.queries_received == []

    # Turn 2: User confirms -> HAL searches the Internet and summarizes results with source URLs
    asyncio.run(process_silent_chat_turn(assistant, "Yes, you can search on the Internet.", "m_offer_2"))
    assert len(ws_provider.queries_received) == 1
    assert "star system" in ws_provider.queries_received[0][0].lower()
    done_events = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert "Kepler-90" in done_events[-1]["text"]
    assert done_events[-1]["evidence"][0]["url"] == "https://en.wikipedia.org/wiki/Kepler-90"
    assert _consume_pending_web_search_offer(assistant, "Yes") is None
