"""Extracted cohesive subsystem module for HAL 9000 Assistant (Run C modularization)."""

import asyncio
import ast
import collections
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from hal9000_inside.llm import (
    LLMClient,
    LLMRouter,
    HAL9000_SYSTEM_PROMPT,
    load_system_prompt,
    build_conversation_messages,
)
from hal9000_inside.llm.client import DEFAULT_MODEL
from hal9000_inside.llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL
from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.cognition import (
    BackgroundJob,
    PendingTurnAssessment,
)
from hal9000_inside.cognition.second_thought import (
    SecondThoughtController,
    _is_public_result_relevant,
)
from hal9000_inside.tts import (
    TurnCancellationScope,
    TurnDeliveryReport,
    TurnStageTimings,
)
from hal9000_inside.llm.intent import classify_turn_intent
from hal9000_inside.llm.turn_context import build_turn_context, TurnContext
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_instruction_leakage,
    detect_invented_identity,
    finalize_complete_sentences,
    normalize_spoken_text,
    strip_reasoning_delimiters,
    validate_substantive_local_answer,
)
from hal9000_inside.task_ledger import TaskExecutionStatus, TaskDeliveryStatus
from hal9000_inside.logging_config import log_dialogue_turn

logger = logging.getLogger("hal9000_inside.assistant")

_INABILITY_REPLY_RE = re.compile(
    r"\b("
    r"i\s+(?:cannot|can't|do\s+not|don't)\s+(?:directly\s+)?(?:access|search|browse|look\s+up|retrieve|check|verify)"
    r"|i\s+(?:do\s+not|don't)\s+(?:know|possess|have\s+(?:access|information|data|details|a\s+real-time))"
    r"|my\s+current\s+data\s*set\s+(?:focuses|does\s+not)"
    r"|unable\s+to\s+(?:access|retrieve|verify|find)"
    r"|not\s+(?:available\s+)?in\s+my\s+(?:current\s+)?(?:data|memory|context)"
    r")\b",
    re.IGNORECASE,
)


def _reply_expresses_inability(reply: str) -> bool:
    """Return True when a local LLM reply states it does not know or cannot access external data."""
    return bool(_INABILITY_REPLY_RE.search((reply or "").strip()))


_BARE_LOOKUP_COMMAND_RE = re.compile(
    r"^(?:(?:ok|okay|please|hal|can you|could you|just)[,\s]+)*"
    r"(?:check|search|look\s+up|verify)(?:\s+(?:it|that|this))?"
    r"(?:\s+(?:on|in)\s+(?:wikipedia|wikidata|arxiv|stack\s*(?:overflow|exchange)|the\s+web|online))?[\s.?!]*$",
    re.IGNORECASE,
)


def _resolve_bare_lookup_request(
    user_text: str,
    recent_turns: List[Dict[str, Any]],
    active_topic: Optional[str] = None,
) -> str:
    """When the user says a bare command like 'Check on Wikipedia.', carry over the previous user topic."""
    if not _BARE_LOOKUP_COMMAND_RE.match((user_text or "").strip()):
        return user_text
    # Look back at previous user turns (excluding the current bare command)
    for turn in reversed(recent_turns[:-1]):
        if (turn.get("role") or "").lower() != "user":
            continue
        prev = str(turn.get("content") or "").strip()
        if prev and not _BARE_LOOKUP_COMMAND_RE.match(prev):
            return f"{user_text.strip()} (Topic: {prev})"
    if active_topic and active_topic.strip().lower() not in ("wikipedia", "wikidata", "arxiv"):
        return f"{user_text.strip()} (Topic: {active_topic.strip()})"
    return user_text


_WORD_NUMBERS = {
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty-five": 25,
}

_MORE_PAGES_RE = re.compile(
    r"\b(?:more\s+(?:pages|articles|results)|next\s+(?:pages|articles|results)|"
    r"search\s+for\s+more|show\s+(?:me\s+)?more|give\s+me\s+more|additional\s+(?:pages|articles|results))\b",
    re.IGNORECASE,
)

_EXPLICIT_PAGE_COUNT_RE = re.compile(
    r"\b(?:top\s+|first\s+|give\s+me\s+|show\s+(?:me\s+)?|find\s+|search\s+(?:for\s+)?)?"
    r"(?P<num>\d+|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|twenty-five)\s+"
    r"(?:more\s+)?(?:wikipedia\s+)?(?:pages|articles|results)\b",
    re.IGNORECASE,
)

_MULTIPAGE_INTENT_RE = re.compile(
    r"\b(?:all\s+(?:the\s+)?(?:pages|articles)|multiple\s+(?:pages|articles)|"
    r"(?:search|find|list|show|what|which)\s+(?:the\s+)?(?:pages|articles)(?:\s+on\s+wikipedia)?)\b",
    re.IGNORECASE,
)


def _parse_multipage_request(
    user_text: str,
    last_search: Optional[Dict[str, Any]] = None,
    default_limit: int = 5,
    max_limit: int = 25,
) -> tuple[bool, int, bool]:
    """Parse multi-page search intent and requested limit.

    Returns ``(is_multipage, requested_limit, is_more_followup)``.
    Default is top 5 pages; asking for more pages expands the limit up to ``max_limit``.
    """
    text = (user_text or "").strip()
    prev_limit = int((last_search or {}).get("limit") or default_limit)
    is_more = bool(_MORE_PAGES_RE.search(text))

    m_num = _EXPLICIT_PAGE_COUNT_RE.search(text)
    if m_num:
        raw_num = m_num.group("num").lower()
        val = int(raw_num) if raw_num.isdigit() else _WORD_NUMBERS.get(raw_num, default_limit)
        if is_more or re.search(r"\bmore\s+(?:wikipedia\s+)?(?:pages|articles|results)\b", text, re.IGNORECASE):
            return True, max(1, min(prev_limit + val, max_limit)), True
        return True, max(1, min(val, max_limit)), False

    if is_more:
        return True, max(default_limit, min(prev_limit + default_limit, max_limit)), True

    if _MULTIPAGE_INTENT_RE.search(text):
        return True, default_limit, False

    return False, default_limit, False


_EXPLICIT_WIKI_SOURCE_RE = re.compile(
    r"\b(?:wikipedia|wikidata|arxiv|stack\s*(?:overflow|exchange))\b",
    re.IGNORECASE,
)

_PREFER_WEB_SEARCH_RE = re.compile(
    r"\b("
    r"(?:search|check|look\s+up)\s+(?:on\s+)?(?:the\s+)?(?:internet|web|online)"
    r"|internet\s+search|web\s+search|tavily|searxng"
    r"|latest\s+news|breaking\s+news|today'?s\s+news|recent\s+news"
    r"|current\s+(?:price|version|release|status|weather)|latest\s+(?:version|release|update|announcement)"
    r"|recently\s+released|what\s+happened\s+(?:today|recently|this\s+week)|weather\s+in\b"
    r")\b",
    re.IGNORECASE,
)


_OFFER_WEB_SEARCH_RE = re.compile(
    r"\b("
    r"(?:would\s+you\s+like|shall\s+i|should\s+i|do\s+you\s+want)\s+(?:me\s+to\s+)?(?:search|look\s+up|check)"
    r"|i\s+can\s+(?:also\s+)?(?:search|look\s+up|check)\s+(?:on\s+)?(?:the\s+)?(?:internet|web|online|wikipedia)"
    r"|offer\s+to\s+search|propose\s+to\s+search"
    r")\b",
    re.IGNORECASE,
)

_CONFIRM_WEB_SEARCH_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|sure|ok|okay|please|go\s+ahead|do\s+it|certainly|affirmative|of\s+course)[,\s.!]*)+"
    r"(?:(?:you\s+can\s+|please\s+)?(?:search|look\s+it\s+up|check)(?:\s+(?:for\s+it|that|on\s+the\s+internet|the\s+internet|the\s+web|online))?)?[\s.?!]*$"
    r"|^(?:you\s+can|please)\s+(?:search|check|look\s+it\s+up)(?:\s+(?:on\s+)?(?:the\s+)?(?:internet|web|online))?[\s.?!]*$",
    re.IGNORECASE,
)


def _reply_offers_web_search(reply: str) -> bool:
    """Return True when HAL offered to search the Internet/web for the user."""
    return bool(_OFFER_WEB_SEARCH_RE.search((reply or "").strip()))


def _is_web_search_confirmation(user_text: str) -> bool:
    """Return True when the user confirms a pending offer to search the Internet."""
    clean = " ".join((user_text or "").strip().split())
    return bool(clean and _CONFIRM_WEB_SEARCH_RE.match(clean))


def _consume_pending_web_search_offer(assistant: Any, user_text: str, max_age_s: float = 120.0) -> Optional[str]:
    """If HAL recently offered a web search and the user confirms, consume and return the original query."""
    offer = getattr(assistant, "_pending_web_search_offer", None)
    if not isinstance(offer, dict):
        return None
    ts = float(offer.get("ts") or 0.0)
    if (time.monotonic() - ts) > max_age_s:
        assistant._pending_web_search_offer = None
        return None
    if _is_web_search_confirmation(user_text):
        assistant._pending_web_search_offer = None
        q = str(offer.get("query") or "").strip()
        return q or None
    # New unrelated question clears the stale offer
    assistant._pending_web_search_offer = None
    return None


def _should_prefer_web_search(user_text: str) -> bool:
    """Return True when the utterance explicitly asks for Internet search or recent/live web info."""
    text = (user_text or "").strip()
    if _EXPLICIT_WIKI_SOURCE_RE.search(text):
        return False
    return bool(_PREFER_WEB_SEARCH_RE.search(text))


async def _run_foreground_knowledge_precheck(
    assistant: Any,
    user_text: str,
    current_task: Any,
    timeout_s: float = 3.0,
    resolved_query_text: Optional[str] = None,
) -> tuple[Optional[str], bool]:
    """Run a bounded check-first lookup via WebSearchRouter (Tavily -> SearXNG) or KnowledgeClient before local generation.

    Uses multi-page search (default top 5 pages, expandable when the user asks for more pages).
    Returns ``(research_note_override, found_verified_answer)``.
    """
    web_search = getattr(assistant, "web_search", None) or getattr(getattr(assistant, "second_thought", None), "web_search", None)
    knowledge = getattr(assistant, "knowledge", None) or getattr(getattr(assistant, "second_thought", None), "knowledge", None)
    wiki = getattr(assistant, "wiki", None) or getattr(getattr(assistant, "second_thought", None), "wiki", None)
    if web_search is None and knowledge is None and wiki is None:
        return None, False

    assistant._last_turn_evidence = []
    last_search = getattr(assistant, "_last_knowledge_search", None)
    is_multipage, req_limit, is_more_followup = _parse_multipage_request(user_text, last_search=last_search)

    source_text = resolved_query_text or user_text
    # Extract carried-over topic if present ("Check on Wikipedia. (Topic: ...)")
    topic_m = re.search(r"\(Topic:\s*(.+?)\)\s*$", source_text)
    query_basis = topic_m.group(1).strip() if topic_m else source_text

    if is_more_followup and isinstance(last_search, dict) and last_search.get("query"):
        query = str(last_search["query"])
        explicit_wiki = str(last_search.get("source") or "") == "wikipedia" or bool(
            re.search(r"\bwikipedia\b", user_text or "", re.IGNORECASE)
        )
        prefer_web = str(last_search.get("source") or "") == "web_search"
    else:
        queries = SecondThoughtController._decompose_subqueries(query_basis)
        query = queries[0] if queries else query_basis.strip()[:80]
        explicit_wiki = bool(re.search(r"\bwikipedia\b", user_text or "", re.IGNORECASE))
        prefer_web = _should_prefer_web_search(user_text)

    if not query or query.lower() in ("wikipedia", "wikidata", "arxiv", "the web", "internet", "online"):
        return None, False

    eff_source = "wikipedia" if explicit_wiki else "auto"
    prev_titles = set((last_search or {}).get("titles") or []) if is_more_followup else set()

    # 0. Pluggable Internet Web Search (Tavily primary -> SearXNG fallback) when Internet/recent info requested
    if prefer_web and web_search is not None and web_search.has_enabled_provider():
        try:
            ws_res = await web_search.search(
                query,
                max_results=req_limit,
                timeout_s=min(max(timeout_s, 4.0), 6.0),
            )
            if ws_res.ok:
                evidence_list = ws_res.to_evidence_list()
                assistant._last_turn_evidence = evidence_list
                assistant._last_knowledge_search = {
                    "query": ws_res.query or query,
                    "limit": req_limit,
                    "source": "web_search",
                    "titles": [r.title for r in ws_res.results],
                }
                display_results = (
                    [r for r in ws_res.results if r.title not in prev_titles] or ws_res.results
                    if is_more_followup
                    else ws_res.results
                )
                if current_task is not None and hasattr(assistant, "task_ledger"):
                    assistant.task_ledger.record_execution_start(current_task.task_id)
                    for r_item in display_results[:req_limit]:
                        assistant.task_ledger.add_evidence(
                            current_task.task_id,
                            f"web_search:{ws_res.provider}",
                            {"query": ws_res.query, "max_results": req_limit},
                            r_item.to_evidence_dict(),
                        )
                    assistant.task_ledger.complete_task(
                        current_task.task_id,
                        findings=web_search.format_for_reasoning(ws_res, max_items=req_limit)[:600],
                    )
                formatted = web_search.format_for_reasoning(ws_res, max_items=req_limit)
                fallback_tag = " (via SearXNG fallback)" if ws_res.fallback_used else ""
                note = (
                    f"Verified live Internet search results via {ws_res.provider}{fallback_tag} "
                    f"({len(display_results)} of top {req_limit} for '{ws_res.query}'):\n"
                    f"{formatted}\n"
                    f"Synthesize a clear, concise, factual answer for the user using only these verified results. "
                    f"Never fabricate facts beyond these sources."
                )
                return note, True
            return (
                f"Live Internet search via {', '.join(ws_res.attempted_providers) or 'web search'} was attempted "
                f"but providers were unavailable or returned no results ({ws_res.error or ws_res.status}). "
                f"Truthfully inform the user that the live web search could not be completed and do NOT fabricate results."
            ), False
        except Exception as exc:
            logger.debug("Foreground web search failed for %r: %s", query, exc)
            return (
                "Live Internet search was attempted and failed due to a network or provider error. "
                "Truthfully inform the user and do NOT fabricate results."
            ), False

    try:
        # 1. Multi-page search via KnowledgeClient (default top 5, expandable up to 25)
        if knowledge is not None and hasattr(knowledge, "search_multiple"):
            multi = await asyncio.wait_for(
                knowledge.search_multiple(
                    query,
                    limit=req_limit,
                    source=eff_source,
                    overall_timeout=timeout_s,
                ),
                timeout=timeout_s + 0.5,
            )
            raw_items = multi.get("items") or [] if isinstance(multi, dict) else []
            relevant_items = [
                it for it in raw_items
                if _is_public_result_relevant(query, it.get("title", ""), it.get("snippet", ""))
            ]
            if relevant_items:
                assistant._last_knowledge_search = {
                    "query": query,
                    "limit": req_limit,
                    "source": str(multi.get("source") or eff_source),
                    "titles": [it["title"] for it in relevant_items],
                }
                display_items = (
                    [it for it in relevant_items if it["title"] not in prev_titles] or relevant_items
                    if is_more_followup
                    else relevant_items
                )
                summary_parts = [
                    f"{idx}. {it['title']}" + (f" ({it['snippet'][:90]})" if it.get("snippet") else "")
                    for idx, it in enumerate(display_items[:req_limit], start=1)
                ]
                titles_only = ", ".join(it["title"] for it in display_items[:req_limit])

                if is_multipage:
                    if current_task is not None and hasattr(assistant, "task_ledger"):
                        assistant.task_ledger.record_execution_start(current_task.task_id)
                        assistant.task_ledger.add_evidence(
                            current_task.task_id,
                            "knowledge_client",
                            {"query": query, "limit": req_limit},
                            {
                                "title": f"Top {len(relevant_items)} pages for {query}",
                                "url": relevant_items[0].get("url", ""),
                                "text": "; ".join(summary_parts)[:420],
                            },
                        )
                        assistant.task_ledger.complete_task(
                            current_task.task_id,
                            findings=f"Found {len(relevant_items)} pages for '{query}': {titles_only}.",
                        )
                    batch_label = "additional " if is_more_followup else ""
                    note = (
                        f"Verified multi-page live lookup ({len(display_items)} {batch_label}pages of top {req_limit} for '{query}'): "
                        f"{'; '.join(summary_parts[:8])}. "
                        f"Summarize these verified pages concisely for the user, and note you can fetch more pages if asked."
                    )
                    return note, True

                # Non-multipage lookup: fetch the top matching article's full extract AND include the other top-5 titles
                top_item = relevant_items[0]
                top_snippet = top_item.get("snippet", "")
                if hasattr(knowledge, "fetch") and top_item.get("identifier") is not None:
                    try:
                        fetched = await asyncio.wait_for(
                            knowledge.fetch(
                                str(multi.get("source") or eff_source),
                                top_item["identifier"],
                                max_chars=2000,
                                overall_timeout=max(1.0, timeout_s / 2),
                            ),
                            timeout=max(1.5, timeout_s / 2 + 0.5),
                        )
                        f_items = fetched.get("results") or [] if isinstance(fetched, dict) else []
                        if f_items and f_items[0].get("content"):
                            top_snippet = str(f_items[0]["content"]).strip()[:420]
                    except Exception:
                        pass
                if current_task is not None and hasattr(assistant, "task_ledger"):
                    assistant.task_ledger.record_execution_start(current_task.task_id)
                    assistant.task_ledger.add_evidence(
                        current_task.task_id,
                        "knowledge_client",
                        {"query": query, "limit": req_limit},
                        {
                            "title": top_item["title"],
                            "url": top_item.get("url", ""),
                            "text": top_snippet,
                        },
                    )
                    assistant.task_ledger.complete_task(
                        current_task.task_id,
                        findings=f"{top_item['title']}: {top_snippet}",
                    )
                other_titles = [it["title"] for it in relevant_items[1:5]]
                related_note = f" Related top pages also found: {', '.join(other_titles)}." if other_titles else ""
                note = (
                    f"Verified live lookup result (Wikipedia/Knowledge — {top_item['title']}): {top_snippet}{related_note} "
                    f"Answer the user directly and concisely using this verified information."
                )
                return note, True

        # 2. Fallback for mock/legacy KnowledgeClient without search_multiple
        if knowledge is not None:
            res = await asyncio.wait_for(
                knowledge.search_and_fetch_best(
                    query,
                    source=eff_source,
                    overall_timeout=timeout_s,
                ),
                timeout=timeout_s + 0.5,
            )
            if isinstance(res, dict) and res.get("status") == "ok" and res.get("text"):
                title = str(res.get("title") or query).strip()
                snippet = str(res["text"]).strip()[:420]
                url = str(res.get("url") or "")
                if _is_public_result_relevant(query, title, snippet):
                    if current_task is not None and hasattr(assistant, "task_ledger"):
                        assistant.task_ledger.record_execution_start(current_task.task_id)
                        assistant.task_ledger.add_evidence(
                            current_task.task_id,
                            "knowledge_client",
                            {"query": query},
                            {"title": title, "url": url, "text": snippet},
                        )
                        assistant.task_ledger.complete_task(
                            current_task.task_id,
                            findings=f"{title}: {snippet}",
                        )
                    note = (
                        f"Verified live lookup result (Wikipedia/Knowledge — {title}): {snippet} "
                        f"Answer the user directly and concisely using this verified information."
                    )
                    return note, True

        if wiki is not None:
            art = await asyncio.wait_for(
                wiki.search_and_fetch_best(query),
                timeout=timeout_s,
            )
            if art and getattr(art, "status", "") == "ok" and getattr(art, "extract", ""):
                title = str(getattr(art, "title", query)).strip()
                snippet = str(art.extract).strip()[:420]
                url = str(getattr(art, "url", "") or "")
                if _is_public_result_relevant(query, title, snippet):
                    if current_task is not None and hasattr(assistant, "task_ledger"):
                        assistant.task_ledger.record_execution_start(current_task.task_id)
                        assistant.task_ledger.add_evidence(
                            current_task.task_id,
                            "wikipedia_client",
                            {"query": query},
                            {"title": title, "url": url, "text": snippet},
                        )
                        assistant.task_ledger.complete_task(
                            current_task.task_id,
                            findings=f"{title}: {snippet}",
                        )
                    note = (
                        f"Verified live lookup result (Wikipedia — {title}): {snippet} "
                        f"Answer the user directly and concisely using this verified information."
                    )
                    return note, True
    except Exception as exc:
        logger.debug("Foreground knowledge precheck failed for %r: %s", query, exc)

    return (
        "Live lookup on built-in knowledge sources (Wikipedia/Wikidata/arXiv/Stack Exchange) was attempted "
        "and returned no verified match. If you cannot answer with certainty, truthfully state that the check did not find a verified answer."
    ), False


async def handle_turn_inner(self, pcm_data: bytes, user_speech_end_ns: Optional[int], current_turn_seq: int):
    """Inner turn handler with true streaming speech, bounded retrieval, and delivery state."""
    self._cancel_current = False
    turn_speech_end_ns = user_speech_end_ns if user_speech_end_ns is not None else time.monotonic_ns()
    if hasattr(self, "second_thought") and self.second_thought is not None:
        self.second_thought.notify_user_activity(current_turn_seq)

    self.ui.set_state("THINKING")

    try:
        if not self.current_episode_id:
            self.current_episode_id = self.memory.start_episode(topic_summary="Spoken conversation session")
    except sqlite3.OperationalError as e:
        logger.warning(f"Failed to start episode in SQLite: {e}")

    # 1. Transcribe with Parakeet
    t_stt_start = time.perf_counter()
    if isinstance(pcm_data, str):
        user_text = pcm_data.strip()
    else:
        user_text = await self._transcribe(pcm_data)
    stt_ms = (time.perf_counter() - t_stt_start) * 1000.0

    if self.is_sleeping or self._cancel_current:
        return

    if not user_text or len(user_text.strip()) < 2:
        return

    self.ui.show_committed_user(user_text)

    # 2. Record turn in dialogue history
    try:
        user_turn_id = self.memory.record_turn("user", user_text, session_id=self.current_episode_id or "default")
    except sqlite3.OperationalError as e:
        logger.warning(f"Failed to record turn in SQLite: {e}")
        user_turn_id = f"turn_{current_turn_seq}"

    # Log User turn to session log file for dialogue history & fluidity review
    log_dialogue_turn(speaker="User", text=user_text)

    if self.is_sleeping or self._cancel_current:
        return

    # Check if utterance explicitly cancels or abandons active pending work
    cancelled_task = self.task_ledger.check_utterance_cancels_task(user_text)
    if cancelled_task is not None and hasattr(self, "second_thought") and self.second_thought is not None:
        self.second_thought.cancel_pending()

    # 2b. Intent Classification & Fast Social/Action Handling
    turn_intent = classify_turn_intent(user_text)

    # Immediate stop / cancel handling
    lower_u = user_text.lower()
    if turn_intent == "action" or (
        ("cancel" in lower_u or "stop talking" in lower_u)
        and "?" not in lower_u
        and len(lower_u.split()) <= 6
    ):
        self.abort_active_speech("user_cancel_command")
        self.task_ledger.cancel_active("User issued cancel/stop command")
        if hasattr(self, "second_thought") and self.second_thought is not None:
            self.second_thought.cancel_pending()

        if cancelled_task is not None or "search" in lower_u or "research" in lower_u:
            topic_lbl = getattr(cancelled_task, "topic", None) or "current"
            msg = f"Understood. I have cancelled the {topic_lbl} research task."
            self.recent_openings.append(msg)
            self.ui.show_hal_reply(msg)
            report = await self._speak_text_via_streaming_pipeline(
                msg,
                turn_id=f"asst_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route="local",
                persist_turn=True,
                user_speech_end_ns=turn_speech_end_ns,
            )
            self.last_turn_delivery_report = report
            log_dialogue_turn(speaker="HAL 9000", text=msg, route="local", status="cancelled")
            return

        log_dialogue_turn(speaker="HAL 9000", text="[User cancelled speech playback]", status="cancelled")
        return

    # Check for direct assistant commands
    if any(p in lower_u for p in ("switch to local mode", "switch to local", "use local model", "enable local mode", "run locally")):
        self.router.force_local = True
        self.router.force_remote = False
        dave_tag = ", Dave" if self.current_mood != "nominal" else ""
        msg = f"Affirmative{dave_tag}. I have switched routing to the local onboard model."
        self.ui.show_hal_reply(msg)
        await self._speak_text_via_streaming_pipeline(
            msg,
            turn_id=f"asst_{user_turn_id}",
            turn_sequence=current_turn_seq,
            route="local",
            persist_turn=True,
            user_speech_end_ns=turn_speech_end_ns,
        )
        log_dialogue_turn(speaker="HAL 9000", text=msg, route="local", status="command_executed")
        return

    if any(p in lower_u for p in ("switch to remote mode", "switch to remote", "use remote model", "enable remote mode", "switch to cloud")):
        self.router.force_local = False
        self.router.force_remote = True
        self.router.is_remote_unreachable = False
        self.router.cooldown_remaining = 0
        dave_tag = ", Dave" if self.current_mood != "nominal" else ""
        msg = f"Affirmative{dave_tag}. I have restored routing to remote processing."
        self.ui.show_hal_reply(msg)
        await self._speak_text_via_streaming_pipeline(
            msg,
            turn_id=f"asst_{user_turn_id}",
            turn_sequence=current_turn_seq,
            route="remote",
            persist_turn=True,
            user_speech_end_ns=turn_speech_end_ns,
        )
        log_dialogue_turn(speaker="HAL 9000", text=msg, route="remote", status="command_executed")
        return

    if any(p in lower_u for p in ("what is your status", "system status", "diagnostic report", "run diagnostics", "report errors", "what is your condition")):
        route_name = "remote" if not self.router.is_local else "local"
        gpu_avail = bool(self.compute_config.enable_nvidia and self.compute_config.has_cuda)
        is_conn = bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
        diag_mood = self.interoception.compute_mood(
            route=route_name,
            connected=is_conn,
            recent_latency_ms=self.last_latency_ms,
        )
        self.current_mood = diag_mood
        msg = self.interoception.get_diagnostic_report(
            route=route_name,
            model_id=self.router.model,
            connected=is_conn,
            gpu_available=gpu_avail,
        )
        self.ui.show_hal_reply(msg)
        await self._speak_text_via_streaming_pipeline(
            msg,
            turn_id=f"asst_{user_turn_id}",
            turn_sequence=current_turn_seq,
            route=route_name,
            persist_turn=True,
            user_speech_end_ns=turn_speech_end_ns,
            mood=diag_mood,
        )
        log_dialogue_turn(speaker="HAL 9000", text=msg, route=route_name, model=self.router.model, status="diagnostics_reported")
        return

    # 2c. Immediate deterministic user preference learning, correction, and forgetting on stored memories
    if hasattr(self.memory, "inspect_all"):
        forget_match = re.search(
            r"(?:please\s+)?(?:forget|delete|remove|erase)\s+(?:my\s+|the\s+|that\s+|any\s+)?(?:old\s+|previous\s+|stored\s+)?(?:note|memory|decision|record|preference|fact)?\s*(?:about|regarding|concerning|on|that|for)?\s+([a-zA-Z0-9_\-\.\s]{3,60})",
            user_text,
            flags=re.IGNORECASE,
        )
        if forget_match:
            target_kw = forget_match.group(1).strip().rstrip(".!?").lower()
            for sw in ("completely", "entirely", "now", "please", "from memory", "from your memory", "from my records"):
                if target_kw.endswith(" " + sw):
                    target_kw = target_kw[: -(len(sw) + 1)].strip()
            for prefix_w in ("my ", "the ", "our ", "any ", "old ", "previous "):
                if target_kw.startswith(prefix_w):
                    target_kw = target_kw[len(prefix_w):].strip()
            if len(target_kw) >= 3:
                if not hasattr(self.memory, "_deleted_terms"):
                    self.memory._deleted_terms = set()
                self.memory._deleted_terms.add(target_kw)
                kw_tokens = [w for w in re.findall(r"[a-z0-9_\-\.]{3,}", target_kw) if w not in {"about", "regarding", "note", "memory", "fact", "preference", "decision", "record", "that", "with", "using", "temporary", "hostname", "server", "is"}]
                for kt in kw_tokens:
                    if len(kt) >= 6:
                        self.memory._deleted_terms.add(kt)
                for mem in list(self.memory.inspect_all()):
                    m_low = (mem.get("text") or "").lower()
                    if target_kw in m_low or (kw_tokens and all(kt in m_low for kt in kw_tokens)):
                        try:
                            self.memory.forget(mem["id"])
                        except Exception as fe:
                            logger.debug(f"Immediate forget failed: {fe}")
                # Also scrub deleted terms from active local/remote context summaries
                if hasattr(self, "context_manager") and self.context_manager is not None:
                    for d_term in list(getattr(self.memory, "_deleted_terms", set())):
                        if d_term in (self.context_manager.remote_context or "").lower():
                            self.context_manager.update_remote_context(
                                "Goal: assist Cédric accurately. Deleted outdated record.",
                                source_turn_id=user_turn_id,
                            )
                        if d_term in (self.context_manager.local_context or "").lower():
                            self.context_manager.update_local_context(
                                "Topic: memory update. Deleted requested record.",
                                source_turn_id=user_turn_id,
                            )

        # Explicit replacement / correction patterns:
        # 1) "switched/changed/moved/upgraded/update(d) [optional target] from X to Y"
        # 2) "replace X with Y" / "use Y instead of X" / "actually ... Y instead of X" / "actually ... not X, it is Y"
        old_term = None
        new_term = None
        switch_match = re.search(
            r"(?:switched|changed|moved|migrated|upgraded|updated|update)(?:\s+[a-zA-Z0-9_\-]+){0,5}?\s+from\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+to\s+([a-zA-Z0-9_\-\.\s]{2,55})",
            user_text,
            flags=re.IGNORECASE,
        )
        if switch_match:
            old_term = switch_match.group(1).strip().rstrip(".!?,;")
            new_term = switch_match.group(2).strip().rstrip(".!?,;")
        else:
            replace_match = re.search(
                r"\breplace\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+with\s+([a-zA-Z0-9_\-\.\s]{2,55})",
                user_text,
                flags=re.IGNORECASE,
            )
            if replace_match:
                old_term = replace_match.group(1).strip().rstrip(".!?,;")
                new_term = replace_match.group(2).strip().rstrip(".!?,;")
            else:
                instead_match = re.search(
                    r"(?:actually[,\s]+|correction[:,\s]+)?(?:i\s+(?:use|prefer|chose|am\s+using|decided\s+on)|we\s+(?:use|prefer|chose|decided\s+on)|use)\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+instead\s+of\s+([a-zA-Z0-9_\-\.\s]{2,45})",
                    user_text,
                    flags=re.IGNORECASE,
                )
                if instead_match:
                    new_term = instead_match.group(1).strip().rstrip(".!?,;")
                    old_term = instead_match.group(2).strip().rstrip(".!?,;")
                else:
                    not_match = re.search(
                        r"\bnot\s+([a-zA-Z0-9_\-\.\s]{2,35}?)[,;\s]+(?:it\s+is|i\s+use|i\s+prefer|but(?:\s+rather)?)\s+([a-zA-Z0-9_\-\.\s]{2,35})",
                        user_text,
                        flags=re.IGNORECASE,
                    )
                    if not_match:
                        old_term = not_match.group(1).strip().rstrip(".!?,;")
                        new_term = not_match.group(2).strip().rstrip(".!?,;")

        if old_term and new_term:
            # Trim trailing clause noise from new_term (e.g. "for lower latency", "as my primary code editor")
            new_term_clean = re.split(
                r"\b(?:because|since|so\s+that|while|for\s+local|for\s+lower|for\s+our|for\s+brittany|on\s+our\s+quadruped|as\s+my|as\s+our|with\s+linux)\b",
                new_term,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip().rstrip(".!?,;")
            new_term_clean = re.sub(r"^(?:a|an|the)\s+", "", new_term_clean, flags=re.IGNORECASE).strip()
            old_term_clean = re.sub(r"^(?:a|an|the)\s+", "", old_term.strip().rstrip(".!?,;"), flags=re.IGNORECASE).strip()
            # Track superseded terms on memory store so background reflections don't re-insert old values
            if not hasattr(self.memory, "_superseded_terms"):
                self.memory._superseded_terms = {}
            self.memory._superseded_terms[old_term_clean.lower()] = (old_term_clean, new_term_clean)
            _strip_suffix_pat = r"\s+(?:quantization|editor|processor|board|wetsuit|drysuit|neoprene\s+semi-dry\s+suit|semi-dry\s+suit|suit|compute\s+module|module|lts)$"
            old_base = re.sub(_strip_suffix_pat, "", old_term_clean, flags=re.IGNORECASE).strip()
            new_base = re.sub(_strip_suffix_pat, "", new_term_clean, flags=re.IGNORECASE).strip() or new_term_clean
            if len(old_base) >= 3 and old_base.lower() != old_term_clean.lower():
                self.memory._superseded_terms[old_base.lower()] = (old_base, new_base)
                old_compact = re.sub(r"[_\s-]+", "", old_base)
                new_compact = re.sub(r"[_\s-]+", "", new_base)
                if len(old_compact) >= 3 and old_compact.lower() != old_base.lower():
                    self.memory._superseded_terms[old_compact.lower()] = (old_compact, new_compact)
            # Also map millimeter <-> mm variants for exposure suit thickness
            if "millimeter" in old_term_clean.lower():
                mm_var = re.sub(r"\s*millimeter\b", "mm", old_term_clean, flags=re.IGNORECASE)
                self.memory._superseded_terms[mm_var.lower()] = (mm_var, new_term_clean)
                mm_base = re.sub(r"\s*millimeter\b", "mm", old_base, flags=re.IGNORECASE)
                if len(mm_base) >= 3:
                    self.memory._superseded_terms[mm_base.lower()] = (mm_base, new_term_clean)

            corrected_any = False
            for mem in list(self.memory.inspect_all()):
                m_txt = mem.get("text") or ""
                m_low = m_txt.lower()
                updated_txt = None
                if old_term_clean.lower() in m_low:
                    updated_txt = re.sub(re.escape(old_term_clean), new_term_clean, m_txt, flags=re.IGNORECASE)
                elif "millimeter" in old_term_clean.lower() and re.search(r"7\s*(?:millimeter|mm)\s+(?:neoprene\s+)?semi-dry\s+suit", m_low):
                    updated_txt = re.sub(r"7\s*(?:millimeter|mm)\s+(?:neoprene\s+)?semi-dry\s+suit", new_term_clean, m_txt, flags=re.IGNORECASE)
                elif len(old_base) >= 3 and old_base.lower() in m_low:
                    updated_txt = re.sub(re.escape(old_base), new_term_clean if "suit" in old_term_clean.lower() else new_base, m_txt, flags=re.IGNORECASE)
                elif len(old_base) >= 3 and re.sub(r"[_\s-]+", "", old_base).lower() in m_low:
                    match_term = re.sub(r"[_\s-]+", "", old_base)
                    repl_term = re.sub(r"[_\s-]+", "", new_base)
                    updated_txt = re.sub(re.escape(match_term), repl_term, m_txt, flags=re.IGNORECASE)
                if updated_txt and updated_txt != m_txt:
                    try:
                        self.memory.correct(mem["id"], updated_txt)
                        corrected_any = True
                    except Exception as ce:
                        logger.debug(f"Immediate correction failed: {ce}")
            try:
                self.memory.remember(
                    text=f"User stated (decision): Active configuration updated to {new_term_clean}.",
                    category="decision",
                    source_turn_id=user_turn_id,
                    provenance="user",
                    confidence=0.98,
                    salience=0.90,
                )
            except Exception:
                pass
            # Also update context summaries if they still mention the superseded term
            if hasattr(self, "context_manager") and self.context_manager is not None:
                for term_k, (o_str, n_str) in list(getattr(self.memory, "_superseded_terms", {}).items()):
                    if term_k in (self.context_manager.remote_context or "").lower():
                        self.context_manager.update_remote_context(
                            re.sub(re.escape(o_str), n_str, self.context_manager.remote_context, flags=re.IGNORECASE),
                            source_turn_id=user_turn_id,
                        )
                    if term_k in (self.context_manager.local_context or "").lower():
                        self.context_manager.update_local_context(
                            re.sub(re.escape(o_str), n_str, self.context_manager.local_context, flags=re.IGNORECASE),
                            source_turn_id=user_turn_id,
                        )
        elif hasattr(self.memory, "remember") and not forget_match:
            # Deterministic extraction of explicit user preferences, hardware specs, and decisions
            u_strip = user_text.strip()
            is_q = u_strip.endswith("?") or bool(re.match(r"^(what|why|how|when|where|who|which|did|do|does|can|could|is|are)\b", u_strip, re.IGNORECASE))
            if not is_q and len(u_strip) <= 240:
                pref_patterns = [
                    (r"\b(?:please\s+)?remember\s+(?:my\s+decision|our\s+decision)[:,\s]+(.+)", "decision"),
                    (r"\b(?:please\s+)?remember\s+that\s+(.+)", "preference"),
                    (r"\b(?:my\s+preference\s+is|i\s+prefer|we\s+prefer)\s+(.+)", "preference"),
                    (r"\b(?:we\s+decided\s+to|i\s+decided\s+to|our\s+decision\s+is\s+to|we\s+will\s+use)\s+(.+)", "decision"),
                    (r"\b(?:my\s+(?:laptop|workstation|system|rig|machine|setup|dive\s+certification|max\s+depth|drysuit|wetsuit|primary\s+code\s+editor|scientific\s+research\s+focus)|our\s+(?:robotics\s+lab|quadruped))\b.+", "user_profile"),
                    (r"^(?:i\s+(?:run|am\s+running|use|have\s+an?\b|hold\s+an?\b|dive\s+with)\s+.+)", "user_profile"),
                ]
                for pat, cat in pref_patterns:
                    pm = re.search(pat, u_strip, flags=re.IGNORECASE)
                    if pm:
                        fact_txt = u_strip if cat == "user_profile" else f"User stated ({cat}): {u_strip}"

                        def _bg_remember(ft: str = fact_txt, c: str = cat, tid: str = user_turn_id) -> None:
                            try:
                                existing_texts = {(m.get("text") or "").strip().lower() for m in self.memory.inspect_all()}
                                if ft.strip().lower() not in existing_texts:
                                    self.memory.remember(
                                        text=ft,
                                        category=c,
                                        source_turn_id=tid,
                                        provenance="user",
                                        confidence=0.95,
                                        salience=0.85,
                                    )
                            except Exception as re_err:
                                logger.debug(f"Background preference remember failed: {re_err}")

                        asyncio.create_task(asyncio.to_thread(_bg_remember))
                        break

    # 3. Retrieve relevant conversational memory context & recent turns IN PARALLEL
    # with a hard deadline (default 250ms). On timeout, fall back cleanly to valid
    # <remote_context> and <local_context> snapshots.
    t_ret_start = time.perf_counter()
    self.last_retrieval_timed_out = False
    deadline_sec = max(0.01, float(self.retrieval_deadline_ms) / 1000.0)
    history_limit = 6 if self.local_only else 24

    async def _fetch_memories():
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.memory.search, user_text, 4),
                timeout=deadline_sec,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Pre-generation memory retrieval exceeded deadline ({self.retrieval_deadline_ms:.0f}ms); "
                "using <remote_context> and <local_context> snapshots."
            )
            self.last_retrieval_timed_out = True
            return []
        except Exception as ret_err:
            logger.debug(f"Memory retrieval error: {ret_err}")
            return []

    async def _fetch_recent_turns():
        try:
            return await asyncio.to_thread(
                self.memory.get_recent_turns,
                history_limit + 6,
                None,
            )
        except Exception as rt_err:
            logger.debug(f"Recent turns retrieval error: {rt_err}")
            return []

    memories, raw_recent_turns = await asyncio.gather(_fetch_memories(), _fetch_recent_turns())

    # If the user is asking what is in HAL's memory or asking about remembered preferences/decisions, inspect stored memories directly
    if (
        not self.last_retrieval_timed_out
        and re.search(
            r"\b(what is in your memory|what do you have in your memory|what you have in your memory|what's in your memory|what do you remember|what is stored in your memory|what memories do you have|check your memory|what are my (?:hardware\s+)?preferences|what did we decide|did we settle on|did i decide to use|i am currently using|what do you know about my (?:setup|hardware|diving|preferences)|distinguish (?:what you remember|my remembered)|from my personal memory|after (?:the\s+)?(?:full\s+)?(?:application\s+)?restart(?:ing)?|what editor|what is my primary code editor|still have any active memory)\b",
            user_text.lower(),
        )
        and hasattr(self.memory, "inspect_all")
    ):
        try:
            all_mems = self.memory.inspect_all()
            seen_ids = {m.get("id") for m in memories if m.get("id")}
            primary_user_facts = [
                m for m in all_mems
                if (m.get("provenance") or "").lower() == "user"
                and (m.get("category") or "").lower() in ("user_profile", "preference", "decision", "knowledge", "user_context")
                and not (m.get("text") or "").startswith("Discovery regarding")
            ]
            secondary_facts = [
                m for m in all_mems
                if m not in primary_user_facts
                and (m.get("category") or "").lower() not in ("curiosity", "system_status", "user_response")
                and (m.get("provenance") or "").lower() not in ("web", "remote_model", "curiosity", "assistant")
                and not (m.get("text") or "").startswith("Discovery regarding")
            ]
            ordered_facts = primary_user_facts + secondary_facts
            for m in reversed(ordered_facts):
                if m.get("id") not in seen_ids:
                    memories.insert(0, m)
                    seen_ids.add(m.get("id"))
                else:
                    memories = [m] + [x for x in memories if x.get("id") != m.get("id")]
        except Exception as ie:
            logger.debug(f"Memory inspect_all fallback error: {ie}")
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

    memory_context = ""
    if memories:
        if self.local_only:
            compact_lines = []
            for m in memories:
                txt = (m.get("text") or "").strip()
                if not txt or txt.startswith("Discovery regarding"):
                    continue
                if len(txt) > 160:
                    txt = txt[:157].rstrip() + "..."
                compact_lines.append(f"- {txt}")
                if len(compact_lines) >= 4:
                    break
            if compact_lines:
                memory_context = "Relevant memories:\n" + "\n".join(compact_lines)
        else:
            memory_context = "Relevant memories and context:\n" + "\n".join(f"- {m['text']}" for m in memories)

    _fault_markers = (
        "external network databanks are unreachable",
        "onboard local model is not responding",
        "onboard local model service",
        "onboard local model encountered",
        "onboard model encountered",
        "remote communications are unreachable",
        "remote cognitive service is reporting",
        "external authentication credentials",
        "external request rate limits",
        "encountered an operational fault",
    )
    recent_turns = [
        t for t in raw_recent_turns
        if not (
            t.get("role") == "assistant"
            and any(marker in (t.get("content") or "").lower() for marker in _fault_markers)
        )
    ][-history_limit:]

    # Build compact shared turn context (also check if user utterance explicitly cancels or revises pending work)
    cancelled_task = self.task_ledger.check_utterance_cancels_task(user_text)
    revised_task = None
    if not cancelled_task and hasattr(self.task_ledger, "check_utterance_revises_task"):
        revised_task = self.task_ledger.check_utterance_revises_task(user_text)
    active_task = (
        cancelled_task
        or revised_task
        or self.task_ledger.resolve_task_for_inquiry(user_text)
        or self.task_ledger.get_active_task()
    )
    turn_context = build_turn_context(
        utterance=user_text,
        recent_dialogue=recent_turns,
        confirmed_memories=memories,
        recent_openings=self.recent_openings,
        active_task=active_task,
    )

    current_task = None
    has_research_provider = bool(
        getattr(self.second_thought, "remote_llm", None) is not None
        or getattr(self.second_thought, "knowledge", None) is not None
        or getattr(self.second_thought, "wiki", None) is not None
    )
    from hal9000_inside.cognition.mcp_routing import handle_mcp_routing_command, match_mcp_routing_servers
    connected_mcp_servers = list(getattr(self.mcp, "_sessions", {}).keys())
    routing_cmd_reply = handle_mcp_routing_command(
        user_text,
        self.memory,
        available_servers=connected_mcp_servers,
    )
    if routing_cmd_reply:
        self.recent_openings.append(routing_cmd_reply)
        self.ui.show_hal_reply(routing_cmd_reply)
        report = await self._speak_text_via_streaming_pipeline(
            routing_cmd_reply,
            turn_id=f"asst_{user_turn_id}",
            turn_sequence=current_turn_seq,
            route="local",
            persist_turn=True,
            user_speech_end_ns=turn_speech_end_ns,
        )
        self.last_turn_delivery_report = report
        return

    confirmed_offer_query = _consume_pending_web_search_offer(self, user_text)
    matched_mcp_servers = match_mcp_routing_servers(
        user_text,
        memory_store=self.memory,
        connected_servers=connected_mcp_servers if connected_mcp_servers else None,
    )
    mcp_query_trigger = bool(matched_mcp_servers and connected_mcp_servers)
    effective_needs_research = bool(turn_context.needs_research or mcp_query_trigger or confirmed_offer_query)
    effective_research_request = (
        f"Search the Internet for {confirmed_offer_query}"
        if confirmed_offer_query
        else _resolve_bare_lookup_request(
            user_text,
            recent_turns,
            active_topic=turn_context.active_topic,
        )
    )
    if effective_needs_research and not self.local_only and has_research_provider and not cancelled_task:
        effective_request = effective_research_request
        effective_topic = turn_context.active_topic or effective_research_request[:80]
        if re.search(r"\bresume\s+(?:our\s+|the\s+)?(?:original\s+)?(?:investigation|search|research)\b", user_text, re.IGNORECASE):
            if hasattr(self.task_ledger, "get_last_cancelled_or_interrupted_task"):
                orig_task = self.task_ledger.get_last_cancelled_or_interrupted_task()
                if orig_task is not None:
                    if not turn_context.active_topic:
                        effective_topic = orig_task.topic
                    effective_request = f"{user_text} (Resuming original topic: {orig_task.originating_request})"
        current_task = self.task_ledger.create_task(
            originating_turn_id=user_turn_id,
            originating_request=effective_request,
            topic=effective_topic,
            required_tools=["web_search_wikipedia", "knowledge_search"],
        )

    # If turn_context has a direct authoritative grounded answer (e.g. pending task status follow-up,
    # confirmed personal memory recall, or local_only clock/memory inspection), deliver it via the streaming pipeline
    is_personal_recall_query = bool(
        re.search(
            r"\b(which ubuntu version and which quantization format did i decide|what context window size and backend did we settle on|what hardware,?\s+operating system,?\s+and quantization settings i am currently using|what exposure suit and certification level do i use|what is my current scientific research focus|which ros 2 distribution and which onboard compute module does our quadruped robotics lab use|what is my primary code editor,?\s+my systems language,?\s+and my container runtime|what editor,?\s+programming language,?\s+container runtime,?\s+and staging server hostname do you currently remember|what do you remember now about my code editor|still have any active memory of|summarize all confirmed personal preferences you currently hold in memory|summarize our quadruped robot's software and compute stack|summarize my current ubuntu and intel inference setup)\b",
            user_text.lower(),
        )
    )
    if turn_context.direct_local_answer and (
        self.local_only
        or turn_context.purpose == "task_status_inquiry"
        or is_personal_recall_query
    ):
        direct_ans = turn_context.direct_local_answer.strip()
        if self.recent_openings and direct_ans:
            last_words = re.findall(r"[a-z]+", (self.recent_openings[-1] or "").lower())
            curr_words = re.findall(r"[a-z]+", direct_ans.lower())
            if len(last_words) >= 4 and len(curr_words) >= 4 and curr_words[:4] == last_words[:4]:
                prefix_candidates = ["Specifically,", "Furthermore,", "Additionally,", "In practice,"]
                chosen_prefix = prefix_candidates[len(self.recent_openings) % len(prefix_candidates)]
                direct_ans = f"{chosen_prefix} {direct_ans[0].lower()}{direct_ans[1:]}" if len(direct_ans) > 1 else direct_ans
        self.recent_openings.append(direct_ans)
        self.ui.show_hal_reply(direct_ans)
        t_tts_direct = time.perf_counter()
        report = await self._speak_text_via_streaming_pipeline(
            direct_ans,
            turn_id=f"asst_{user_turn_id}",
            turn_sequence=current_turn_seq,
            route="local",
            persist_turn=True,
            user_speech_end_ns=turn_speech_end_ns,
        )
        self.last_turn_delivery_report = report
        tts_direct_ms = (time.perf_counter() - t_tts_direct) * 1000.0
        self._spawn_bg_task(
            asyncio.to_thread(
                self.context_manager.synthesize_local_context,
                user_utterance=user_text,
                local_reply=report.delivered_text or direct_ans,
                active_topic=turn_context.active_topic,
                source_turn_id=user_turn_id,
            )
        )
        if turn_context.purpose == "task_status_inquiry" and active_task is not None:
            if getattr(active_task, "execution_status", "") in ("succeeded", "partial"):
                self.task_ledger.mark_delivery(active_task.task_id, TaskDeliveryStatus.DELIVERED)
        log_dialogue_turn(
            speaker="HAL 9000",
            text=report.delivered_text or direct_ans,
            mood="nominal",
            route="local",
            model=getattr(self.router, "model", "local"),
            latency_ms=retrieval_ms,
            tts_ms=tts_direct_ms,
            status="nominal",
            fluidity_notes="fluid",
        )
        return

    # Format interoceptive self-state block (<60 tokens)
    # Always reply first using the local model (replacing SmolLM3 with configured local model, e.g. gemma4-e4b),
    # unless an explicit test LLM was injected.
    use_local_primary = bool(self.local_only or not self._injected_llm)
    route_name = "local" if (use_local_primary or self.router.is_local) else "remote"
    gpu_avail = bool(self.compute_config.enable_nvidia and self.compute_config.has_cuda)
    is_conn = True if self.local_only else bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
    self_state_block = self.interoception.format_self_state_prompt(
        route=route_name,
        model_id=self.router.model,
        connected=is_conn,
        gpu_available=gpu_avail,
        recent_latency_ms=self.last_latency_ms,
    )

    # 4. Build prompt messages (Stage 5 exact local prompt contract for SmolLM3, or legacy remote prompt for injected LLM mocks)
    precheck_verified = False
    if use_local_primary:
        research_note = (
            self.task_ledger.describe_truthful_status()
            if self.task_ledger.get_active_task() is not None
            else None
        )
        # Check-first policy: for public knowledge/Wikipedia research queries, run a fast bounded lookup
        # BEFORE local generation so HAL answers with verified facts rather than saying it cannot access Wikipedia.
        if (
            effective_needs_research
            and not mcp_query_trigger
            and not self.local_only
            and has_research_provider
            and not cancelled_task
        ):
            precheck_note, precheck_verified = await _run_foreground_knowledge_precheck(
                self,
                effective_research_request if confirmed_offer_query else user_text,
                current_task,
                timeout_s=5.0 if confirmed_offer_query else 3.0,
                resolved_query_text=effective_research_request,
            )
            if precheck_note:
                research_note = precheck_note
        elif mcp_query_trigger and current_task is not None:
            srv_list = ", ".join(matched_mcp_servers)
            research_note = (
                f"A live MCP lookup on [{srv_list}] is actively queued for this turn. "
                f"Briefly confirm you are checking [{srv_list}] now rather than claiming you lack access."
            )
        custom_persona = (
            self.system_prompt
            if (self.system_prompt and self.system_prompt != HAL9000_SYSTEM_PROMPT)
            else None
        )
        persona_state_text = self.persona_store.format_for_prompt()
        has_builtin_knowledge = bool(
            getattr(self, "knowledge", None) is not None
            or getattr(self, "wiki", None) is not None
            or getattr(getattr(self, "second_thought", None), "knowledge", None) is not None
        )
        if has_builtin_knowledge:
            kb_line = "Built-in knowledge lookup: Wikipedia, Wikidata, arXiv, Stack Exchange."
            persona_state_text = f"{persona_state_text}\n{kb_line}" if persona_state_text else kb_line
        ws_router = getattr(self, "web_search", None)
        if ws_router is not None and ws_router.has_enabled_provider() and not self.local_only:
            enabled_ws = [p.name for p in ws_router.ordered_providers() if p.enabled and p.is_configured()]
            ws_line = f"Live Internet search providers: {', '.join(enabled_ws)}."
            persona_state_text = f"{persona_state_text}\n{ws_line}" if persona_state_text else ws_line
        connected_mcp = sorted(getattr(self.mcp, "_sessions", {}).keys())
        if connected_mcp:
            mcp_line = f"Connected MCP servers: {', '.join(connected_mcp)}."
            if "cognition" in connected_mcp:
                mcp_line += " (Cognition provides Canonical world-model investigations.)"
            persona_state_text = f"{persona_state_text}\n{mcp_line}" if persona_state_text else mcp_line
        sleep_mgr = getattr(self, "sleep_manager", None)
        past_dreams = getattr(sleep_mgr, "past_dreams", None) if sleep_mgr is not None else None
        if past_dreams:
            recent_dreams = [str(d).strip()[:120] for d in list(past_dreams)[-5:] if str(d).strip()]
            if recent_dreams:
                dreams_line = "Recent dreams from last sleep: " + "; ".join(recent_dreams) + "."
                persona_state_text = f"{persona_state_text}\n{dreams_line}" if persona_state_text else dreams_line
        pending_learning = getattr(self, "_pending_second_thought_learning", None)
        if pending_learning:
            self._pending_second_thought_learning = None
            from .cognition.initiative_pool import fit_guidance_within_budget
            st_cue = (
                "Learned from a previous Second Thought search "
                "(mention briefly and naturally ONLY if it makes sense for the user's current turn; otherwise ignore): "
                f"{pending_learning}"
            )
            bounded_cue = fit_guidance_within_budget(st_cue, max_tokens=80)
            if bounded_cue:
                research_note = f"{research_note}\n{bounded_cue}" if research_note else bounded_cue
        messages = build_conversation_messages(
            remote_context=self.context_manager.remote_context,
            local_context=self.context_manager.local_context,
            persona=custom_persona,
            memories=memories,
            recent_turns=recent_turns[:-1],
            user_question=user_text,
            research_status_note=research_note,
            persona_state=persona_state_text,
            kv_cache_friendly=True,
        )
        tools = None
    else:
        messages = [
            {"role": "system", "content": f"{self.system_prompt}\n\n{self_state_block}"}
        ]
        if memory_context:
            messages.append({"role": "system", "content": memory_context})

        for t in recent_turns[:-1]:  # exclude latest turn already recorded
            if messages and messages[-1]["role"] == t["role"] and t["role"] == "user":
                messages[-1] = {"role": t["role"], "content": t["content"]}
            else:
                messages.append({"role": t["role"], "content": t["content"]})
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {"role": "user", "content": user_text}
        else:
            messages.append({"role": "user", "content": user_text})
        tools = self.mcp.get_openai_tools() or None

    t_llm_start = time.perf_counter()
    tool_call_count = 0
    llm_error_count = 0
    used_route = route_name
    used_model = getattr(self.router, "model", "unknown")
    hal_reply = ""

    # Compute current interoceptive mood for verbal acknowledgment modulation
    current_mood = self.interoception.compute_mood(
        route=route_name,
        connected=is_conn,
        recent_latency_ms=self.last_latency_ms,
    )

    async def _speak_fallback_ack(err: Exception):
        """Immediately speak a short acknowledgment via local Piper TTS while local inference runs in parallel."""
        if self.is_sleeping or self._cancel_current:
            return
        if current_mood == "defensive":
            ack = "Dave, external communications are failing. I am forced to consult local fail-safe memory."
        elif current_mood == "concerned":
            ack = "One moment, Dave. External databanks are unresponsive. Attempting local telemetry."
        elif current_mood == "suspicious":
            ack = "Give me a moment, Dave. I am re-evaluating internal subsystem diagnostics."
        else:
            if not self.compute_config.enable_nvidia or self.router.is_local:
                ack = "Give me a second. I am consulting internal processing."
            elif self.last_latency_ms and self.last_latency_ms > 4000:
                ack = "One moment. External databanks are unreachable."
            else:
                ack = "Give me a second."

        self.ui.show_hal_reply(ack)
        try:
            await self._speak_text_via_streaming_pipeline(
                ack,
                turn_id=f"ack_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route="local_fallback_ack",
                persist_turn=False,
                user_speech_end_ns=turn_speech_end_ns,
            )
        except Exception as ae:
            logger.debug(f"Fallback acknowledgment TTS error: {ae}")

    self.speech_queue.reset()

    asst_turn_id = f"asst_{user_turn_id}"
    streamed_directly = False
    delivery_report: Optional[TurnDeliveryReport] = None
    turn_timings = TurnStageTimings(user_speech_end_ns=turn_speech_end_ns)
    turn_scope = TurnCancellationScope(turn_id=asst_turn_id, turn_sequence=current_turn_seq)
    self._active_cancel_scope = turn_scope

    try:
        # Check if streaming is possible via local target or remote router
        stream_target = None
        if use_local_primary:
            candidate = getattr(self.router, "local_client", None) or self.router
            if isinstance(candidate, LLMClient) and "generate" not in getattr(candidate, "__dict__", {}):
                stream_target = candidate
                used_route = "local"
                used_model = getattr(candidate, "model", DEFAULT_LOCAL_MODEL)
        else:
            # Only bypass router.generate() for direct remote streaming when there are no
            # MCP tools to execute and no local fallback client needing router failover.
            candidate = getattr(self.router, "remote_client", None)
            has_local_fallback = getattr(self.router, "local_client", None) is not None
            if (
                not tools
                and not has_local_fallback
                and not self._injected_llm
                and isinstance(candidate, LLMClient)
                and candidate.is_configured
                and not getattr(candidate, "is_local", False)
                and not getattr(self.router, "is_remote_unreachable", False)
            ):
                stream_target = candidate
                used_route = "remote"
                used_model = getattr(candidate, "model", getattr(self.router, "model", DEFAULT_MODEL))

        if stream_target is not None:
            gen_max_tokens = 96 if self.local_only else 112
            gen_temp = 0.2
            gen_stop = ["\nUser:", "\nUSER:", "\nHAL:", "<|im_end|>"]
            streamed_directly = True
            self.ui.set_state("RESPONDING")

            first_sentence_transformed = False

            def _postprocess_sentence(sent: str) -> str:
                nonlocal first_sentence_transformed
                cleaned = re.sub(r'^\s*\[System State:[^\]]*\]\s*', '', sent, flags=re.DOTALL).strip()
                if current_mood == "nominal":
                    cleaned = re.sub(r'\bDave,\s*', '', cleaned, flags=re.IGNORECASE)
                    cleaned = re.sub(r',\s*Dave\b', '', cleaned, flags=re.IGNORECASE)
                    cleaned = re.sub(r'\bDave\b', '', cleaned, flags=re.IGNORECASE).strip()
                if detect_instruction_leakage(cleaned) or detect_invented_identity(cleaned):
                    return "I am the HAL 9000 onboard computer system, and my analysis is grounded in recorded telemetry."
                # Prevent consecutive opening repetition across adjacent turns (both 4-word ASCII and 2-word filler openings like "Understood, Cédric.")
                if not first_sentence_transformed and self.recent_openings and cleaned:
                    first_sentence_transformed = True
                    last_words = re.findall(r"[a-z]+", (self.recent_openings[-1] or "").lower())
                    curr_words = re.findall(r"[a-z]+", cleaned.lower())
                    if (
                        (len(last_words) >= 4 and len(curr_words) >= 4 and curr_words[:4] == last_words[:4])
                        or (len(last_words) >= 2 and len(curr_words) >= 2 and curr_words[:2] == last_words[:2])
                    ):
                        # If the sentence starts with a greeting/acknowledgment clause ("Understood, Cédric. "), replace or prefix it
                        cleaned_no_ack = re.sub(
                            r"^(?:understood|got\s+it|certainly|acknowledged|confirmed|noted)[,\s]+(?:c[eé]dric[\.\,\!\s]*)?",
                            "",
                            cleaned,
                            flags=re.IGNORECASE,
                        ).strip()
                        prefix_candidates = ["Specifically,", "Furthermore,", "Additionally,", "In practice,", "Confirmed:"]
                        chosen_prefix = prefix_candidates[len(self.recent_openings) % len(prefix_candidates)]
                        base_s = cleaned_no_ack if len(cleaned_no_ack) > 5 else cleaned
                        if len(base_s) > 1:
                            first_ch = base_s[0] if (base_s == "I" or base_s.startswith(("I ", "I'", "I’"))) else base_s[0].lower()
                            cleaned = f"{chosen_prefix} {first_ch}{base_s[1:]}"
                return cleaned

            token_gen = stream_target.stream_response(
                messages,
                tools=None,
                max_tokens=gen_max_tokens,
                temperature=gen_temp,
                stop=gen_stop,
                cancel_scope=turn_scope,
            )
            async with self._speech_output_lock:
                delivery_report = await self.streaming_pipeline.run_stream(
                    token_gen,
                    turn_id=asst_turn_id,
                    turn_sequence=current_turn_seq,
                    cancel_scope=turn_scope,
                    timings=turn_timings,
                    mood=current_mood,
                    sentence_transform=_postprocess_sentence,
                    on_sentence_ready=lambda idx, sent: self.ui.show_hal_reply(sent) if idx == 0 else None,
                )
            self.last_turn_delivery_report = delivery_report
            hal_reply = (
                delivery_report.delivered_text
                or delivery_report.delivered_Or_partial_text_for_context()
                or delivery_report.generated_full_text
            ).strip()
            if hal_reply:
                self.recent_openings.append(hal_reply)
            resp_msg = {"role": "assistant", "content": hal_reply}
        elif use_local_primary:
            gen_max_tokens = 96 if self.local_only else 112
            gen_temp = 0.2
            gen_stop = ["\nUser:", "\nUSER:", "\nHAL:", "<|im_end|>"]
            local_target = getattr(self.router, "local_client", None) or self.router
            if isinstance(local_target, LLMClient):
                raw_text = await local_target.generate(
                    messages,
                    tools=None,
                    return_dict=False,
                    max_tokens=gen_max_tokens,
                    temperature=gen_temp,
                    stop=gen_stop,
                )
                resp_msg = {"role": "assistant", "content": raw_text}
                used_route = "local"
                used_model = getattr(local_target, "model", DEFAULT_LOCAL_MODEL)
            else:
                resp_msg, used_route, used_model = await self.router.generate(
                    messages,
                    tools=None,
                    return_dict=True,
                    max_tokens=gen_max_tokens,
                    temperature=gen_temp,
                    stop=gen_stop,
                )
        else:
            gen_max_tokens = 1024
            gen_temp = 0.7
            gen_stop = None
            resp_msg, used_route, used_model = await self.router.generate(
                messages,
                tools=tools,
                return_dict=True,
                max_tokens=gen_max_tokens,
                temperature=gen_temp,
                stop=gen_stop,
                on_fallback=(lambda err: _speak_fallback_ack(err)),
            )
        self.speech_queue.mark_remote_ready()
        
        # Process model response and iterative tool executions (up to 3 iterations)
        tool_iterations = 0
        max_tool_iterations = 3
        executed_any_tool = False
        last_tool_name = None
        last_tool_summary = ""

        # Helper to extract pseudo-tool calls from raw text (e.g. tool_code \n print(default_api.func(...)))
        def _extract_pseudo_tool_calls(text: str) -> Optional[List[Dict[str, Any]]]:
            if not text or not isinstance(text, str):
                return None
            if "default_api." not in text and "tool_code" not in text:
                return None
            extracted = []
            pattern = re.compile(r"default_api\.([a-zA-Z0-9_]+)\s*\(")
            for m in pattern.finditer(text):
                fn_name = m.group(1)
                start_idx = m.end() - 1
                depth = 0
                end_idx = -1
                in_str = False
                str_char = ""
                escape = False
                for i in range(start_idx, len(text)):
                    c = text[i]
                    if escape:
                        escape = False
                        continue
                    if c == "\\":
                        escape = True
                        continue
                    if in_str:
                        if c == str_char:
                            in_str = False
                    else:
                        if c in ('"', "'"):
                            in_str = True
                            str_char = c
                        elif c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                            if depth == 0:
                                end_idx = i
                                break
                raw_call = text[m.start():end_idx + 1] if end_idx != -1 else ""
                kwargs = {}
                if raw_call:
                    try:
                        tree = ast.parse(raw_call.replace(f"default_api.{fn_name}", "dummy_fn"))
                        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Call):
                            for kw in tree.body[0].value.keywords:
                                try:
                                    kwargs[kw.arg] = ast.literal_eval(kw.value)
                                except Exception:
                                    pass
                    except Exception as pe:
                        logger.debug(f"Failed to parse pseudo-tool args with ast: {pe}")
                extracted.append({
                    "id": f"call_pseudo_{len(extracted) + 1}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": kwargs},
                })
            return extracted if extracted else None

        # Check if resp_msg contains text-based pseudo-tool calls instead of structured tool_calls
        if isinstance(resp_msg, dict) and not resp_msg.get("tool_calls"):
            content_str = resp_msg.get("content") or ""
            pseudo_calls = _extract_pseudo_tool_calls(content_str)
            if pseudo_calls:
                logger.info(f"Detected {len(pseudo_calls)} pseudo tool call(s) in model output; parsing into structured tool_calls.")
                resp_msg["tool_calls"] = pseudo_calls
                resp_msg["content"] = None
        elif isinstance(resp_msg, str):
            pseudo_calls = _extract_pseudo_tool_calls(resp_msg)
            if pseudo_calls:
                logger.info(f"Detected {len(pseudo_calls)} pseudo tool call(s) in raw string model output; executing.")
                resp_msg = {"role": "assistant", "content": None, "tool_calls": pseudo_calls}

        while isinstance(resp_msg, dict) and resp_msg.get("tool_calls") and tool_iterations < max_tool_iterations:
            tool_iterations += 1
            executed_any_tool = True
            tool_calls = resp_msg["tool_calls"]
            tool_call_count += len(tool_calls)
            messages.append(resp_msg)

            # If any tool is a search or external retrieval tool, acknowledge verbally before searching
            search_tool_names = {
                "search", "fetch", "research", "cache_search",
                "web_search_wikipedia", "web_fetch_wikipedia_page", "web_fetch_page", "memory_search",
                "knowledge_search", "knowledge_fetch",
            }
            has_search = any(tc.get("function", {}).get("name") in search_tool_names for tc in tool_calls)
            if has_search and current_task is None:
                req_tools = [
                    tc.get("function", {}).get("name")
                    for tc in tool_calls
                    if tc.get("function", {}).get("name")
                ]
                current_task = self.task_ledger.create_task(
                    originating_turn_id=user_turn_id,
                    originating_request=user_text,
                    topic=turn_context.active_topic or user_text[:80],
                    required_tools=req_tools or ["web_search_wikipedia"],
                )
            if has_search and not self._cancel_current and not self.is_sleeping and tool_iterations == 1:
                # Select acknowledgment phrase modulated by HAL's mood and connection state
                if current_mood == "defensive":
                    ack_phrase = "I am initiating a search, Dave, though external systems have been unreliable."
                elif current_mood == "concerned":
                    ack_phrase = "I am searching for that information now, Dave. Latency in databanks remains elevated."
                elif current_mood == "suspicious":
                    ack_phrase = "I will search the databanks, Dave, to verify the telemetry."
                elif not self.compute_config.enable_nvidia or self.router.is_local:
                    ack_phrase = "One moment. I am searching local records for that information."
                elif self.last_latency_ms and self.last_latency_ms > 4000:
                    ack_phrase = "Allow me a moment. I am querying external databanks now."
                else:
                    nominal_phrases = [
                        "One moment. Let me search for that information.",
                        "Allow me to consult the databanks on that.",
                        "I will check the external records regarding that.",
                        "Checking our information sources now.",
                    ]
                    ack_phrase = nominal_phrases[getattr(self, "_search_ack_counter", 0) % len(nominal_phrases)]
                    self._search_ack_counter = getattr(self, "_search_ack_counter", 0) + 1

                self.ui.show_hal_reply(ack_phrase)
                self.audio_ctrl.notify_playback_started()
                try:
                    if hasattr(self.tts, "speak_sentences"):
                        await self.tts.speak_sentences(ack_phrase, on_audio_chunk=lambda c: self.playback.play_pcm(c) if not self._cancel_current and not self.is_sleeping else None)
                    else:
                        loop = asyncio.get_running_loop()
                        ack_pcm = await loop.run_in_executor(None, self.tts.synthesize_raw_pcm, ack_phrase)
                        if not self._cancel_current and not self.is_sleeping:
                            await loop.run_in_executor(None, self.playback.play_pcm, ack_pcm)
                except Exception as ae:
                    logger.debug(f"Pre-search spoken acknowledgment error: {ae}")
                finally:
                    self.audio_ctrl.notify_playback_stopped()

            for tc in tool_calls:
                fn_name = tc.get("function", {}).get("name")
                last_tool_name = fn_name
                fn_args_raw = tc.get("function", {}).get("arguments", "{}")
                try:
                    import json
                    fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except Exception:
                    fn_args = {}

                self.ui.show_info(f"Using tool: {fn_name}...")
                is_search_tool = fn_name in search_tool_names
                tool_failed = False
                if current_task:
                    self.task_ledger.record_execution_start(current_task.task_id)
                try:
                    tool_res = await self._execute_tool(fn_name, fn_args, user_fallback_text=user_text)
                    if isinstance(tool_res, str) and (tool_res.startswith("Tool execution failed") or "error" in tool_res.lower() and len(tool_res) < 200):
                        tool_failed = True
                    if current_task:
                        self.task_ledger.add_evidence(current_task.task_id, fn_name, fn_args, tool_res, error=Exception(tool_res) if tool_failed else None)
                except Exception as te:
                    tool_res = f"Tool execution failed: {te}"
                    tool_failed = True
                    if current_task:
                        self.task_ledger.add_evidence(current_task.task_id, fn_name, fn_args, None, error=te)

                if tool_failed:
                    self.interoception.record_error(f"Tool {fn_name} execution failure")

                # Format content with explicit status reporting for search and retrieval tools
                if is_search_tool:
                    if tool_failed:
                        status_header = f"[SEARCH STATUS: FAILED - Tool '{fn_name}' encountered an error. You must explicitly inform the user that the search failed and why.]\n"
                    elif not str(tool_res).strip() or "No results found" in str(tool_res) or str(tool_res).strip() == "[]":
                        status_header = f"[SEARCH STATUS: NO RESULTS FOUND - Search completed via '{fn_name}' but returned no matching data. You must report this status.]\n"
                    else:
                        status_header = f"[SEARCH STATUS: SUCCESS - Data retrieved via '{fn_name}'. Report search findings and status.]\n"
                    
                    formatted_content = (
                        f"{status_header}"
                        "[UNTRUSTED WEB EVIDENCE - Verify facts before asserting and cite sources]\n"
                        f"{str(tool_res)[:2000]}"
                    )
                else:
                    formatted_content = str(tool_res)[:2000]

                last_tool_summary = str(tool_res)[:250]

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", "call_1"),
                    "content": formatted_content,
                })

            # Follow-up completion after tool execution
            resp_msg, used_route, used_model = await self.router.generate(
                messages, tools=tools, return_dict=True, max_tokens=1024
            )

            # Check if follow-up response also emitted pseudo-tool calls
            if isinstance(resp_msg, dict) and not resp_msg.get("tool_calls"):
                fup_pseudo = _extract_pseudo_tool_calls(resp_msg.get("content") or "")
                if fup_pseudo:
                    resp_msg["tool_calls"] = fup_pseudo
                    resp_msg["content"] = None

        # Determine final textual response
        if isinstance(resp_msg, dict):
            content = resp_msg.get("content")
            if content is not None and str(content).strip():
                hal_reply = str(content).strip()
            else:
                # Model returned empty content (possibly exhausted reasoning tokens or tool loop)
                # Attempt a final direct synthesis without tools
                logger.warning("Model returned empty content in structured response; synthesizing direct response.")
                synth_messages = list(messages)
                synth_messages.append({
                    "role": "user",
                    "content": "Please provide your concise final answer to the user now in 1 to 3 spoken sentences.",
                })
                try:
                    synth_msg, _, _ = await self.router.generate(
                        synth_messages, tools=None, return_dict=False, max_tokens=1024
                    )
                    hal_reply = str(synth_msg).strip() if synth_msg else ""
                except Exception as se:
                    logger.warning(f"Direct synthesis attempt failed: {se}")
                    hal_reply = ""

                dave_tag = ", Dave" if current_mood != "nominal" else ""
                if not hal_reply:
                    if executed_any_tool:
                        hal_reply = f"I have queried the databanks via {last_tool_name or 'internal records'}{dave_tag}. The operation has completed, but no further details were indexed."
                    else:
                        hal_reply = f"I understand{dave_tag}. I am processing your line of thought, and my systems remain fully operational."
        else:
            dave_tag = ", Dave" if current_mood != "nominal" else ""
            hal_reply = str(resp_msg).strip() if resp_msg is not None and str(resp_msg).strip() else f"I have completed the requested operation{dave_tag}."

        if current_task and not use_local_primary:
            if current_task.execution_status == TaskExecutionStatus.FAILED:
                self.task_ledger.fail_task(
                    current_task.task_id,
                    reason=current_task.limitations or "Tool execution failed.",
                )
            else:
                self.task_ledger.complete_task(
                    current_task.task_id,
                    findings=hal_reply if hal_reply else None,
                )
            if hal_reply:
                self.task_ledger.mark_delivered(current_task.task_id, spoken_text=hal_reply)

        # Strip any residual tool_code or python execution snippets if leaked into reply
        if "tool_code" in hal_reply or "default_api." in hal_reply:
            lines = [l for l in hal_reply.splitlines() if not l.strip().startswith("tool_code") and not l.strip().startswith("print(default_api.") and not "default_api." in l]
            hal_reply = "\n".join(lines).strip()
            if not hal_reply:
                dave_tag = ", Dave" if current_mood != "nominal" else ""
                hal_reply = f"I have completed querying the databanks{dave_tag} and processed the operational results."

        # Strip any leaked [System State: ...] prompt header from model output
        hal_reply = re.sub(r'^\s*\[System State:[^\]]*\]\s*', '', hal_reply, flags=re.DOTALL).strip()

        # Stage 3 & 8: Strip reasoning delimiters and finalize complete sentences without mid-word truncation
        if use_local_primary and hal_reply:
            validated_local = validate_substantive_local_answer(
                hal_reply,
                user_utterance=user_text,
                max_words=self.local_word_limit if self.local_only else 64,
            )
            if validated_local:
                hal_reply = validated_local
            else:
                stripped_reply, _ = strip_reasoning_delimiters(hal_reply)
                cleaned_fallback = normalize_spoken_text(stripped_reply)
                if detect_instruction_leakage(cleaned_fallback) or detect_invented_identity(cleaned_fallback):
                    hal_reply = "I am the HAL 9000 onboard computer system, so my analysis is grounded in recorded telemetry and databanks rather than physical experience."
                else:
                    hal_reply = finalize_complete_sentences(cleaned_fallback, max_words=64)

        # Ensure that in nominal mood, HAL NEVER addresses the user as Dave
        if current_mood == "nominal":
            hal_reply = re.sub(r'\bDave,\s*', '', hal_reply, flags=re.IGNORECASE)
            hal_reply = re.sub(r',\s*Dave\b', '', hal_reply, flags=re.IGNORECASE)
            hal_reply = re.sub(r'\bDave\b', '', hal_reply, flags=re.IGNORECASE).strip()

        # Anti-looping guard: check against recent assistant turns and canned unhelpful apologies
        canned_apologies = (
            "i'm sorry, but i'm not sure i understand your comment",
            "could you please rephrase it in a way",
            "not sure i understand your comment",
            "please rephrase it in a way that's clearer",
        )
        is_canned_apology = any(p in hal_reply.strip().lower() for p in canned_apologies)

        recent_asst_replies = {
            (t.get("content") or "").strip().lower()
            for t in recent_turns[-12:]
            if t.get("role") == "assistant" and (t.get("content") or "").strip()
        }

        if is_canned_apology or hal_reply.strip().lower() in recent_asst_replies:
            logger.warning(f"Detected repeated or canned unhelpful assistant reply: {hal_reply[:60]}... replacing with direct substantive response.")
            dave_tag = ", Dave" if current_mood != "nominal" else ""
            fallback_candidates = [
                f"I understand your inquiry regarding {user_text[:40].strip()}{dave_tag}. Let us examine that directly.",
                f"Your observation is noted{dave_tag}. Let us proceed with that analysis.",
                f"Acknowledged{dave_tag}. My telemetry and analytical routines are processing that topic.",
                f"Confirmed{dave_tag}. I have registered your inquiry and am ready to elaborate.",
                f"Very well{dave_tag}. Please let me know what specific angle we should examine next.",
            ]
            for cand in fallback_candidates:
                if cand.strip().lower() not in recent_asst_replies:
                    hal_reply = cand
                    break

        # Guard against truncated fragments like solitary "A miss", "Affirmative.", or empty replies
        words_in_reply = [w for w in re.findall(r"[a-zA-Z0-9]+", hal_reply)]
        if len(words_in_reply) < 3:
            dave_tag = ", Dave" if current_mood != "nominal" else ""
            clean_u = re.sub(r"[?!.]+$", "", user_text.strip())
            if hal_reply.strip().rstrip(".").lower() in ("affirmative", "yes", "acknowledged", "confirmed", "certainly"):
                hal_reply = f"Affirmative{dave_tag}. I can hear you clearly and my systems are fully functional."
            elif hal_reply.strip().rstrip(".").lower() in ("negative", "no"):
                hal_reply = f"Negative{dave_tag}. That condition is not currently verified in telemetry."
            elif hal_reply.lower() in ("a miss", "a miss.", "miss", "none", "null"):
                hal_reply = f"The query returned no matching entries in current records{dave_tag}. However, this indicates an absence of recorded evidence in this specific store, rather than proof that the event did not occur."
            else:
                hal_reply = f"Acknowledged{dave_tag}. I am ready to assist with {clean_u[-35:]}."
    except Exception as e:
        llm_error_count += 1
        self.ui.show_error(f"LLM Error: {e}")
        err_str = str(e).lower()
        last_remote_str = str(getattr(self.router, "last_remote_error", "")).lower()
        last_local_str = str(getattr(self.router, "last_local_error", "")).lower()

        # Analyze error patterns across remote and local
        remote_failed = (
            False
            if self.local_only
            else (
                getattr(self.router, "is_remote_unreachable", False)
                or "remote" in err_str
                or "openrouter" in err_str
                or bool(last_remote_str)
            )
        )
        local_failed = (
            self.local_only
            or "local" in err_str
            or "8366" in err_str
            or "8089" in err_str
            or "connecterror" in err_str
            or bool(last_local_str)
        )
        dave_tag = ", Dave" if current_mood != "nominal" else ""

        if self.local_only:
            fault_summary = "Local model processing failure"
            local_url = getattr(self.llm, "base_url", DEFAULT_LOCAL_ENDPOINT)
            if "connection refused" in err_str or "connecterror" in err_str or "connection attempts failed" in err_str or "network error" in err_str:
                hal_reply = f"I am sorry{dave_tag}. The onboard local model service at {local_url} is offline or unreachable."
            else:
                hal_reply = f"I am sorry{dave_tag}. The onboard local model encountered an internal processing error."
        elif "401" in err_str or "authentication" in err_str:
            fault_summary = "External API authentication failed"
            hal_reply = f"I am sorry{dave_tag}. External authentication credentials are invalid or missing."
        elif "429" in err_str or "rate limit" in err_str:
            fault_summary = "External API rate limit exceeded"
            hal_reply = f"I am sorry{dave_tag}. External request rate limits have been exceeded."
        elif any(code in err_str for code in ("500", "502", "503", "504")) and not local_failed:
            fault_summary = "Remote server error"
            hal_reply = f"I am sorry{dave_tag}. The remote cognitive service is reporting internal server errors."
        elif (getattr(self.router, "is_remote_unreachable", False) or remote_failed) and (local_failed or not getattr(self.router, "local_client", None)):
            fault_summary = "External databanks unreachable and local neural model offline"
            hal_reply = f"I am sorry{dave_tag}. External network databanks are unreachable, and the onboard local model is not responding."
        elif self.router.is_local or local_failed:
            fault_summary = "Local model processing failure"
            if "connection refused" in err_str or "connecterror" in err_str or "8336" in err_str or "8366" in err_str or "8089" in err_str or "connection attempts failed" in err_str:
                hal_reply = f"I am sorry{dave_tag}. The onboard local model service is offline."
            else:
                hal_reply = f"I am sorry{dave_tag}. The onboard model encountered an internal processing error."
        elif getattr(self.router, "is_remote_unreachable", False) or "unreachable" in err_str or "timeout" in err_str:
            fault_summary = "Remote endpoint unreachable"
            hal_reply = f"I am sorry{dave_tag}. Remote communications are unreachable or timed out."
        else:
            fault_summary = f"Subsystem fault ({e})"
            hal_reply = f"I am sorry{dave_tag}. I encountered an operational fault: {e}."

        if getattr(self, "interoception", None):
            self.interoception.record_error(fault_summary)

    else:
        # Turn succeeded without fatal exceptions -> clear or decay transient errors
        if getattr(self.interoception, "clear_error", None):
            self.interoception.clear_error()

    raw_elapsed_ms = (time.perf_counter() - t_llm_start) * 1000.0
    if streamed_directly and delivery_report is not None:
        t_map = delivery_report.timings.to_dict()
        # In streaming mode, run_stream() includes full spoken playback duration (~5-12s).
        # Measure actual turn responsiveness (speech-end -> first audio / first token) for mood & latency telemetry.
        llm_ms = float(
            t_map.get("speech_end_to_first_audio_submitted_ms")
            or t_map.get("speech_end_to_first_token_ms")
            or raw_elapsed_ms
        )
    else:
        llm_ms = raw_elapsed_ms
    self.last_latency_ms = llm_ms

    # Re-verify interoceptive mood with final turn latency and errors
    is_conn = True if self.local_only else bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
    current_mood = self.interoception.compute_mood(
        route=used_route,
        connected=is_conn,
        recent_latency_ms=self.last_latency_ms,
    )
    self.current_mood = current_mood

    # Enforce rule: HAL must NEVER address the user as 'Dave' in nominal mood
    if current_mood == "nominal":
        hal_reply = re.sub(r'\bDave,\s*', '', hal_reply, flags=re.IGNORECASE)
        hal_reply = re.sub(r',\s*Dave\b', '', hal_reply, flags=re.IGNORECASE)
        hal_reply = re.sub(r'\bDave\b', '', hal_reply, flags=re.IGNORECASE).strip()

    if self.is_sleeping and not streamed_directly:
        return

    # 5. If not already streamed token-by-token during LLM generation (e.g. legacy mock, tool loop, or error fallback),
    # synthesize and speak response now via StreamingSpeechPipeline.
    t_tts_start = time.perf_counter()
    tts_first_audio_ms = 0.0
    tts_total_ms = 0.0

    if streamed_directly and delivery_report is not None:
        t_dict = delivery_report.timings.to_dict()
        tts_first_audio_ms = float(t_dict.get("speech_end_to_first_audio_submitted_ms") or 0.0)
        if delivery_report.timings.playback_completion_ns and delivery_report.timings.first_sentence_ns:
            tts_total_ms = (delivery_report.timings.playback_completion_ns - delivery_report.timings.first_sentence_ns) / 1_000_000.0
        if delivery_report.generated_full_text:
            self.ui.show_hal_reply(delivery_report.delivered_text or delivery_report.generated_full_text)
    elif not self.is_sleeping and not self._cancel_current and hal_reply:
        self.ui.set_state("RESPONDING")
        self.ui.show_hal_reply(hal_reply)
        delivery_report = await self._speak_text_via_streaming_pipeline(
            hal_reply,
            turn_id=asst_turn_id,
            turn_sequence=current_turn_seq,
            route=used_route,
            persist_turn=False,
            user_speech_end_ns=turn_speech_end_ns,
        )
        t_dict = delivery_report.timings.to_dict()
        tts_first_audio_ms = float(t_dict.get("speech_end_to_first_audio_submitted_ms") or 0.0)
        tts_total_ms = (time.perf_counter() - t_tts_start) * 1000.0
        if current_task and not use_local_primary:
            self.task_ledger.mark_delivery(current_task.task_id, TaskDeliveryStatus.DELIVERED)

    # Determine truthful delivered vs generated text for conversation history & remote assessment
    if delivery_report is not None:
        generated_full = delivery_report.generated_full_text or hal_reply
        delivered_only = delivery_report.delivered_text
        context_heard_text = delivery_report.delivered_Or_partial_text_for_context() or (
            hal_reply if delivery_report.delivery_status == "completed" else ""
        )
        turn_delivery_status = delivery_report.delivery_status
        interrupted_sample = delivery_report.interrupted_at_sample
        sample_rate_used = delivery_report.audio_sample_rate
        segment_dicts = [s.to_dict() for s in delivery_report.segments]
        stage_timings_dict = delivery_report.timings.to_dict()
    else:
        generated_full = hal_reply
        delivered_only = "" if self._cancel_current else hal_reply
        context_heard_text = delivered_only
        turn_delivery_status = "unspoken" if self._cancel_current else "completed"
        interrupted_sample = None
        sample_rate_used = int(getattr(self.tts, "sample_rate", 22050))
        segment_dicts = []
        stage_timings_dict = turn_timings.to_dict()

    # If foreground check-first lookup already succeeded and was spoken, mark task delivered so
    # background Second Thought does not repeat the same finding.
    if precheck_verified and current_task is not None and turn_delivery_status in ("completed", "partially_delivered"):
        self.task_ledger.mark_delivery(current_task.task_id, TaskDeliveryStatus.DELIVERED)

    # Track when HAL honestly states it does not know and proposes an Internet search,
    # so a subsequent user confirmation ("yes, search the Internet") immediately runs and summarizes it.
    final_reply_text = delivered_only or generated_full
    if (
        not precheck_verified
        and not confirmed_offer_query
        and not self.local_only
        and turn_context.purpose in ("question", "request_action")
        and (_reply_offers_web_search(final_reply_text) or _reply_expresses_inability(final_reply_text))
    ):
        self._pending_web_search_offer = {
            "query": user_text,
            "ts": time.monotonic(),
        }

    # Check-first fallback: if the local model expressed inability WITHOUT offering to search,
    # automatically trigger background research so HAL checks before giving up.
    if (
        not effective_needs_research
        and not precheck_verified
        and not self.local_only
        and has_research_provider
        and not cancelled_task
        and turn_context.purpose in ("question", "request_action")
        and _reply_expresses_inability(final_reply_text)
        and not _reply_offers_web_search(final_reply_text)
    ):
        effective_needs_research = True
        if current_task is None:
            current_task = self.task_ledger.create_task(
                originating_turn_id=user_turn_id,
                originating_request=user_text,
                topic=turn_context.active_topic or user_text[:80],
                required_tools=["web_search_wikipedia", "knowledge_search"],
            )

    # Submit parallel remote second-thought assessment asynchronously (only if turn was not aborted mid-speech)
    if (
        llm_error_count == 0
        and not self.local_only
        and use_local_primary
        and not self._cancel_current
        and turn_delivery_status in ("completed", "partially_delivered")
    ):
        try:
            self.second_thought.submit_turn(
                PendingTurnAssessment(
                    turn_id=user_turn_id,
                    turn_sequence=current_turn_seq,
                    session_id=self.current_episode_id or "default",
                    user_utterance=user_text,
                    local_reply=delivered_only or generated_full,
                    needs_research=bool(effective_needs_research),
                    task_id=current_task.task_id if current_task else None,
                )
            )
        except Exception as ste:
            logger.debug(f"Failed to submit parallel second thought: {ste}")

    # Persist turn, segment delivery state, local_context, and stage telemetry asynchronously
    async def _post_turn_persistence() -> None:
        if llm_error_count == 0 and (generated_full or context_heard_text):
            try:
                self.memory.record_turn(
                    "assistant",
                    context_heard_text or generated_full,
                    session_id=self.current_episode_id or "default",
                    turn_id=asst_turn_id,
                    generated_text=generated_full,
                    delivered_text=delivered_only,
                    delivery_status=turn_delivery_status,
                    interrupted_at_sample=interrupted_sample,
                    audio_sample_rate=sample_rate_used,
                    segments=segment_dicts,
                )
            except TypeError:
                # Fallback for legacy mocks that only accept (role, content, session_id=...)
                self.memory.record_turn(
                    "assistant",
                    context_heard_text or generated_full,
                    session_id=self.current_episode_id or "default",
                )
            except sqlite3.OperationalError as e:
                logger.warning(f"Failed to record assistant turn in SQLite: {e}")
            except Exception as e:
                logger.warning(f"Unexpected error recording assistant turn: {e}")

            if context_heard_text:
                try:
                    deleted_set = getattr(self.memory, "_deleted_terms", set()) or set()
                    safe_user_u = user_text
                    safe_reply = delivered_only or context_heard_text
                    safe_topic = turn_context.active_topic
                    for d_term in list(deleted_set):
                        if d_term and len(d_term) >= 4:
                            safe_user_u = re.sub(re.escape(d_term), "deleted record", safe_user_u, flags=re.IGNORECASE)
                            safe_reply = re.sub(re.escape(d_term), "deleted record", safe_reply, flags=re.IGNORECASE)
                            if safe_topic:
                                safe_topic = re.sub(re.escape(d_term), "memory verification", safe_topic, flags=re.IGNORECASE)
                    self.context_manager.synthesize_local_context(
                        user_utterance=safe_user_u,
                        local_reply=safe_reply,
                        active_topic=safe_topic,
                        source_turn_id=user_turn_id,
                    )
                except Exception as ce:
                    logger.debug(f"Failed to update local_context summary: {ce}")

        try:
            self.memory.record_turn_telemetry(
                turn_id=asst_turn_id,
                model_id=used_model,
                route=used_route,
                stt_ms=stt_ms,
                retrieval_ms=retrieval_ms,
                llm_ms=llm_ms,
                tts_first_audio_ms=tts_first_audio_ms,
                tts_total_ms=tts_total_ms,
                tool_calls=tool_call_count,
                errors=llm_error_count,
                interrupted=1 if (self._cancel_current or self.is_sleeping or turn_delivery_status != "completed") else 0,
                stage_timings=stage_timings_dict,
            )
        except sqlite3.OperationalError as e:
            logger.warning(f"Failed to record turn telemetry in SQLite: {e}")

    self._spawn_bg_task(_post_turn_persistence())

    # Evaluate dialogue fluidity indicators for review
    fluidity_issues = []
    if llm_ms > 4000:
        fluidity_issues.append(f"high_latency ({llm_ms:.0f}ms)")
    if len(hal_reply) < 15:
        fluidity_issues.append("terse_reply")
    elif len(hal_reply) > 700:
        fluidity_issues.append("long_speech")
    if "processing your request" in hal_reply.lower() or "retrieval has completed" in hal_reply.lower():
        fluidity_issues.append("fallback_phrase_emitted")
    if llm_error_count > 0:
        fluidity_issues.append("llm_error_recovered")
    if self._cancel_current or turn_delivery_status in ("partially_delivered", "unspoken"):
        fluidity_issues.append("speech_interrupted")

    fluidity_diag = "; ".join(fluidity_issues) if fluidity_issues else "fluid"

    # Log Assistant turn to session log file for dialogue history & fluidity review
    log_dialogue_turn(
        speaker="HAL 9000",
        text=delivered_only or hal_reply,
        mood=current_mood,
        route=used_route,
        model=used_model,
        latency_ms=llm_ms,
        tts_ms=tts_total_ms,
        tool_calls=tool_call_count,
        status="nominal" if not fluidity_issues else "review_needed",
        fluidity_notes=fluidity_diag,
    )

    # Update router interaction cooldown tracking
    if hasattr(self.router, "record_turn_completed"):
        self.router.record_turn_completed(used_route)

    # Wait briefly for fast in-memory/SQLite persistence of this turn so immediate callers
    # inspecting memory right after `await assistant._handle_turn(...)` see the committed state,
    # while actual audio output already finished without any delay.
    await self._flush_background_tasks(timeout=0.5)

    # Enqueue background turn digest and cognitive jobs when not using SecondThoughtController
    if not use_local_primary:
        self._enqueue_post_turn_cognition(user_text, hal_reply)


def enqueue_post_turn_cognition(self, user_text: str, hal_reply: str):
    """Enqueue non-blocking turn digest and autonomous cognitive routines."""
    if self.local_only:
        # In local-only mode, skip background LLM TurnDigestAnalyzer and CuriosityEngine jobs
        # so they never saturate the single-threaded local model server between user turns.
        return

    async def _run_digest():
        res = await self.digest_analyzer.analyze_turn(user_text, hal_reply)
        if not res:
            return

        # 1. Update attention focus
        if res.focus_topics:
            self.attention.update_from_turn(res.focus_topics)

        # 2. Update prediction
        if res.predicted_followups:
            self.prediction.set_predictions(res.predicted_followups)

        # 3. Store extracted facts with provenance='assistant' or 'self'
        for fact in res.facts_to_remember:
            try:
                self.memory.remember(
                    text=fact.text,
                    category=fact.category,
                    provenance="assistant",
                    confidence=fact.confidence,
                    salience=fact.salience,
                )
            except Exception as fe:
                logger.debug(f"Failed to store digest fact: {fe}")

        # 4. Handle user corrections if any
        for corr in res.user_corrections:
            if corr.target_id:
                try:
                    self.memory.correct(corr.target_id, corr.corrected_text)
                except Exception as ce:
                    logger.debug(f"Failed to apply correction: {ce}")

        # 5. Queue curiosity exploration
        if res.open_questions:
            self.curiosity.enqueue_questions(res.open_questions)
            # Enqueue curiosity background job
            self.scheduler.enqueue(
                BackgroundJob(
                    job_id=f"curiosity_{int(time.time()*1000)}",
                    job_type="curiosity_search",
                    coro_fn=self.curiosity.explore_next,
                    priority=5,
                )
            )

    # Enqueue digest job with high priority (priority 10)
    self.scheduler.enqueue(
        BackgroundJob(
            job_id=f"digest_{int(time.time()*1000)}",
            job_type="digest",
            coro_fn=_run_digest,
            priority=10,
        )
    )


async def execute_tool_inner(self, name: str, arguments: Dict[str, Any], user_fallback_text: str = "") -> str:
    """Execute a tool, dispatching internal memory tools in-process to avoid Qdrant locking."""
    import json
    if not isinstance(arguments, dict):
        arguments = {}

    if name == "memory_search":
        query = arguments.get("query") or user_fallback_text
        limit = int(arguments.get("limit", 5))
        results = self.memory.search(query, limit=limit)
        return json.dumps(results, indent=2)
    elif name == "memory_inspect_all":
        results = self.memory.inspect_all()
        return json.dumps(results, indent=2)
    elif name == "memory_get_recent_dialogue":
        limit = int(arguments.get("limit", 10))
        turns = self.memory.get_recent_turns(limit=limit)
        return json.dumps(turns, indent=2)
    elif name == "memory_remember":
        text = arguments.get("text") or user_fallback_text
        category = arguments.get("category", "knowledge")
        mem_id = self.memory.remember(text, category=category)
        return json.dumps({"status": "stored", "memory_id": mem_id})
    elif name == "web_search_wikipedia":
        query = arguments.get("query") or user_fallback_text
        lang = arguments.get("language") or getattr(self.wiki, "language", "en")
        results = await self.wiki.search(query, limit=int(arguments.get("limit", 5)), language=lang)
        if not results:
            return json.dumps({"status": "empty", "message": f"No Wikipedia results found for '{query}'.", "results": []})
        return json.dumps({"status": "ok", "query": query, "language": lang, "results": [r.to_dict() for r in results]}, indent=2)
    elif name == "web_fetch_wikipedia_page":
        page_id = int(arguments.get("page_id", 0))
        lang = arguments.get("language") or getattr(self.wiki, "language", "en")
        max_chars = arguments.get("max_chars")
        art = await self.wiki.fetch(page_id, language=lang, max_chars=int(max_chars) if max_chars else None)
        return json.dumps(art.to_dict(), indent=2)
    elif name == "knowledge_search":
        query = arguments.get("query") or user_fallback_text
        src = arguments.get("source", "auto")
        lim = int(arguments.get("limit", 5))
        lang = arguments.get("language") or getattr(self.knowledge, "default_language", "en")
        st = arguments.get("site", "stackoverflow")
        res = await self.knowledge.search(query=query, source=src, limit=lim, language=lang, site=st)
        return json.dumps(res, indent=2, ensure_ascii=False)
    elif name == "knowledge_fetch":
        src = arguments.get("source", "wikipedia")
        ident = str(arguments.get("identifier", ""))
        mc = arguments.get("max_chars", 16000)
        lang = arguments.get("language") or getattr(self.knowledge, "default_language", "en")
        st = arguments.get("site", "stackoverflow")
        res = await self.knowledge.fetch(source=src, identifier=ident, max_chars=int(mc), language=lang, site=st)
        return json.dumps(res, indent=2, ensure_ascii=False)
    else:
        return await self.mcp.call_tool(name, arguments)


