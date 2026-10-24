from __future__ import annotations

import asyncio
import datetime
import enum
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional

from pydantic import BaseModel, Field

from hal9000_inside.cognition.context_summaries import (
    DEFAULT_REMOTE_CONTEXT,
    ContextSummaryManager,
)
from hal9000_inside.cognition.digest import FactToRemember, UserCorrection
from hal9000_inside.speech_norm import finalize_complete_sentences, normalize_spoken_text
from hal9000_inside.task_ledger import (
    TaskDeliveryStatus,
    TaskExecutionStatus,
    TaskLedger,
)

logger = logging.getLogger(__name__)

MIN_REMOTE_CADENCE_S = 30.0


class SecondThoughtDecision(str, enum.Enum):
    NO_RESPONSE_NEEDED = "NO_RESPONSE_NEEDED"
    USEFUL_ADDITION = "USEFUL_ADDITION"
    NECESSARY_CORRECTION = "NECESSARY_CORRECTION"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    RESEARCH_NEEDED = "RESEARCH_NEEDED"


class SecondThoughtPayload(BaseModel):
    """Structured remote reflection output (feeds remote_context, memory, and optional spoken follow-up)."""

    decision: SecondThoughtDecision = SecondThoughtDecision.NO_RESPONSE_NEEDED
    remote_context_summary: str = Field(default=DEFAULT_REMOTE_CONTEXT)
    spoken_followup: Optional[str] = None
    research_queries: List[str] = Field(default_factory=list)
    facts_to_remember: List[FactToRemember] = Field(default_factory=list)
    user_corrections: List[UserCorrection] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)
    predicted_followups: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    citations: List[str] = Field(default_factory=list)


@dataclass
class PendingTurnAssessment:
    turn_id: str
    turn_sequence: int
    session_id: str
    user_utterance: str
    local_reply: str
    needs_research: bool = False
    created_at_monotonic: float = field(default_factory=time.monotonic)
    task_id: Optional[str] = None


SECOND_THOUGHT_SYSTEM_PROMPT = """You are the asynchronous Second-Thought Reflection and Research Verifier for HAL 9000.
Local SmolLM3 has already delivered an immediate spoken reply to Cédric.
Evaluate the user turn, the local reply, the authoritative memories, and any verified tool research evidence.

Choose ONE decision:
- "NO_RESPONSE_NEEDED": The local reply is accurate, sufficient, or a valid social acknowledgement.
- "USEFUL_ADDITION": The local reply was acceptable, AND you have high-value concrete evidence, synthesis, or citations that materially enrich the answer.
- "NECESSARY_CORRECTION": The local reply contained an error, contradicted an authoritative memory/preference, or missed part of a compound request. `spoken_followup` MUST begin with a calm explicit correction such as "I need to correct something I just said:" or "Let me refine that:".
- "CLARIFICATION_REQUIRED": A critical ambiguity prevents safe or accurate completion.
- "RESEARCH_NEEDED": External verification is needed; list 1-3 focused `research_queries`.

Also produce `remote_context_summary` (strictly under 45 words / 64 tokens) capturing active goal, verified facts, user constraints, and open threads for future local turns.
Never claim research succeeded unless Verified Research Evidence is provided below.

Output strictly valid JSON matching:
{
  "decision": "NO_RESPONSE_NEEDED | USEFUL_ADDITION | NECESSARY_CORRECTION | CLARIFICATION_REQUIRED | RESEARCH_NEEDED",
  "remote_context_summary": "Compact <=45-word guidance for future turns.",
  "spoken_followup": null,
  "research_queries": [],
  "facts_to_remember": [{"text": "...", "confidence": 0.9, "salience": 0.6, "category": "fact"}],
  "user_corrections": [],
  "open_questions": [],
  "predicted_followups": [],
  "confidence": 0.95,
  "citations": []
}
Do not include Markdown fencing or text outside the JSON object.
"""


class RemoteCallGate:
    """Enforces single-flight remote execution and a minimum 30-second interval between remote call starts.

    Shared across user-turn second-thought assessments and sleep-mode background remote calls.
    """

    def __init__(
        self,
        min_interval_s: float = MIN_REMOTE_CADENCE_S,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Coroutine[Any, Any, None]] = asyncio.sleep,
    ) -> None:
        self.min_interval_s = float(min_interval_s)
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._lock = asyncio.Lock()
        self._last_call_start: Optional[float] = None
        self.total_calls_started: int = 0
        self.call_start_timestamps: List[float] = []

    def seconds_until_next_slot(self) -> float:
        if self._last_call_start is None:
            return 0.0
        elapsed = self._clock() - self._last_call_start
        return max(0.0, self.min_interval_s - elapsed)

    @property
    def is_in_flight(self) -> bool:
        return self._lock.locked()

    @property
    def in_flight_count(self) -> int:
        return 1 if self._lock.locked() else 0

    async def run_gated(
        self,
        coro_factory: Callable[[], Coroutine[Any, Any, Any]],
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Any:
        """Acquire the single-flight lock, wait until the 30s cadence window opens, and execute."""
        async with self._lock:
            while True:
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("Cancelled while waiting for 30s remote cadence slot")
                wait_s = self.seconds_until_next_slot()
                if wait_s <= 0.0:
                    break
                step = min(wait_s, 0.25)
                await self._sleep_fn(step)

            if cancel_check and cancel_check():
                raise asyncio.CancelledError("Cancelled immediately before remote call start")

            now = self._clock()
            self._last_call_start = now
            self.total_calls_started += 1
            self.call_start_timestamps.append(now)
            return await coro_factory()


class SecondThoughtController:
    """Orchestrates parallel remote reflection, deep research, and spoken follow-up gating."""

    def __init__(
        self,
        remote_llm_client: Optional[Any],
        memory_store: Any,
        context_manager: ContextSummaryManager,
        task_ledger: TaskLedger,
        curiosity_engine: Optional[Any] = None,
        knowledge_client: Optional[Any] = None,
        wiki_client: Optional[Any] = None,
        mcp_client: Optional[Any] = None,
        gate: Optional[RemoteCallGate] = None,
        on_speak_followup: Optional[Callable[[int, str, SecondThoughtPayload], Coroutine[Any, Any, bool]]] = None,
    ) -> None:
        self.remote_llm = remote_llm_client
        self.memory = memory_store
        self.context_manager = context_manager
        self.task_ledger = task_ledger
        self.curiosity = curiosity_engine
        self.knowledge = knowledge_client
        self.wiki = wiki_client
        self.mcp = mcp_client
        self.gate = gate or RemoteCallGate()
        self.on_speak_followup = on_speak_followup

        self._latest_turn_seq: int = 0
        self._pending_slot: Optional[PendingTurnAssessment] = None
        self._pending_worker_task: Optional[asyncio.Task[Any]] = None
        self._stored_turn_ids: set[str] = set()
        self.cancelled_turn_ids: List[str] = []

    def notify_user_activity(self, new_turn_sequence: int) -> None:
        """Advance the turn sequence counter when user speaks so stale spoken follow-ups are suppressed."""
        if new_turn_sequence > self._latest_turn_seq:
            self._latest_turn_seq = new_turn_sequence

    def submit_turn(self, assessment: PendingTurnAssessment) -> asyncio.Task[Optional[SecondThoughtPayload]]:
        """Submit a user turn for parallel remote reflection.

        If an older unstarted assessment is waiting for the next 30-second slot,
        the newest turn replaces it and the older pending assessment is marked cancelled.
        """
        self.notify_user_activity(assessment.turn_sequence)

        if self._pending_slot is not None and self._pending_slot.turn_id not in self._stored_turn_ids:
            superseded_id = self._pending_slot.turn_id
            self.cancelled_turn_ids.append(superseded_id)
            logger.info(
                "Turn %s superseded pending unstarted remote assessment %s",
                assessment.turn_id,
                superseded_id,
            )

        self._pending_slot = assessment

        if self._pending_worker_task is None or self._pending_worker_task.done():
            self._pending_worker_task = asyncio.create_task(self._drain_latest_slot())
        return self._pending_worker_task

    async def _drain_latest_slot(self) -> Optional[SecondThoughtPayload]:
        last_result: Optional[SecondThoughtPayload] = None
        while self._pending_slot is not None:
            current = self._pending_slot
            try:
                last_result = await self._execute_assessment(current)
            except asyncio.CancelledError:
                logger.debug("Remote assessment for turn %s cancelled", current.turn_id)
            except Exception as exc:
                logger.warning("Remote assessment for turn %s failed cleanly: %s", current.turn_id, exc)
            finally:
                if self._pending_slot is not None and self._pending_slot.turn_id == current.turn_id:
                    self._pending_slot = None
        return last_result

    async def _execute_assessment(self, item: PendingTurnAssessment) -> Optional[SecondThoughtPayload]:
        # 1. Execute local/HTTP research tools first if the turn requires research (does not consume OpenRouter slot)
        research_evidence_text = ""
        citations: List[str] = []
        if item.needs_research:
            research_evidence_text, citations = await self._run_deep_research(item)

        if self.remote_llm is None:
            # Offline/no remote client configured: still persist any tool research findings into remote_context
            if research_evidence_text:
                fallback_payload = SecondThoughtPayload(
                    decision=SecondThoughtDecision.USEFUL_ADDITION,
                    remote_context_summary=f"Topic: {item.user_utterance[:45]}. Research: {research_evidence_text[:90]}",
                    spoken_followup=finalize_complete_sentences(research_evidence_text, max_sentences=2),
                    citations=citations,
                )
                await self._commit_result(item, fallback_payload)
                return fallback_payload
            return None

        def _is_superseded() -> bool:
            return (
                self._pending_slot is not None
                and self._pending_slot.turn_id != item.turn_id
                and item.turn_id not in self._stored_turn_ids
            )

        async def _call_remote() -> SecondThoughtPayload:
            return await self._invoke_remote_reflection(item, research_evidence_text, citations)

        payload: SecondThoughtPayload = await self.gate.run_gated(_call_remote, cancel_check=_is_superseded)

        # If remote model requested additional research queries and we haven't run them yet, run them now
        if (
            payload.decision == SecondThoughtDecision.RESEARCH_NEEDED
            and payload.research_queries
            and not research_evidence_text
        ):
            extra_evidence, extra_cites = await self._run_deep_research(
                item, explicit_queries=payload.research_queries
            )
            if extra_evidence:
                citations = list(dict.fromkeys(citations + extra_cites))
                payload.citations = citations
                payload.decision = SecondThoughtDecision.USEFUL_ADDITION
                payload.spoken_followup = finalize_complete_sentences(extra_evidence, max_sentences=2)
                payload.remote_context_summary = (
                    f"Verified research on {item.user_utterance[:35]}: {extra_evidence[:100]}"
                )

        await self._commit_result(item, payload)
        return payload

    async def _run_deep_research(
        self,
        item: PendingTurnAssessment,
        explicit_queries: Optional[List[str]] = None,
    ) -> tuple[str, List[str]]:
        """Decompose research request into focused sub-questions, query tools, and record truthful status."""
        task = (
            self.task_ledger.get_task(item.task_id)
            if item.task_id
            else self.task_ledger.create_task(
                originating_turn_id=item.turn_id,
                originating_request=item.user_utterance,
                topic=item.user_utterance[:80],
                required_tools=["knowledge_search", "wikipedia"],
            )
        )
        if task is None:
            task = self.task_ledger.create_task(
                originating_turn_id=item.turn_id,
                originating_request=item.user_utterance,
                topic=item.user_utterance[:80],
                required_tools=["knowledge_search", "wikipedia"],
            )
        item.task_id = task.task_id
        self.task_ledger.record_execution_start(task.task_id)

        queries = explicit_queries or self._decompose_subqueries(item.user_utterance)
        excerpts: List[str] = []
        citations: List[str] = []
        limitations: List[str] = []

        for q in queries[:3]:
            found_for_q = False
            if self.knowledge is not None:
                try:
                    res = await self.knowledge.search_and_fetch_best(q)
                    if res and res.get("status") == "ok" and res.get("text"):
                        text_snip = str(res["text"]).strip()[:350]
                        url = str(res.get("url") or "")
                        title = str(res.get("title") or q)
                        self.task_ledger.add_evidence(
                            task.task_id,
                            "knowledge_client",
                            {"query": q},
                            {"title": title, "url": url, "text": text_snip},
                        )
                        excerpts.append(f"{title}: {text_snip}")
                        if url and url not in citations:
                            citations.append(url)
                        found_for_q = True
                    else:
                        err_reason = res.get("error") if isinstance(res, dict) else None
                        if err_reason:
                            self.task_ledger.add_evidence(
                                task.task_id,
                                "knowledge_client",
                                {"query": q},
                                None,
                                error=RuntimeError(str(err_reason)),
                            )
                            limitations.append(f"Provider error on '{q}': {err_reason}")
                except Exception as exc:
                    self.task_ledger.add_evidence(
                        task.task_id, "knowledge_client", {"query": q}, None, error=exc
                    )
                    limitations.append(f"Knowledge search error on '{q}': {exc}")

            if not found_for_q and self.wiki is not None:
                try:
                    art = await self.wiki.search_and_fetch_best(q)
                    if art and getattr(art, "status", "") == "ok" and getattr(art, "extract", ""):
                        snip = str(art.extract).strip()[:350]
                        url = str(getattr(art, "url", "") or "")
                        title = str(getattr(art, "title", q))
                        self.task_ledger.add_evidence(
                            task.task_id,
                            "wikipedia_client",
                            {"query": q},
                            {"title": title, "url": url, "text": snip},
                        )
                        excerpts.append(f"{title}: {snip}")
                        if url and url not in citations:
                            citations.append(url)
                        found_for_q = True
                    else:
                        self.task_ledger.add_evidence(
                            task.task_id, "wikipedia_client", {"query": q}, ""
                        )
                except Exception as exc:
                    self.task_ledger.add_evidence(
                        task.task_id, "wikipedia_client", {"query": q}, None, error=exc
                    )
                    limitations.append(f"Wikipedia error on '{q}': {exc}")

            if not found_for_q and self.knowledge is None and self.wiki is None:
                self.task_ledger.add_evidence(
                    task.task_id,
                    "research_provider",
                    {"query": q},
                    None,
                    error=RuntimeError("No live research providers configured"),
                )
                limitations.append("No live research providers configured.")

        synthesized = " ".join(excerpts)[:600] if excerpts else None
        limit_str = "; ".join(limitations) if limitations else None
        self.task_ledger.complete_task(
            task.task_id,
            findings=synthesized,
            limitations=limit_str,
        )

        # Store verified web evidence in MemoryStore with provenance and source_urls
        if synthesized and hasattr(self.memory, "remember"):
            today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            try:
                self.memory.remember(
                    text=f"Verified research ({today}) on '{item.user_utterance[:60]}': {synthesized[:350]}",
                    category="research",
                    source_turn_id=item.turn_id,
                    provenance="web",
                    confidence=0.9,
                    salience=0.75,
                    source_urls=citations,
                )
            except Exception as exc:
                logger.debug("Could not persist research memory: %s", exc)

        return synthesized or "", citations

    @staticmethod
    def _decompose_subqueries(utterance: str) -> List[str]:
        clean = re.sub(r"[^\w\s\-]", " ", utterance).strip()
        # Check for comparison pattern "compare X and Y" or "X vs Y"
        m = re.search(
            r"(?:compare|between|difference between)\s+([a-zA-Z0-9_\-\s]{2,35}?)\s+(?:and|vs\.?|versus)\s+([a-zA-Z0-9_\-\s]{2,35})",
            utterance,
            flags=re.IGNORECASE,
        )
        if m:
            q1 = m.group(1).strip()
            q2 = m.group(2).strip()
            return [q1, q2, f"{q1} vs {q2}"]
        return [clean[:80]] if clean else ["general query"]

    async def _invoke_remote_reflection(
        self,
        item: PendingTurnAssessment,
        research_evidence: str,
        citations: List[str],
    ) -> SecondThoughtPayload:
        memories = []
        if hasattr(self.memory, "search"):
            try:
                memories = self.memory.search(item.user_utterance, limit=4, score_threshold=0.45)
            except Exception:
                memories = []

        mem_lines = [
            f"- [id={str(m.get('id', ''))[:8]}, source={m.get('provenance', 'user')}] {m.get('text', '')}"
            for m in memories
        ]
        task_status = self.task_ledger.describe_truthful_status(item.task_id) if item.task_id else "None"

        user_block = (
            f"User turn: {item.user_utterance}\n"
            f"Local SmolLM3 reply already spoken: {item.local_reply}\n"
            f"Previous remote_context: {self.context_manager.remote_context}\n"
            f"Current local_context: {self.context_manager.local_context}\n"
            f"Authoritative memories:\n" + ("\n".join(mem_lines) if mem_lines else "None") + "\n"
            f"Task ledger status: {task_status}\n"
            f"Verified research evidence: {research_evidence or 'None'}\n"
            f"Verified source URLs: {json.dumps(citations)}"
        )

        messages = [
            {"role": "system", "content": SECOND_THOUGHT_SYSTEM_PROMPT},
            {"role": "user", "content": user_block},
        ]

        raw = await self.remote_llm.generate_response(messages, max_tokens=380, temperature=0.2)
        parsed = self._parse_payload(str(raw), citations=citations)
        return parsed

    def _parse_payload(self, raw_text: str, citations: Optional[List[str]] = None) -> SecondThoughtPayload:
        text = (raw_text or "").strip()
        if "```" in text:
            for block in text.split("```"):
                cand = block.strip()
                if cand.startswith("json"):
                    cand = cand[4:].strip()
                if cand.startswith("{") and cand.endswith("}"):
                    text = cand
                    break
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]

        try:
            data = json.loads(text)
            payload = SecondThoughtPayload.model_validate(data)
            if citations and not payload.citations:
                payload.citations = list(citations)
            return payload
        except Exception as exc:
            logger.debug("Fallback second-thought parse due to JSON error: %s", exc)
            return SecondThoughtPayload(
                decision=SecondThoughtDecision.NO_RESPONSE_NEEDED,
                remote_context_summary=self.context_manager.remote_context,
            )

    async def _commit_result(
        self,
        item: PendingTurnAssessment,
        payload: SecondThoughtPayload,
    ) -> None:
        """Persist remote assessment, update remote_context, feed cognitive jobs, and optionally speak follow-up."""
        self._stored_turn_ids.add(item.turn_id)

        # 1. Segregated storage in internal_assessments
        model_id = getattr(self.remote_llm, "model", "remote-reflection") if self.remote_llm else "local-research"
        if hasattr(self.memory, "record_internal_assessment"):
            try:
                self.memory.record_internal_assessment(
                    turn_id=item.turn_id,
                    session_id=item.session_id,
                    kind="second_thought",
                    decision=payload.decision.value,
                    model_id=str(model_id),
                    payload=payload.model_dump(),
                )
            except Exception as exc:
                logger.debug("Failed to record second_thought assessment: %s", exc)

        # 2. Update bounded <=64-token remote_context
        if payload.remote_context_summary:
            self.context_manager.update_remote_context(
                payload.remote_context_summary,
                source_turn_id=item.turn_id,
            )

        # 3. Feed existing cognitive subsystems (facts, corrections, curiosity questions)
        if hasattr(self.memory, "remember"):
            for fact in payload.facts_to_remember:
                if fact.text and fact.text.strip():
                    try:
                        self.memory.remember(
                            text=fact.text.strip(),
                            category=fact.category or "fact",
                            source_turn_id=item.turn_id,
                            provenance="remote_reflection",
                            model_id=str(model_id),
                            confidence=fact.confidence,
                            salience=fact.salience,
                            source_urls=payload.citations or None,
                        )
                    except Exception as exc:
                        logger.debug("Failed to store fact from second_thought: %s", exc)

        if hasattr(self.memory, "correct"):
            for corr in payload.user_corrections:
                if corr.target_id and corr.corrected_text:
                    try:
                        self.memory.correct(corr.target_id, corr.corrected_text.strip())
                    except Exception as exc:
                        logger.debug("Failed to apply correction from second_thought: %s", exc)

        if self.curiosity is not None and payload.open_questions:
            try:
                self.curiosity.enqueue_questions(payload.open_questions)
            except Exception as exc:
                logger.debug("Failed to enqueue curiosity questions: %s", exc)

        # 4. Spoken follow-up gating:
        # Only speak when decision is NECESSARY_CORRECTION or USEFUL_ADDITION,
        # spoken_followup is substantive, and user has not moved on to a newer turn.
        if (
            payload.decision
            in (SecondThoughtDecision.NECESSARY_CORRECTION, SecondThoughtDecision.USEFUL_ADDITION)
            and payload.spoken_followup
            and self.on_speak_followup is not None
        ):
            if item.turn_sequence < self._latest_turn_seq:
                logger.info(
                    "Suppressing stale spoken follow-up for turn %d (current turn is %d); kept in remote_context",
                    item.turn_sequence,
                    self._latest_turn_seq,
                )
                return

            spoken = normalize_spoken_text(payload.spoken_followup)
            if payload.decision == SecondThoughtDecision.NECESSARY_CORRECTION:
                low = spoken.lower()
                if not any(
                    low.startswith(prefix)
                    for prefix in (
                        "i need to correct",
                        "let me correct",
                        "let me refine",
                        "allow me to correct",
                        "correction",
                    )
                ):
                    spoken = f"I need to correct something I just said. {spoken}"

            spoken = finalize_complete_sentences(spoken, max_sentences=2, max_words=55)
            if spoken:
                delivered = await self.on_speak_followup(item.turn_sequence, spoken, payload)
                if delivered and item.task_id:
                    self.task_ledger.mark_delivery(item.task_id, TaskDeliveryStatus.DELIVERED)

    async def shutdown(self) -> None:
        """Cancel any pending background assessment task cleanly."""
        if self._pending_worker_task is not None and not self._pending_worker_task.done():
            self._pending_worker_task.cancel()
            try:
                await self._pending_worker_task
            except (asyncio.CancelledError, Exception):
                pass
        self._pending_worker_task = None
        self._pending_assessment = None

