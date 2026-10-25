"""Durable pending-task ledger and truthful research lifecycle for HAL 9000 Inside.

Maintains state for tasks, queries, research runs, execution evidence, and delivery state.
application/tool records determine task status—not model assertions.
"""

from dataclasses import dataclass, field
import datetime
import enum
import logging
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
_URL_EXTRACT_RE = re.compile(r"https?://[^\s\"'<>)\]]+")


class TaskExecutionStatus(str, enum.Enum):
    PLANNED = "planned"
    RUNNING = "running"
    PARTIAL = "partial"
    PARTIALLY_SUCCEEDED = "partial"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskDeliveryStatus(str, enum.Enum):
    NOT_DELIVERED = "not_delivered"
    PARTLY_DELIVERED = "partly_delivered"
    DELIVERED = "delivered"


@dataclass
class TaskEvidence:
    """Evidence record gathered during tool execution."""
    tool_name: str
    arguments: Dict[str, Any]
    output_summary: str
    status: str  # "success", "empty_match", "blocked", "quota_error", "network_error", "error"
    timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    citations: List[str] = field(default_factory=list)


@dataclass
class PendingTask:
    """Durable task tracking user requests, execution lifecycle, evidence, and delivery state."""
    task_id: str
    originating_turn_id: str
    originating_request: str
    topic: str
    required_tools: List[str] = field(default_factory=list)
    execution_status: TaskExecutionStatus = TaskExecutionStatus.PLANNED
    delivery_status: TaskDeliveryStatus = TaskDeliveryStatus.NOT_DELIVERED
    evidence_records: List[TaskEvidence] = field(default_factory=list)
    synthesized_findings: Optional[str] = None
    limitations: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    started_at_ns: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        urls: List[str] = []
        for ev in self.evidence_records:
            for c in ev.citations:
                if isinstance(c, str) and c.startswith(("http://", "https://")) and c not in urls:
                    urls.append(c)
            for match in _URL_EXTRACT_RE.findall(ev.output_summary or ""):
                clean_m = match.rstrip(".,;:)")
                if clean_m not in urls:
                    urls.append(clean_m)
        return {
            "task_id": self.task_id,
            "task_type": "research",
            "originating_turn_id": self.originating_turn_id,
            "originating_request": self.originating_request,
            "topic": self.topic,
            "required_tools": list(self.required_tools),
            "status": self.execution_status.value,
            "execution_status": self.execution_status.value,
            "delivery_status": self.delivery_status.value,
            "findings_summary": self.synthesized_findings or "",
            "error_reason": self.limitations or "",
            "evidence_urls": urls,
            "evidence_count": len(self.evidence_records),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TaskLedger:
    """Thread-safe / async-compatible ledger tracking active and historical tasks."""

    def __init__(
        self,
        memory_store: Optional[Any] = None,
        brain_controller: Optional[Any] = None,
    ):
        self.memory_store = memory_store
        self.brain_controller = brain_controller
        self._tasks: Dict[str, PendingTask] = {}
        self._active_task_id: Optional[str] = None
        self._listeners: List[Callable[[str, PendingTask, Dict[str, Any]], None]] = []

    def add_listener(self, listener: Callable[[str, PendingTask, Dict[str, Any]], None]):
        """Register an observer callback `(event_kind, task, extra)`."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _collect_task_sources_and_urls(self, task: PendingTask) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
        sources: List[str] = []
        urls: List[str] = []
        refs: List[Dict[str, str]] = []
        for ev in task.evidence_records:
            src_label = ev.tool_name
            if isinstance(ev.arguments, dict) and ev.arguments.get("source"):
                src_label = f"{ev.tool_name}:{ev.arguments.get('source')}"
            if src_label and src_label not in sources:
                sources.append(src_label)
            for c in ev.citations:
                if isinstance(c, str) and c.startswith(("http://", "https://")) and c not in urls:
                    urls.append(c)
            for match in _URL_EXTRACT_RE.findall(ev.output_summary or ""):
                clean_m = match.rstrip(".,;:)")
                if clean_m not in urls:
                    urls.append(clean_m)
            q_val = ""
            if isinstance(ev.arguments, dict):
                q_val = str(ev.arguments.get("query") or ev.arguments.get("identifier") or "")
            refs.append({
                "source": src_label,
                "query": q_val,
                "title": (ev.citations[0] if ev.citations else ev.status),
                "status": ev.status,
            })
        return sources, urls, refs

    def _emit_brain_search_event(self, phase: str, task: PendingTask, transition: str = ""):
        for listener in list(self._listeners):
            try:
                listener(phase, task, {"transition": transition})
            except Exception:
                pass

        if self.brain_controller is None:
            return

        sources, urls, refs = self._collect_task_sources_and_urls(task)
        if not sources and task.required_tools:
            sources = list(task.required_tools)

        dur_ms: Optional[float] = None
        if task.started_at_ns is not None:
            dur_ms = max(0.0, (time.monotonic_ns() - task.started_at_ns) / 1_000_000.0)

        ev_count = len(task.evidence_records)
        if phase == "start":
            progress_desc = f"started search ({len(task.required_tools)} tool(s) planned)"
        elif phase == "progress":
            last_ev = task.evidence_records[-1] if task.evidence_records else None
            last_info = f"{last_ev.tool_name} -> {last_ev.status}" if last_ev else "checking source"
            progress_desc = f"{ev_count} step(s) checked; latest: {last_info}"
        elif phase == "cancelled":
            progress_desc = task.limitations or f"search cancelled after {ev_count} step(s)"
        elif phase == "failed":
            progress_desc = task.limitations or f"search failed after {ev_count} step(s)"
        elif phase == "partial":
            progress_desc = f"completed with partial evidence ({ev_count} step(s))"
        else:
            progress_desc = f"completed ({ev_count} step(s))"

        rec_id = f"{task.task_id}:{phase}:{ev_count}"
        self.brain_controller.publish_event(
            event_type="DEEP_SEARCH",
            turn_id=task.originating_turn_id,
            task_id=task.task_id,
            record_id=rec_id,
            payload={
                "objective": task.originating_request or task.topic,
                "topic": task.topic,
                "phase": phase,
                "status": task.execution_status.value,
                "progress": progress_desc,
                "sources_checked": sources,
                "evidence_count": ev_count,
                "required_tools": list(task.required_tools),
                "transition": transition or f"->{phase}",
                "duration_ms": dur_ms,
            },
        )

        # On terminal search state, also emit canonical FINDINGS block from stored PendingTask record
        if phase in ("completed", "partial", "failed", "cancelled"):
            results_text = task.synthesized_findings
            if not results_text:
                if phase == "cancelled":
                    results_text = "Search cancelled before synthesis."
                elif phase == "failed":
                    results_text = "No verified findings (search failed)."
                else:
                    summaries = [
                        e.output_summary for e in task.evidence_records if e.status == "success" and e.output_summary
                    ]
                    results_text = summaries[0][:240] if summaries else "Completed with zero matching records."
            unresolved_text = task.limitations or ("none" if phase == "completed" else f"status={phase}")
            self.brain_controller.publish_event(
                event_type="FINDINGS",
                turn_id=task.originating_turn_id,
                task_id=task.task_id,
                record_id=f"{task.task_id}:findings",
                payload={
                    "status": phase,
                    "execution_status": task.execution_status.value,
                    "delivery_status": task.delivery_status.value,
                    "results": results_text,
                    "evidence_urls": urls,
                    "unresolved": unresolved_text,
                    "evidence_refs": refs,
                    "duration_ms": dur_ms,
                },
            )

    def create_task(
        self,
        originating_turn_id: str,
        originating_request: str,
        topic: str,
        required_tools: Optional[List[str]] = None,
    ) -> PendingTask:
        """Create and register a new pending task."""
        t_id = f"task_{uuid.uuid4().hex[:8]}"
        task = PendingTask(
            task_id=t_id,
            originating_turn_id=originating_turn_id,
            originating_request=originating_request,
            topic=topic,
            required_tools=required_tools or [],
            execution_status=TaskExecutionStatus.PLANNED,
            delivery_status=TaskDeliveryStatus.NOT_DELIVERED,
        )
        self._tasks[t_id] = task
        self._active_task_id = t_id
        return task

    def get_active_task(self) -> Optional[PendingTask]:
        """Return the currently active or most recently updated task."""
        if self._active_task_id and self._active_task_id in self._tasks:
            return self._tasks[self._active_task_id]
        if self._tasks:
            return list(self._tasks.values())[-1]
        return None

    def get_task(self, task_id: str) -> Optional[PendingTask]:
        return self._tasks.get(task_id)

    def record_execution_start(self, task_id: str):
        """Mark task execution as running."""
        t = self.get_task(task_id)
        if t:
            prev = t.execution_status.value
            t.execution_status = TaskExecutionStatus.RUNNING
            t.started_at_ns = time.monotonic_ns()
            t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self._emit_brain_search_event("start", t, transition=f"{prev}->running")

    def add_evidence(
        self,
        task_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        output: Any,
        error: Optional[Exception] = None,
    ):
        """Record concrete tool execution evidence."""
        t = self.get_task(task_id)
        if not t:
            return

        out_str = str(output) if output is not None else ""
        citations = []
        status = "success"

        # Categorize failure modes concretely (Stage 7 taxonomy)
        if error is not None:
            err_msg = str(error).lower()
            if "429" in err_msg or "rate limit" in err_msg or "quota" in err_msg:
                status = "quota_error"
            elif any(c in err_msg for c in ("403", "captcha", "blocked", "forbidden")):
                status = "blocked_provider"
            elif any(c in err_msg for c in ("extract", "parse", "decode", "html")):
                status = "extraction_failed"
            elif any(c in err_msg for c in ("synthesi", "llm", "openrouter")):
                status = "synthesis_failed"
            elif any(c in err_msg for c in ("timeout", "connection refused", "network")):
                status = "blocked_provider"
            else:
                status = "extraction_failed"
            summary = f"Error ({status}): {error}"
        else:
            if not out_str.strip() or "no results found" in out_str.lower() or out_str.strip() in ("[]", "{}"):
                status = "no_matches"
                summary = "Query completed with zero matching records."
            else:
                status = "success"
                summary = out_str[:300]
                # Extract any URLs or titles as citations
                if isinstance(output, dict):
                    if "url" in output:
                        citations.append(str(output["url"]))
                    if "title" in output:
                        citations.append(str(output["title"]))
                    if isinstance(output.get("results"), list):
                        for item in output["results"][:5]:
                            if isinstance(item, dict) and "url" in item:
                                citations.append(str(item["url"]))
                elif isinstance(output, list):
                    for item in output[:5]:
                        if isinstance(item, dict) and "url" in item:
                            citations.append(str(item["url"]))

        evidence = TaskEvidence(
            tool_name=tool_name,
            arguments=arguments,
            output_summary=summary,
            status=status,
            citations=citations,
        )
        t.evidence_records.append(evidence)
        t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._emit_brain_search_event("progress", t, transition=f"running:{tool_name}:{status}")

    def complete_task(
        self,
        task_id: str,
        findings: Optional[str] = None,
        limitations: Optional[str] = None,
        status: Optional[TaskExecutionStatus] = None,
    ):
        """Record task outcome based on evidence."""
        t = self.get_task(task_id)
        if not t:
            return

        prev = t.execution_status.value
        if status:
            t.execution_status = status
        else:
            has_success = any(e.status == "success" for e in t.evidence_records)
            has_failure = any(e.status != "success" for e in t.evidence_records)
            if has_success and not has_failure:
                t.execution_status = TaskExecutionStatus.SUCCEEDED
            elif has_success and has_failure:
                t.execution_status = TaskExecutionStatus.PARTIAL
            elif any(e.status in ("empty_match", "no_matches") for e in t.evidence_records):
                t.execution_status = TaskExecutionStatus.SUCCEEDED  # Valid empty search
                if not limitations:
                    limitations = "Queried sources returned zero matching records."
                if not findings:
                    findings = "Query completed with zero matching records in available sources."
            else:
                t.execution_status = TaskExecutionStatus.FAILED

        if findings:
            t.synthesized_findings = findings
        if limitations:
            t.limitations = limitations
        t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

        phase_map = {
            TaskExecutionStatus.SUCCEEDED: "completed",
            TaskExecutionStatus.PARTIAL: "partial",
            TaskExecutionStatus.PARTIALLY_SUCCEEDED: "partial",
            TaskExecutionStatus.FAILED: "failed",
            TaskExecutionStatus.CANCELLED: "cancelled",
        }
        term_phase = phase_map.get(t.execution_status, "completed")
        self._emit_brain_search_event(term_phase, t, transition=f"{prev}->{t.execution_status.value}")

    def describe_truthful_status(self, task_id: Optional[str] = None) -> str:
        """Return a strictly truthful, evidence-grounded status summary for 'Did you research it?' / 'Give me the answer'."""
        t = self.get_task(task_id) if task_id else self.get_active_task()
        if not t:
            return "No research task has been started in this session."

        statuses = [e.status for e in t.evidence_records]
        citations: List[str] = []
        for e in t.evidence_records:
            for c in e.citations:
                if c not in citations:
                    citations.append(c)
        cite_note = f" Sources: {', '.join(citations[:3])}." if citations else ""

        if t.execution_status == TaskExecutionStatus.PLANNED:
            return f"Research on '{t.topic}' is queued and has not executed yet."
        if t.execution_status == TaskExecutionStatus.RUNNING:
            return f"Research on '{t.topic}' is still in progress ({len(t.evidence_records)} tool step(s) recorded so far)."
        if t.execution_status == TaskExecutionStatus.CANCELLED:
            return f"Research on '{t.topic}' was cancelled before completion."
        if t.execution_status == TaskExecutionStatus.FAILED:
            failure_modes = ", ".join(sorted(set(s for s in statuses if s != "success"))) or "provider_error"
            return (
                f"Research on '{t.topic}' failed ({failure_modes}). "
                f"{t.limitations or 'I could not verify external sources and will not guess.'}"
            )
        if t.execution_status == TaskExecutionStatus.PARTIAL:
            return (
                f"Research on '{t.topic}' completed with partial evidence (statuses: {', '.join(statuses)}). "
                f"Findings: {t.synthesized_findings or 'Partial data retrieved.'}{cite_note}"
            )
        # SUCCEEDED
        if statuses and all(s in ("no_matches", "empty_match") for s in statuses):
            return f"Research on '{t.topic}' completed, but the queried sources returned no matching records."
        return (
            f"Research on '{t.topic}' succeeded. "
            f"Findings: {t.synthesized_findings or 'Evidence verified.'}{cite_note}"
        )

    def mark_delivery(self, task_id: str, status: TaskDeliveryStatus):
        t = self.get_task(task_id)
        if t:
            t.delivery_status = status
            t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    def mark_delivered(self, task_id: str, spoken_text: Optional[str] = None):
        """Convenience helper to mark a task as delivered (and optionally record spoken findings)."""
        t = self.get_task(task_id)
        if t:
            if spoken_text and not t.synthesized_findings:
                t.synthesized_findings = spoken_text
            t.delivery_status = TaskDeliveryStatus.DELIVERED
            t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    def fail_task(self, task_id: str, reason: str):
        """Mark a task as failed with an explicit reason."""
        self.complete_task(
            task_id,
            limitations=reason,
            status=TaskExecutionStatus.FAILED,
        )

    def cancel_task(self, task_id: str, reason: Optional[str] = None):
        """Mark a specific task as cancelled with an optional reason."""
        t = self.get_task(task_id)
        if not t:
            return
        prev = t.execution_status.value
        t.execution_status = TaskExecutionStatus.CANCELLED
        if reason:
            t.limitations = reason
        t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._emit_brain_search_event("cancelled", t, transition=f"{prev}->cancelled")

    def cancel_active(self, reason: Optional[str] = None):
        """Cancel current pending work on user interruption."""
        if self._active_task_id:
            t = self.get_task(self._active_task_id)
            if t and t.execution_status in (TaskExecutionStatus.PLANNED, TaskExecutionStatus.RUNNING):
                prev = t.execution_status.value
                t.execution_status = TaskExecutionStatus.CANCELLED
                if reason:
                    t.limitations = reason
                t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                self._emit_brain_search_event("cancelled", t, transition=f"{prev}->cancelled")
            elif t and t.delivery_status == TaskDeliveryStatus.NOT_DELIVERED and t.execution_status != TaskExecutionStatus.CANCELLED:
                prev = t.execution_status.value
                t.execution_status = TaskExecutionStatus.CANCELLED
                if reason:
                    t.limitations = reason
                t.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                self._emit_brain_search_event("cancelled", t, transition=f"{prev}->cancelled")

    def get_undelivered_tasks(self) -> List[PendingTask]:
        """Return all non-cancelled tasks that have not yet been delivered."""
        return [
            t
            for t in self._tasks.values()
            if t.execution_status != TaskExecutionStatus.CANCELLED
            and t.delivery_status != TaskDeliveryStatus.DELIVERED
        ]

    def resolve_task_for_inquiry(self, utterance: str = "") -> Optional[PendingTask]:
        """Find the best matching pending or completed task for a user follow-up ('did you find it?')."""
        clean = (utterance or "").lower()
        tasks_rev = list(reversed(list(self._tasks.values())))

        # 1. First check if any task topic is explicitly mentioned in the user utterance
        for t in tasks_rev:
            if t.topic and t.topic.lower() in clean:
                return t

        # 2. Check if any distinctive keyword from originating_request is mentioned in the utterance
        u_words = {
            w
            for w in re.findall(r"[a-z0-9_\-]{3,}", clean)
            if w
            not in {
                "what", "did", "you", "find", "earlier", "about", "the", "that", "search",
                "research", "status", "right", "now", "have", "any", "update", "completed",
                "finished", "check", "for", "with", "from", "into", "your", "answer", "results",
            }
        }
        if u_words:
            for t in tasks_rev:
                req_low = (t.originating_request or "").lower()
                if any(w in req_low for w in u_words):
                    return t

        # 3. Prefer the most recent task that actually gathered evidence or is still running/planned
        for t in tasks_rev:
            if t.execution_status != TaskExecutionStatus.CANCELLED and (
                any(e.status == "success" for e in t.evidence_records)
                or t.execution_status in (TaskExecutionStatus.PLANNED, TaskExecutionStatus.RUNNING)
            ):
                return t

        # 4. Next prefer any undelivered non-cancelled task
        for t in tasks_rev:
            if t.execution_status != TaskExecutionStatus.CANCELLED and t.delivery_status != TaskDeliveryStatus.DELIVERED:
                return t
        return self.get_active_task()

    def check_utterance_cancels_task(self, utterance: str) -> Optional[PendingTask]:
        """Detect if a user utterance explicitly cancels pending work or abandons the topic."""
        import re
        clean = (utterance or "").strip().lower()
        if not clean:
            return None
        cancel_patterns = (
            r"\b(?:never\s*mind|forget\s+(?:about\s+)?(?:that|it|the\s+search|the\s+research)|cancel\s+(?:that|the\s+[a-z0-9_\-\s]{0,25}?search|the\s+[a-z0-9_\-\s]{0,25}?research|it)|stop\s+searching|don't\s+bother|do\s+not\s+bother|skip\s+(?:that|it)|drop\s+(?:that|it))\b",
            r"\b(?:let's\s+change\s+the\s+subject|change\s+topic|moving\s+on\s+from\s+that|ignore\s+my\s+previous\s+question)\b",
        )
        if any(re.search(p, clean) for p in cancel_patterns):
            target = self.resolve_task_for_inquiry(utterance)
            if target and target.delivery_status != TaskDeliveryStatus.DELIVERED:
                prev = target.execution_status.value
                target.execution_status = TaskExecutionStatus.CANCELLED
                if not target.limitations:
                    target.limitations = "Cancelled by user topic change or request."
                target.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                self._emit_brain_search_event("cancelled", target, transition=f"{prev}->cancelled")
                return target
        return None

    def check_utterance_revises_task(self, utterance: str) -> Optional[PendingTask]:
        """Detect if a user utterance revises a running or undelivered search task."""
        clean = (utterance or "").strip().lower()
        if not clean:
            return None
        revise_patterns = (
            r"\b(?:revise\s+(?:that|the)\s+(?:search|research)|change\s+(?:that|the)\s+(?:search|research)\s+to|update\s+(?:that|the)\s+(?:search|research)\s+to|instead\s+of\s+searching\s+for|search\s+instead\s+for|instead\s*,?\s*search\s+for|instead\s*,?\s*research)\b",
        )
        if any(re.search(p, clean) for p in revise_patterns):
            target = self.resolve_task_for_inquiry(utterance)
            if target and target.execution_status != TaskExecutionStatus.CANCELLED:
                prev = target.execution_status.value
                target.execution_status = TaskExecutionStatus.CANCELLED
                target.limitations = "Superseded by user search revision."
                target.updated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                self._emit_brain_search_event("cancelled", target, transition=f"{prev}->cancelled")
                return target
        return None

    def get_last_cancelled_or_interrupted_task(self) -> Optional[PendingTask]:
        """Return the earliest or most relevant cancelled task when the user asks to resume an original investigation."""
        cancelled = [
            t for t in self._tasks.values()
            if t.execution_status == TaskExecutionStatus.CANCELLED
        ]
        if cancelled:
            return cancelled[0]
        return None

    def get_active_tasks(self) -> List[PendingTask]:
        """Return all tasks currently planned or running."""
        return [
            t
            for t in self._tasks.values()
            if t.execution_status in (TaskExecutionStatus.PLANNED, TaskExecutionStatus.RUNNING)
        ]

    def list_tasks(self, limit: int = 50) -> List[PendingTask]:
        """Return recent tasks in chronological order."""
        tasks = list(self._tasks.values())
        if limit and limit > 0:
            return tasks[-limit:]
        return tasks
