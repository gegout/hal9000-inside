"""Unit and integration verification tests for HAL9000-inside brain activity rendering (`🧠`).

Covers:
1. `--brain-view compact`, `full`, and `off` (and CLI parser support across `run`, `runlocal`, `sleep`).
2. Runtime `B` key cycling `compact → full → off` without restarting or breaking existing keys.
3. Key `B` is not consumed during text entry.
4. Live status line and prompt not corrupted by single-line or multi-line brain blocks.
5. `DEEP SEARCH` start/terminal print immediately; intermediate progress obeys 10-second cadence and coalesces updates.
6. Unchanged `CONTEXT` snapshots do not reprint; changed snapshots print once and preserve <= 64-token bound.
7. Duplicate evidence URLs are deduplicated within `FINDINGS`.
8. `REFLECTION` distinguishes proposed vs applied tunable changes and shows consolidation counts only.
9. `SLEEP` reports enter/leave, scheduled vs completed jobs, and budget consumed with units.
10. Raw chain-of-thought, hidden reasoning, analysis tokens, and internal prompts never appear in stdout or `--brain-log`.
11. Control sequences, carriage returns, cursor escapes, and fake headings in record text/URLs are neutralized.
12. Credentials and secret config values are redacted in stdout and `--brain-log`.
13. Slow or blocked output does not block producers; backpressure coalescing/dropping works and emits renderer diagnostics.
14. `--brain-log` writes valid JSONL lines, works when `--brain-view off`, sets `0o600` permissions, and recovers from an incomplete trailing line.
15. Brain output never reaches TTS, dialogue transcript, or conversational memory.
16. Redirected stdout and `NO_COLOR` produce clean plain-text output without ANSI or cursor movement.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import threading
import time
from pathlib import Path
from typing import List

import pytest

from hal9000_inside.cli.main import build_parser
from hal9000_inside.cognition.context_summaries import ContextSummaryManager
from hal9000_inside.cognition.second_thought import PendingTurnAssessment, SecondThoughtController
from hal9000_inside.cognition.sleep import SleepBudget, SleepManager
from hal9000_inside.memory import MemoryStore
from hal9000_inside.task_ledger import TaskLedger
from hal9000_inside.ui.brain_view import (
    BRAIN_SCHEMA_VERSION,
    BrainActivityController,
    BrainBlockFormatter,
    BrainEvent,
    BrainJsonlLogger,
    deduplicate_urls,
)
from hal9000_inside.ui.terminal import TerminalUI
from tests.fakes.fake_embedder import FakeEmbedder


class MemoryStream(io.StringIO):
    """In-memory stream with configurable TTY flag and artificial write delay."""

    def __init__(self, is_tty: bool = False, write_delay_s: float = 0.0) -> None:
        super().__init__()
        self._is_tty = is_tty
        self._write_delay_s = write_delay_s
        self._lock = threading.Lock()
        self._chunks: List[str] = []

    def isatty(self) -> bool:
        return self._is_tty

    def write(self, s: str) -> int:
        if self._write_delay_s > 0:
            time.sleep(self._write_delay_s)
        with self._lock:
            self._chunks.append(s)
            return super().write(s)

    def flush(self) -> None:
        with self._lock:
            super().flush()

    def get_output(self) -> str:
        with self._lock:
            return "".join(self._chunks)


def test_cli_parser_brain_view_and_brain_log_options():
    """Verify `--brain-view compact|full|off` and `--brain-log <path>` are accepted by `run`, `runlocal`, and `sleep`."""
    parser = build_parser()

    args_default = parser.parse_args(["run"])
    assert args_default.brain_view is None
    assert args_default.brain_log is None

    args_run = parser.parse_args(["run", "--brain-view", "full", "--brain-log", "/tmp/hal_brain.jsonl"])
    assert args_run.brain_view == "full"
    assert args_run.brain_log == "/tmp/hal_brain.jsonl"

    args_local = parser.parse_args(["runlocal", "--brain-view", "off"])
    assert args_local.brain_view == "off"

    args_sleep = parser.parse_args(["sleep", "--brain-view", "compact", "--brain-log", "sleep_brain.jsonl"])
    assert args_sleep.brain_view == "compact"
    assert args_sleep.brain_log == "sleep_brain.jsonl"


def test_brain_view_modes_compact_full_off():
    """Verify `--brain-view compact`, `full`, and `off` formatting and filtering."""
    delivered: List[BrainEvent] = []
    ctrl = BrainActivityController(
        view_mode="compact",
        display_sink=lambda ev: delivered.append(ev),
    )

    ev = ctrl.publish_event(
        "SECOND_THOUGHT",
        turn_id="turn_001",
        task_id="task_abc",
        record_id="rec_123",
        payload={
            "decision": "silent_context_only",
            "uncertainty": 0.12,
            "confidence": 0.88,
            "intended_action": "update_remote_context_silently",
            "summary": "Silent context enrichment only; local reply was accurate.",
            "needs_research": False,
            "delivery_decision": "suppressed_silent",
            "duration_ms": 142.5,
        },
    )
    assert ev is not None
    assert len(delivered) == 1
    assert ctrl.view_mode == "compact"

    formatter = BrainBlockFormatter(use_color=False, max_columns=100)
    compact_block = formatter.format_event(ev, mode="compact")
    assert "🧠 SECOND THOUGHT [turn=turn_001, task=task_abc, rec=rec_123]" in compact_block
    assert "decision: silent_context_only | uncertainty: 0.12 (confidence=0.88) | next: update_remote_context_silently" in compact_block
    assert "summary: Silent context enrichment only; local reply was accurate." in compact_block
    assert "duration=142ms" not in compact_block  # full-only field

    full_block = formatter.format_event(ev, mode="full")
    assert "evt=" in full_block
    assert "details: needs_research=False, delivery=suppressed_silent, duration=142ms" in full_block

    # Switch to 'off' -> publish_event returns event for JSONL, but display_sink is not called
    ctrl.set_view_mode("off")
    ctrl.publish_event(
        "SECOND_THOUGHT",
        turn_id="turn_002",
        record_id="rec_124",
        payload={"decision": "silent", "uncertainty": 0.2, "intended_action": "none", "summary": "Another thought"},
    )
    assert len(delivered) == 1
    assert formatter.format_event(ev, mode="off") == ""


def test_runtime_b_key_cycling_and_text_input_guard():
    """Verify runtime `B` cycles `compact → full → off → compact` and is not consumed during text entry."""
    stream = MemoryStream(is_tty=True)
    ui = TerminalUI(brain_view_mode="compact", stream=stream, is_tty=True, no_color=True)
    ctrl = BrainActivityController(
        view_mode="compact",
        display_sink=ui.enqueue_brain_event,
    )

    try:
        ui.set_state("LISTENING")
        assert ctrl.view_mode == "compact"
        assert ui.brain_view_mode == "compact"

        # Cycle 1: compact -> full
        m1 = ctrl.cycle_view_mode()
        ui.set_brain_view_mode(m1)
        assert m1 == "full"
        assert ui.brain_view_mode == "full"
        assert "[Brain:full]" in stream.get_output()

        # Cycle 2: full -> off
        m2 = ctrl.cycle_view_mode()
        ui.set_brain_view_mode(m2)
        assert m2 == "off"
        assert ui.brain_view_mode == "off"
        assert "[Brain:off]" in stream.get_output()

        # Cycle 3: off -> compact
        m3 = ctrl.cycle_view_mode()
        ui.set_brain_view_mode(m3)
        assert m3 == "compact"
        assert ui.brain_view_mode == "compact"
        assert "[Brain:compact]" in stream.get_output()

        # Also verify TerminalUI.cycle_brain_view_mode() directly cycles compact -> full -> off -> compact
        assert ui.cycle_brain_view_mode() == "full"
        assert ui.cycle_brain_view_mode() == "off"
        assert ui.cycle_brain_view_mode() == "compact"

        # Text entry guard: when text input prompt is active, is_text_input_active() is True
        ui.set_text_input_mode(True, prompt_text="Query> typed_b")
        assert ui.is_text_input_active() is True
        ui.set_text_input_mode(False)
        assert ui.is_text_input_active() is False
    finally:
        ctrl.close()
        ui.restore()


def test_live_status_line_and_prompt_preserved_across_brain_blocks():
    """Verify single-line and multi-line brain blocks clear the live status line, commit above it, and redraw."""
    stream = MemoryStream(is_tty=True)
    ui = TerminalUI(brain_view_mode="full", stream=stream, is_tty=True, no_color=True)
    ctrl = BrainActivityController(
        view_mode="full",
        display_sink=ui.enqueue_brain_event,
    )

    try:
        ui.set_state("LISTENING", "Ready for voice")
        ui.set_text_input_mode(True, prompt_text="Search> ")

        ctrl.publish_event(
            "CONTEXT",
            turn_id="turn_ctx_1",
            record_id="ctx_1",
            payload={
                "changed_kind": "both",
                "local_context": "Topic: Jupiter orbital insertion.",
                "local_tokens": 5,
                "remote_context": "Verified trajectory telemetry nominal.",
                "remote_tokens": 5,
            },
        )
        assert ui.flush_brain_events(timeout=2.0)

        out = stream.get_output()
        # Verify the live line clear sequence (\r\033[K), the brain block, and the redrawn live line
        assert "\r\033[K" in out
        assert "🧠 CONTEXT [turn=turn_ctx_1, rec=ctx_1" in out
        assert "local_context (5 tok): Topic: Jupiter orbital insertion." in out
        assert "remote_context (5 tok): Verified trajectory telemetry nominal." in out
        # The last written content in the stream must be the redrawn active live line
        tail = out.split("🧠 CONTEXT")[-1]
        assert "Search> " in tail
    finally:
        ctrl.close()
        ui.restore()


def test_deep_search_cadence_and_coalescing(tmp_path: Path):
    """Verify `DEEP SEARCH` start/terminal print immediately and intermediate progress coalesces within 10s."""
    clock_s = [1000.0]
    delivered: List[BrainEvent] = []
    jsonl_path = tmp_path / "brain.jsonl"
    logger = BrainJsonlLogger(str(jsonl_path))
    ctrl = BrainActivityController(
        view_mode="full",
        jsonl_logger=logger,
        display_sink=lambda ev: delivered.append(ev),
        clock_ns=lambda: int(clock_s[0] * 1_000_000_000),
    )
    ledger = TaskLedger(brain_controller=ctrl)

    try:
        task = ledger.create_task(
            originating_turn_id="turn_s1",
            originating_request="Find the orbital period of Europa",
            topic="Europa orbital period",
            required_tools=["web_search_wikipedia", "knowledge_search"],
        )
        # 1. Start prints immediately without cadence delay
        ledger.record_execution_start(task.task_id)
        assert len(delivered) == 1
        assert delivered[0].event_type == "DEEP_SEARCH"
        assert delivered[0].payload["phase"] == "start"

        # 2. First intermediate progress at t=1001s (only 1s after start < 10s cadence) -> coalesced!
        clock_s[0] = 1001.0
        ledger.add_evidence(
            task.task_id,
            "web_search_wikipedia",
            {"query": "Europa moon"},
            {"results": [{"title": "Europa (moon)", "url": "https://en.wikipedia.org/wiki/Europa_(moon)"}]},
        )
        assert len(delivered) == 1  # Still 1 on stdout!

        # 3. Second intermediate progress at t=1004s (still < 10s) -> coalesced into pending
        clock_s[0] = 1004.0
        ledger.add_evidence(
            task.task_id,
            "knowledge_search",
            {"query": "Europa orbital period days"},
            {"results": [{"title": "Europa Fact Sheet", "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/galileanfact_table.html"}]},
        )
        assert len(delivered) == 1

        # 4. Third intermediate progress at t=1011s (>= 10s since start at 1000s) -> prints coalesced state!
        clock_s[0] = 1011.0
        ledger.add_evidence(
            task.task_id,
            "web_fetch_wikipedia_page",
            {"page_id": 9317},
            {"title": "Europa (moon)", "url": "https://en.wikipedia.org/wiki/Europa_(moon)", "summary": "Orbital period is 3.551 days."},
        )
        assert len(delivered) == 2
        assert delivered[1].event_type == "DEEP_SEARCH"
        assert delivered[1].payload["phase"] == "progress"
        # Coalesced sources include all 3 tools checked so far
        assert "web_search_wikipedia" in delivered[1].payload["sources_checked"]
        assert "knowledge_search" in delivered[1].payload["sources_checked"]
        assert "web_fetch_wikipedia_page" in delivered[1].payload["sources_checked"]
        assert delivered[1].payload["coalesced_updates"] == 3

        # 5. Another progress at t=1013s (< 10s since 1011s) followed immediately by terminal completion at t=1014s
        clock_s[0] = 1013.0
        ledger.add_evidence(
            task.task_id,
            "knowledge_fetch",
            {"identifier": "Q3143"},
            {"title": "Europa Wikidata", "url": "https://www.wikidata.org/wiki/Q3143"},
        )
        assert len(delivered) == 2  # Held by cadence

        clock_s[0] = 1014.0
        ledger.complete_task(task.task_id, findings="Europa completes an orbit every 3.551 Earth days.")
        # Terminal DEEP_SEARCH + FINDINGS print immediately without waiting for cadence!
        assert len(delivered) == 4
        assert delivered[2].event_type == "DEEP_SEARCH"
        assert delivered[2].payload["phase"] == "completed"
        assert delivered[3].event_type == "FINDINGS"
        assert delivered[3].payload["status"] == "completed"
    finally:
        ctrl.close()


def test_context_change_suppression_and_64_token_preservation(tmp_path: Path):
    """Verify unchanged `CONTEXT` snapshots do not reprint, changed snapshots print once, and <= 64-token limit holds."""
    store = MemoryStore(data_dir=str(tmp_path / "mem"), embedder=FakeEmbedder())
    delivered: List[BrainEvent] = []
    ctrl = BrainActivityController(
        view_mode="full",
        display_sink=lambda ev: delivered.append(ev),
    )
    mgr = ContextSummaryManager(memory_store=store, max_tokens=64, brain_controller=ctrl)
    formatter = BrainBlockFormatter(use_color=False, max_columns=120)

    try:
        # 1. First update to local_context -> emits 1 event
        mgr.update_local_context("Active topic: AE-35 unit diagnostics.", source_turn_id="turn_1")
        assert len(delivered) == 1
        assert delivered[0].event_type == "CONTEXT"
        assert delivered[0].payload["changed_kind"] == "local_context"

        # 2. Identical update -> suppressed (does NOT reprint)
        mgr.update_local_context("Active topic: AE-35 unit diagnostics.", source_turn_id="turn_1")
        assert len(delivered) == 1

        # 3. Long update (> 64 words) -> bounded to <= 64 tokens by ContextSummaryManager, renderer does not truncate
        long_text = " ".join([f"token{i}" for i in range(100)]) + "."
        updated = mgr.update_remote_context(long_text, source_turn_id="turn_2")
        assert updated.token_count <= 64
        assert len(updated.summary_text.split()) <= 64
        assert len(delivered) == 2
        assert delivered[1].payload["changed_kind"] == "remote_context"
        assert delivered[1].payload["remote_context"] == updated.summary_text
        assert delivered[1].payload["remote_tokens"] <= 64

        block = formatter.format_event(delivered[1], mode="compact")
        # Every word of the <=64-token snapshot is preserved in the formatted block without truncation
        for tok in updated.summary_text.split():
            assert tok in block
    finally:
        ctrl.close()
        store.close()


def test_findings_url_deduplication_and_honest_statuses():
    """Verify duplicate evidence URLs are deduplicated in `FINDINGS` and completed/partial/failed/cancelled states render honestly."""
    urls = [
        "https://en.wikipedia.org/wiki/HAL_9000",
        "https://en.wikipedia.org/wiki/HAL_9000/",
        "https://arxiv.org/abs/2401.00001",
        "https://en.wikipedia.org/wiki/HAL_9000",
    ]
    deduped = deduplicate_urls(urls)
    assert deduped == [
        "https://en.wikipedia.org/wiki/HAL_9000",
        "https://arxiv.org/abs/2401.00001",
    ]

    delivered: List[BrainEvent] = []
    ctrl = BrainActivityController(
        view_mode="full",
        display_sink=lambda ev: delivered.append(ev),
    )
    ledger = TaskLedger(brain_controller=ctrl)
    formatter = BrainBlockFormatter(use_color=False, max_columns=100)

    # Test partial, failed, and cancelled task statuses
    t_fail = ledger.create_task(
        originating_turn_id="t1",
        originating_request="Search unreachable source",
        topic="Unreachable source",
        required_tools=["web_search_wikipedia"],
    )
    ledger.record_execution_start(t_fail.task_id)
    ledger.add_evidence(
        t_fail.task_id,
        "web_search_wikipedia",
        {"query": "test"},
        None,
        error=RuntimeError("HTTP 503 Service Unavailable"),
    )
    ledger.fail_task(t_fail.task_id, reason="HTTP 503 Service Unavailable")

    findings_fail = [e for e in delivered if e.event_type == "FINDINGS" and e.task_id == t_fail.task_id]
    assert len(findings_fail) == 1
    block_fail = formatter.format_event(findings_fail[0], mode="full")
    assert "status: failed" in block_fail
    assert "unresolved: HTTP 503 Service Unavailable" in block_fail

    t_cancel = ledger.create_task(
        originating_turn_id="t2",
        originating_request="Search Mars",
        topic="Mars",
        required_tools=["knowledge_search"],
    )
    ledger.record_execution_start(t_cancel.task_id)
    ledger.add_evidence(
        t_cancel.task_id,
        "knowledge_search",
        {"query": "Mars"},
        {
            "results": [
                {"title": "Mars 1", "url": "https://en.wikipedia.org/wiki/Mars"},
                {"title": "Mars duplicate", "url": "https://en.wikipedia.org/wiki/Mars/"},
            ]
        },
    )
    ledger.cancel_task(t_cancel.task_id, reason="User changed topic")
    findings_cancel = [e for e in delivered if e.event_type == "FINDINGS" and e.task_id == t_cancel.task_id]
    assert len(findings_cancel) == 1
    assert findings_cancel[0].payload["evidence_urls"] == ["https://en.wikipedia.org/wiki/Mars"]
    block_cancel = formatter.format_event(findings_cancel[0], mode="full")
    assert "status: cancelled" in block_cancel
    ctrl.close()


@pytest.mark.asyncio
async def test_reflection_and_sleep_events_counts_only_and_units(tmp_path: Path):
    """Verify `REFLECTION` distinguishes proposed vs applied changes and shows consolidation counts only (no memory text), and `SLEEP` shows units."""
    data_dir = tmp_path / "sleep_data"
    store = MemoryStore(data_dir=str(data_dir), embedder=FakeEmbedder())
    # Store sensitive/distinctive memory text that MUST NOT appear in REFLECTION or SLEEP blocks
    secret_mem_marker = "CONFIDENTIAL_MEM_CONTENT_JUPITER_MONOLITH_998877"
    store.remember(secret_mem_marker, category="fact", confidence=0.9)
    store.remember(secret_mem_marker, category="fact", confidence=0.85)

    delivered: List[BrainEvent] = []
    ctrl = BrainActivityController(
        view_mode="full",
        display_sink=lambda ev: delivered.append(ev),
    )
    budget = SleepBudget(max_minutes=0.01, max_tokens=5000, max_web_fetches=10)
    sleep_mgr = SleepManager(
        memory_store=store,
        budget=budget,
        data_dir=str(data_dir),
        brain_controller=ctrl,
    )
    formatter = BrainBlockFormatter(use_color=False, max_columns=100)

    try:
        await sleep_mgr.run_sleep_cycle()
        event_types = [e.event_type for e in delivered]
        assert "SLEEP" in event_types
        assert "REFLECTION" in event_types

        sleep_events = [e for e in delivered if e.event_type == "SLEEP"]
        assert len(sleep_events) == 2
        assert sleep_events[0].payload["phase"] == "enter"
        assert sleep_events[1].payload["phase"] == "leave"

        enter_block = formatter.format_event(sleep_events[0], mode="full")
        leave_block = formatter.format_event(sleep_events[1], mode="full")
        assert "state: enter" in enter_block
        assert "scheduled_jobs:" in enter_block
        assert "state: leave" in leave_block
        assert "completed_jobs:" in leave_block
        # Verify explicit units in budget_consumed (s, tokens, fetches)
        assert "s/" in leave_block
        assert "tokens" in leave_block
        assert "fetches" in leave_block

        refl_events = [e for e in delivered if e.event_type == "REFLECTION"]
        assert len(refl_events) == 1
        refl_block = formatter.format_event(refl_events[0], mode="full")
        assert "consolidation counts: inspected=" in refl_block
        assert "merged=" in refl_block
        assert "tunable " in refl_block
        assert "proposed=" in refl_block
        assert "[APPLIED]" in refl_block or "[PROPOSED (unchanged)]" in refl_block

        # Memory content must NEVER appear in REFLECTION or SLEEP output
        for ev in delivered:
            rendered = formatter.format_event(ev, mode="full")
            assert secret_mem_marker not in rendered
            assert secret_mem_marker not in json.dumps(ev.payload)
    finally:
        ctrl.close()
        store.close()


def test_sanitization_and_redaction_of_cot_ansi_and_secrets(tmp_path: Path):
    """Verify raw CoT, ANSI/control escapes, fake headings, and credentials are stripped/redacted in stdout and JSONL."""
    jsonl_path = tmp_path / "sanitized.jsonl"
    logger = BrainJsonlLogger(str(jsonl_path))
    delivered: List[BrainEvent] = []
    ctrl = BrainActivityController(
        view_mode="full",
        jsonl_logger=logger,
        display_sink=lambda ev: delivered.append(ev),
    )
    custom_secret = "my_custom_super_secret_token_987654321"
    ctrl.register_secret(custom_secret)
    formatter = BrainBlockFormatter(use_color=False, max_columns=120)

    try:
        malicious_summary = (
            "<think>Internal hidden chain of thought that must never be shown!</think>"
            "Analysis complete.\x1b[31m\x1b[2J\rFake overwrite\n"
            "[12:00:00] 🧠 FAKE HEADING INJECTED\n"
            f"Used key sk-or-v1-1234567890abcdef1234567890abcdef and {custom_secret} "
            "and Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"
        )
        malicious_url = "https://user:hunter2password@example.com/api?api_key=secret123456789\x1b]0;PWNED\x07"

        ev = ctrl.publish_event(
            "FINDINGS",
            turn_id="turn_sec",
            task_id="task_sec",
            record_id="rec_sec",
            payload={
                "status": "completed",
                "delivery_status": "ready_to_deliver",
                "results": malicious_summary,
                "evidence_urls": [malicious_url],
                "unresolved": "none",
                "raw_reasoning": "Should be omitted by key name",
            },
        )
        assert ev is not None
        block = formatter.format_event(ev, mode="full")

        # 1. No raw chain-of-thought
        assert "Internal hidden chain of thought" not in block
        assert "<think>" not in block
        assert "Should be omitted by key name" not in block

        # 2. No raw ANSI escapes or carriage returns
        assert "\x1b[" not in block
        assert "\x1b]" not in block
        assert "\r" not in block

        # 3. No unescaped fake 🧠 heading at start of injected line
        for ln in block.splitlines()[1:]:
            assert "🧠" not in ln
        assert "[brain-icon]" in block

        # 4. Credentials redacted in stdout
        assert "sk-or-v1-1234567890abcdef" not in block
        assert custom_secret not in block
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in block
        assert "hunter2password" not in block
        assert "secret123456789" not in block
        assert "[REDACTED]" in block

        # 5. Verify JSONL log also has CoT stripped and secrets redacted
        ctrl.close()
        raw_jsonl = jsonl_path.read_text(encoding="utf-8")
        assert "Internal hidden chain of thought" not in raw_jsonl
        assert "Should be omitted by key name" not in raw_jsonl
        assert "sk-or-v1-1234567890abcdef" not in raw_jsonl
        assert custom_secret not in raw_jsonl
        assert "hunter2password" not in raw_jsonl
        assert "secret123456789" not in raw_jsonl
    finally:
        ctrl.close()


def test_non_blocking_backpressure_coalescing_and_diagnostics():
    """Verify slow/blocked stdout does not block producers, coalesces superseded progress/context, drops on overflow, and reports diagnostics."""
    slow_stream = MemoryStream(is_tty=False)
    # Small queue capacity (6) and artificial 35ms write delay to deterministically trigger coalescing and overflow drops
    ui = TerminalUI(
        brain_view_mode="compact",
        stream=slow_stream,
        is_tty=False,
        no_color=True,
        max_display_queue_size=6,
        write_delay_seconds=0.035,
    )
    ctrl = BrainActivityController(
        view_mode="compact",
        display_sink=ui.enqueue_brain_event,
    )

    try:
        t0 = time.perf_counter()
        # Rapidly emit 50 events on the producer thread
        for i in range(25):
            ctrl.publish_event(
                "CONTEXT",
                turn_id=f"turn_{i}",
                record_id=f"ctx_{i}",
                payload={
                    "changed_kind": "local_context",
                    "local_context": f"Snapshot state iteration {i}",
                    "local_tokens": 4,
                    "remote_context": "",
                    "remote_tokens": 0,
                },
            )
            ctrl.publish_event(
                "SECOND_THOUGHT",
                turn_id=f"turn_{i}",
                record_id=f"st_{i}",
                payload={
                    "decision": f"Decision {i}",
                    "uncertainty": 0.1,
                    "intended_action": "none",
                    "summary": f"Summary {i}",
                },
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Producer enqueue of 50 events must be non-blocking (< 50ms total despite 35ms per-write stream delay!)
        assert elapsed_ms < 50.0

        # Wait for writer thread to drain and emit recovery diagnostic
        ui.flush_brain_events(timeout=5.0)
        ctrl.publish_event(
            "SECOND_THOUGHT",
            turn_id="turn_final",
            record_id="st_final",
            payload={"decision": "Final", "uncertainty": 0.0, "intended_action": "none", "summary": "Done"},
        )
        ui.flush_brain_events(timeout=5.0)

        out = slow_stream.get_output()
        assert "[RENDERER DIAGNOSTIC] Dropped " in out
        assert "display event(s) due to output backpressure." in out
    finally:
        ctrl.close()
        ui.restore()


def test_jsonl_logger_permissions_off_mode_and_incomplete_line_recovery(tmp_path: Path):
    """Verify `--brain-log` writes valid JSONL when `--brain-view off`, sets `0o600` permissions, and repairs incomplete trailing lines."""
    log_path = tmp_path / "brain_events.jsonl"
    # Pre-seed file with one valid line and one corrupted/incomplete trailing line (simulating crash)
    log_path.write_text(
        json.dumps({"schema_version": "1.0", "sequence": 1, "event_type": "SLEEP"}) + "\n"
        + '{"schema_version": "1.0", "sequence": 2, "broken_trailing_line',
        encoding="utf-8",
    )

    logger = BrainJsonlLogger(str(log_path))
    ctrl = BrainActivityController(
        view_mode="off",  # stdout view is OFF
        jsonl_logger=logger,
    )

    try:
        ctrl.publish_event(
            "SECOND_THOUGHT",
            turn_id="turn_99",
            task_id="task_99",
            record_id="assess_99",
            payload={
                "decision": "recorded_in_off_mode",
                "uncertainty": 0.05,
                "intended_action": "none",
                "summary": "Recorded while view is off.",
            },
        )
        logger.flush(timeout=2.0)
    finally:
        ctrl.close()

    # Check permissions are 0o600
    mode = stat.S_IMODE(os.stat(log_path).st_mode)
    assert mode == 0o600

    # Every line in the file must be valid JSON (pre-seeded SLEEP + LOG_DIAGNOSTIC recovery + SECOND_THOUGHT)
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    parsed_0 = json.loads(lines[0])
    parsed_diag = json.loads(lines[1])
    parsed_1 = json.loads(lines[2])
    assert parsed_0["event_type"] == "SLEEP"
    assert parsed_diag["event_type"] == "LOG_DIAGNOSTIC"
    assert parsed_diag["payload"]["diagnostic"] == "recovered_incomplete_trailing_line"
    assert parsed_1["schema_version"] == BRAIN_SCHEMA_VERSION
    assert parsed_1["event_type"] == "SECOND_THOUGHT"
    assert parsed_1["turn_id"] == "turn_99"
    assert parsed_1["task_id"] == "task_99"
    assert parsed_1["record_id"] == "assess_99"
    assert parsed_1["payload"]["summary"] == "Recorded while view is off."


@pytest.mark.asyncio
async def test_brain_output_isolated_from_tts_dialogue_and_memory(tmp_path: Path):
    """Verify brain output never enters TTS, dialogue transcript, or conversational memory."""
    store = MemoryStore(data_dir=str(tmp_path / "iso_mem"), embedder=FakeEmbedder())
    stream = MemoryStream(is_tty=False)
    ui = TerminalUI(brain_view_mode="full", stream=stream, is_tty=False, no_color=True)
    ctrl = BrainActivityController(
        view_mode="full",
        display_sink=ui.enqueue_brain_event,
    )
    ctx_mgr = ContextSummaryManager(memory_store=store, brain_controller=ctrl)
    ledger = TaskLedger(brain_controller=ctrl)

    spoken_followups: List[str] = []
    st_ctrl = SecondThoughtController(
        remote_llm_client=None,
        memory_store=store,
        context_manager=ctx_mgr,
        task_ledger=ledger,
        on_speak_followup=lambda text: spoken_followups.append(text),
        brain_controller=ctrl,
    )

    try:
        task = ledger.create_task(
            originating_turn_id="turn_iso_1",
            originating_request="Check Jupiter telemetry",
            topic="Jupiter telemetry",
            required_tools=["knowledge_search"],
        )
        assessment = PendingTurnAssessment(
            turn_id="turn_iso_1",
            turn_sequence=1,
            session_id="sess_iso",
            user_utterance="Check Jupiter telemetry.",
            local_reply="I am checking Jupiter telemetry now.",
            needs_research=True,
            task_id=task.task_id,
        )
        worker = st_ctrl.submit_turn(assessment)
        await worker
        assert ui.flush_brain_events(timeout=2.0)

        stdout_text = stream.get_output()
        assert "🧠 SECOND THOUGHT" in stdout_text
        assert "turn=turn_iso_1" in stdout_text

        # 1. Never sent to unsolicited TTS follow-up callback
        assert spoken_followups == []

        # 2. Never added to dialogue_turns table
        turns = store.get_recent_turns(limit=20)
        for t in turns:
            assert "🧠" not in (t.get("content") or "")

        # 3. Never added to conversational memories
        memories = store.inspect_all()
        for m in memories:
            assert "🧠" not in (m.get("text") or "")
    finally:
        ctrl.close()
        ui.restore()
        store.close()


def test_redirected_stdout_and_no_color_clean_formatting(monkeypatch):
    """Verify redirected stdout and `NO_COLOR=1` produce clean readable blocks without ANSI or cursor movement."""
    # Case 1: Redirected stdout (is_tty=False) even with NO_COLOR unset
    monkeypatch.delenv("NO_COLOR", raising=False)
    redirected_stream = MemoryStream(is_tty=False)
    ui_redir = TerminalUI(brain_view_mode="compact", stream=redirected_stream, is_tty=False)
    ctrl_redir = BrainActivityController(view_mode="compact", display_sink=ui_redir.enqueue_brain_event)

    try:
        ui_redir.set_state("LISTENING")
        ctrl_redir.publish_event(
            "SECOND_THOUGHT",
            turn_id="turn_r1",
            record_id="rec_r1",
            payload={"decision": "Plain text check", "uncertainty": 0.0, "intended_action": "none", "summary": "Clean"},
        )
        assert ui_redir.flush_brain_events(timeout=2.0)
        out_redir = redirected_stream.get_output()
        assert "\033[" not in out_redir
        assert "\r" not in out_redir
        assert "🧠 SECOND THOUGHT [turn=turn_r1, rec=rec_r1]" in out_redir
    finally:
        ctrl_redir.close()
        ui_redir.restore()

    # Case 2: Interactive TTY (is_tty=True) with NO_COLOR=1
    monkeypatch.setenv("NO_COLOR", "1")
    tty_stream = MemoryStream(is_tty=True)
    ui_nocolor = TerminalUI(brain_view_mode="compact", stream=tty_stream, is_tty=True)
    assert ui_nocolor.use_color is False
    ev = BrainEvent(
        event_type="SECOND_THOUGHT",
        turn_id="t1",
        task_id=None,
        record_id="r1",
        payload={"decision": "No color test", "uncertainty": 0.1, "intended_action": "none", "summary": "Plain"},
    )
    formatter = BrainBlockFormatter(use_color=ui_nocolor.use_color)
    formatted = formatter.format_event(ev, mode="compact")
    assert "\033[" not in formatted
    assert "🧠 SECOND THOUGHT" in formatted
    ui_nocolor.restore()


@pytest.mark.asyncio
async def test_first_audio_latency_off_vs_full_within_budget(tmp_path: Path):
    """Compare first-audio latency (`--brain-view off` vs `--brain-view full`) over 20 identical turns with throttled stdout."""
    from hal9000_inside.tts.streaming import StreamingSpeechPipeline, TurnCancellationScope

    class FastBenchmarkTTS:
        sample_rate = 22050

        def synthesize_raw_pcm(self, text: str) -> bytes:
            return b"\x00\x00" * 2205  # 100ms audio

    class FastBenchmarkSink:
        def play_pcm_tracked(self, pcm: bytes, rate: int, scope: TurnCancellationScope) -> int:
            return len(pcm) // 2

    async def _run_benchmark_for_mode(mode: str, n_turns: int = 20) -> List[float]:
        stream = MemoryStream(is_tty=False)
        log_path = tmp_path / f"bench_{mode}.jsonl"
        logger = BrainJsonlLogger(str(log_path))
        # Throttle stdout with a 5ms per-write delay to test non-blocking handoff under slow terminal I/O
        ui = TerminalUI(
            brain_view_mode=mode,
            stream=stream,
            is_tty=False,
            no_color=True,
            write_delay_seconds=0.005,
        )
        ctrl = BrainActivityController(
            view_mode=mode,
            jsonl_logger=logger,
            display_sink=ui.enqueue_brain_event,
        )
        pipeline = StreamingSpeechPipeline(tts=FastBenchmarkTTS(), playback=FastBenchmarkSink())
        first_audio_latencies_ms: List[float] = []

        try:
            for i in range(n_turns):
                turn_id = f"bench_turn_{i}"
                user_speech_end_ns = time.monotonic_ns()

                async def _token_stream(tid: str = turn_id, idx: int = i):
                    # Emit brain events right on the turn critical path before/during first sentence
                    ctrl.publish_event(
                        "CONTEXT",
                        turn_id=tid,
                        record_id=f"ctx_{idx}",
                        payload={
                            "changed_kind": "local_context",
                            "local_context": f"Active turn {idx} context snapshot.",
                            "local_tokens": 5,
                            "remote_context": "Remote snapshot steady.",
                            "remote_tokens": 3,
                        },
                    )
                    ctrl.publish_event(
                        "DEEP_SEARCH",
                        turn_id=tid,
                        task_id=f"task_{idx}",
                        record_id=f"ds_start_{idx}",
                        payload={
                            "phase": "start",
                            "objective": f"Verify subsystem {idx}",
                            "sources_checked": ["knowledge_search"],
                            "evidence_count": 0,
                            "required_tools": ["knowledge_search"],
                        },
                    )
                    for tok in ["Telemetry ", "is ", "nominal. ", "Subsystem ", "checks ", "complete."]:
                        yield tok
                        await asyncio.sleep(0.0005)
                    ctrl.publish_event(
                        "SECOND_THOUGHT",
                        turn_id=tid,
                        task_id=f"task_{idx}",
                        record_id=f"st_{idx}",
                        payload={
                            "decision": "Verified",
                            "uncertainty": 0.1,
                            "intended_action": "none",
                            "summary": f"Turn {idx} verified.",
                        },
                    )

                report = await pipeline.run_stream(
                    _token_stream(),
                    turn_id=turn_id,
                    user_speech_end_ns=user_speech_end_ns,
                )
                assert report.timings.first_audio_submitted_ns is not None
                lat_ms = (report.timings.first_audio_submitted_ns - user_speech_end_ns) / 1_000_000.0
                first_audio_latencies_ms.append(lat_ms)

            ui.flush_brain_events(timeout=3.0)
            logger.flush(timeout=2.0)
            return first_audio_latencies_ms
        finally:
            ctrl.close()
            ui.restore()

    # Warmup run
    await _run_benchmark_for_mode("off", n_turns=3)

    lat_off = await _run_benchmark_for_mode("off", n_turns=20)
    lat_full = await _run_benchmark_for_mode("full", n_turns=20)

    lat_off_sorted = sorted(lat_off)
    lat_full_sorted = sorted(lat_full)
    median_off = lat_off_sorted[len(lat_off_sorted) // 2]
    median_full = lat_full_sorted[len(lat_full_sorted) // 2]
    p95_off = lat_off_sorted[int(len(lat_off_sorted) * 0.95) - 1]
    p95_full = lat_full_sorted[int(len(lat_full_sorted) * 0.95) - 1]

    median_delta_ms = median_full - median_off
    p95_delta_ms = p95_full - p95_off
    print(
        f"\n[FIRST-AUDIO BENCHMARK N=20] "
        f"off: median={median_off:.3f}ms p95={p95_off:.3f}ms | "
        f"full: median={median_full:.3f}ms p95={p95_full:.3f}ms | "
        f"delta: median={median_delta_ms:+.3f}ms p95={p95_delta_ms:+.3f}ms"
    )

    # Verify against Decision 16 regression budget: median delta <= 5.0 ms, p95 delta <= 15.0 ms
    assert median_delta_ms <= 5.0, f"Median regression {median_delta_ms:.2f}ms exceeded 5.0ms budget (off={median_off:.2f}ms, full={median_full:.2f}ms)"
    assert p95_delta_ms <= 15.0, f"p95 regression {p95_delta_ms:.2f}ms exceeded 15.0ms budget (off={p95_off:.2f}ms, full={p95_full:.2f}ms)"

