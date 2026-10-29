"""Comprehensive unit, integration, and acoustic corpus tests for HAL9000-inside
streaming speech, delivery state & cancellation, restrained second thoughts, and reliable barge-in.

Covers Section E items 1-15:
1. Sentence1 synthesized/submitted before Sentence2 finishes generating.
2. Abbreviations (Dr., Mr., e.g., i.e., U.S., v0.6), decimals (3.14), URLs, ellipses (...),
   clause splits (; — : ,), and chunk-boundary splits.
3. Reasoning tags (<think>...</think>, <reasoning>...</reasoning>), control tokens (/no_think, <|im_start|>),
   and metadata ([System State: ...], <remote_context>...</remote_context>) stripped before segmentation
   even when split across chunks.
4. Overlap of TTS(k+1) with playback(k), plus bounded-queue backpressure and underrun accounting.
5. Non-blocking persistence, context refresh, digests, and second thoughts after turn speech.
6. Retrieval deadline timeout falling back to valid context snapshots.
7. Mid-sentence barge-in: immediate playback abort, partial delivery state, confirmed played-sample offset,
   discarded queued segments, and no late utterance.
8. Follow-up turn using only delivered/partially delivered context and never assuming discarded speech was heard.
9. Silent storage of optional remote additions (USEFUL_ADDITION, NO_RESPONSE_NEEDED).
10. Spoken delivery of at most one material necessary correction after grace period, suppressed when user
    speaks again or context moves on.
11. Reliable delivery of owed research/answers, preserved across unrelated turns and resolved on user follow-up.
12. Explicit cancellation or cancelling topic change suppressing pending research speech.
13. Partial/failed research explaining actual coverage and failure cause.
14. Barge-in capability resolution (auto/on/off), doctor reporting, and profile invalidation when audio
    device/routing/rate fingerprint changes.
15. Pre-roll retention so initial syllables of interrupting user speech are preserved for transcription.
Plus:
- Labelled acoustic corpus using real HAL Piper voice output mixed with user speech, attenuation, delay,
  reverberation, and noise (negative echo-only cases + difficult positive interruption cases, plus evaluator
  failure check when recall is 0).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import AsyncIterator, List, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.audio.barge_in import (
    AcousticCorpusCase,
    BargeInCalibrationProfile,
    BargeInDetector,
    BargeInMode,
    BargeInValidationRecord,
    HostAecStatus,
    compute_audio_config_fingerprint,
    evaluate_barge_in_corpus,
    resolve_barge_in_capability,
    run_echo_calibration,
    run_guided_barge_in_validation,
    save_barge_in_profile,
)
from hal9000_inside.audio.manager import NullSink, resample_pcm
from hal9000_inside.cognition.context_summaries import ContextSummaryManager as BoundedContextManager
from hal9000_inside.cognition.second_thought import (
    PendingTurnAssessment,
    RemoteCallGate,
    SecondThoughtController,
    SecondThoughtDecision,
    SecondThoughtPayload,
)
from hal9000_inside.llm.client import LLMClient
from hal9000_inside.llm.prompts import build_local_smollm3_messages
from hal9000_inside.llm.turn_context import build_turn_context
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.task_ledger import TaskExecutionStatus, TaskLedger
from hal9000_inside.tts.hal_piper import HalPiperTTS
from hal9000_inside.tts.streaming import (
    BoundedAudioQueue,
    BoundedSegmentQueue,
    SegmentDeliveryState,
    SentenceClauseStreamSegmenter,
    SpeechSegmentRecord,
    StreamingSpeechPipeline,
    StreamingTokenSanitizer,
    SynthesizedSegmentAudio,
    TurnCancellationScope,
)
from tests.fakes import FakeEmbedder, FakeOpenAIServer, FakeSTT, FakeTTS


# ---------------------------------------------------------------------------
# E.1 — Sentence 1 synthesized/submitted before Sentence 2 finishes generating
# ---------------------------------------------------------------------------

def test_e1_sentence1_synthesized_and_submitted_before_sentence2_finishes():
    """Verify Sentence 1 is synthesized and submitted to playback BEFORE Sentence 2 finishes token generation."""
    events: List[tuple[str, int]] = []
    sent2_released = asyncio.Event()

    async def _slow_token_stream() -> AsyncIterator[str]:
        for tok in ["Telemetry ", "is ", "nominal. "]:
            yield tok
            await asyncio.sleep(0.005)
        events.append(("sentence1_tokens_emitted", time.monotonic_ns()))
        # Hold Sentence 2 until Sentence 1 has been synthesized and started playing
        try:
            await asyncio.wait_for(sent2_released.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            pass
        for tok in ["All ", "mission ", "subsystems ", "are ", "operational."]:
            yield tok
            await asyncio.sleep(0.005)
        events.append(("sentence2_tokens_finished", time.monotonic_ns()))

    class TrackingTTS:
        sample_rate = 22050

        def synthesize_raw_pcm(self, text: str) -> bytes:
            events.append((f"tts:{text}", time.monotonic_ns()))
            return b"\x00\x00" * 2205  # 100ms

    class TrackingSink:
        def play_pcm_tracked(self, pcm: bytes, rate: int, scope: TurnCancellationScope) -> int:
            events.append(("play_start", time.monotonic_ns()))
            sent2_released.set()
            return len(pcm) // 2

    async def _run():
        pipeline = StreamingSpeechPipeline(tts=TrackingTTS(), playback=TrackingSink())
        report = await pipeline.run_stream(_slow_token_stream(), turn_id="t_e1")
        assert report.delivery_status == "completed"
        assert len(report.segments) == 2
        assert report.segments[0].text == "Telemetry is nominal."
        assert report.segments[1].text == "All mission subsystems are operational."

        names = [e[0] for e in events]
        idx_tts1 = names.index("tts:Telemetry is nominal.")
        idx_play1 = names.index("play_start")
        idx_s2_fin = names.index("sentence2_tokens_finished")
        assert idx_tts1 < idx_s2_fin
        assert idx_play1 < idx_s2_fin
        assert report.timings.first_audio_submitted_ns is not None
        assert report.timings.generation_complete_ns is not None
        assert report.timings.first_audio_submitted_ns < report.timings.generation_complete_ns

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# E.2 — Abbreviations, decimals, URLs, ellipses, clause splits, chunk splits
# ---------------------------------------------------------------------------

def test_e2_segmenter_abbreviations_decimals_urls_ellipses_clauses_and_chunk_splits():
    """Verify SentenceClauseStreamSegmenter handles abbreviations, decimals, URLs, ellipses,
    long-sentence clause boundaries, and punctuation split across chunks."""
    seg = SentenceClauseStreamSegmenter(clause_min_words=10, clause_min_chars=60, clause_lookahead_words=2)

    # 1. Abbreviations, decimals, URLs, and ellipses split across chunks
    chunks = [
        "Dr", ". ", "Chandra ", "and ", "Mr", ". ", "Bowman ", "checked ", "v0", ".", "6", ".1 ",
        "at ", "3", ".", "14 ", "GHz ", "(e", ".", "g", "., ", "in ", "the ", "U", ".", "S", ".) ",
        "via ", "https://hal9000", ".", "space/telemetry", ".", "json ", "wait", ".", ".", ". ",
        "still ", "checking. ",
        "Second ", "sentence ", "arrived!"
    ]
    emitted: List[str] = []
    for c in chunks:
        emitted.extend(seg.push(c))
    emitted.extend(seg.finish())

    assert len(emitted) == 2
    assert "Dr. Chandra and Mr. Bowman checked v0.6.1 at 3.14 GHz" in emitted[0]
    assert "https://hal9000.space/telemetry.json" in emitted[0]
    assert emitted[1] == "Second sentence arrived!"

    # 2. Safe clause splitting on long sentence without terminal period until end
    seg2 = SentenceClauseStreamSegmenter(clause_min_words=8, clause_min_chars=50, clause_lookahead_words=2)
    long_text = (
        "Primary attitude control thrusters are holding steady orientation across all three axes; "
        "meanwhile the secondary communication array continues tracking Earth telemetry without drift."
    )
    out_clauses: List[str] = []
    # Stream 4 chars at a time
    for i in range(0, len(long_text), 4):
        out_clauses.extend(seg2.push(long_text[i : i + 4]))
    out_clauses.extend(seg2.finish())
    assert len(out_clauses) >= 2
    assert out_clauses[0].endswith(";")
    assert "meanwhile the secondary communication array" in out_clauses[1]


# ---------------------------------------------------------------------------
# E.3 — Reasoning tags, control tokens, and metadata stripped before segmentation
# ---------------------------------------------------------------------------

def test_e3_pre_segmentation_sanitizer_strips_split_reasoning_and_control_tokens():
    """Verify <think>, <reasoning>, /no_think, <|im_start|>, <remote_context>, and [System State: ...]
    are stripped BEFORE segmentation even when split across tiny chunks, while normal 'thinking' words remain."""
    seg = SentenceClauseStreamSegmenter()
    raw_chunks = [
        "/no_", "think\n",
        "<|im_", "start|>assistant\n",
        "<thi", "nk>Internal ", "chain ", "of ", "thought. ", "Never ", "speak ", "this!</th", "ink>",
        "[System ", "State: ", "mood=nominal, ", "latency=12ms] ",
        "<remote_con", "text>Hidden ", "background ", "context.</remote_con", "text>",
        "I ", "was ", "thinking ", "about ", "the ", "AE-35 ", "unit. ",
        "<reason", "ing>Secret ", "step ", "two.</reason", "ing>",
        "Everything ", "is ", "nominal", "<|im_", "end|>",
    ]
    out: List[str] = []
    for ch in raw_chunks:
        out.extend(seg.push(ch))
    out.extend(seg.finish())

    combined = " ".join(out)
    assert seg.had_reasoning_tags is True
    assert "Internal chain" not in combined
    assert "Secret step" not in combined
    assert "System State" not in combined
    assert "Hidden background" not in combined
    assert "/no_think" not in combined
    assert "im_start" not in combined
    assert out == [
        "I was thinking about the AE-35 unit.",
        "Everything is nominal.",
    ]


# ---------------------------------------------------------------------------
# E.4 — Overlap of TTS(k+1) with playback(k), bounded-queue backpressure & underruns
# ---------------------------------------------------------------------------

def test_e4_tts_overlap_with_playback_and_bounded_queue_backpressure():
    """Verify sentence k+1 is synthesized while sentence k is playing, and bounded queues apply backpressure without losing or reordering speech."""
    timeline: List[tuple[str, float]] = []
    t0 = time.perf_counter()

    class OverlapTTS:
        sample_rate = 22050

        def synthesize_raw_pcm(self, text: str) -> bytes:
            timeline.append((f"synth_start:{text}", time.perf_counter() - t0))
            time.sleep(0.03)
            timeline.append((f"synth_end:{text}", time.perf_counter() - t0))
            return b"\x00\x00" * int(22050 * 0.12)

    class OverlapSink:
        def play_pcm_tracked(self, pcm: bytes, rate: int, scope: TurnCancellationScope) -> int:
            idx = len([e for e in timeline if e[0].startswith("play_start:")])
            timeline.append((f"play_start:{idx}", time.perf_counter() - t0))
            time.sleep(0.12)
            timeline.append((f"play_end:{idx}", time.perf_counter() - t0))
            return len(pcm) // 2

    async def _run():
        pipeline = StreamingSpeechPipeline(
            tts=OverlapTTS(),
            playback=OverlapSink(),
            max_segments=2,
            max_segment_chars=120,
            max_audio_chunks=2,
            max_audio_duration_s=0.30,
        )
        text = "Sentence one is first. Sentence two is second. Sentence three is third. Sentence four is fourth."
        report = await pipeline.run_stream([text], turn_id="t_e4")

        assert report.delivery_status == "completed"
        assert [s.text for s in report.segments] == [
            "Sentence one is first.",
            "Sentence two is second.",
            "Sentence three is third.",
            "Sentence four is fourth.",
        ]
        # Verify synth_start of Sentence two occurred before play_end of Sentence one (index 0)
        events_dict = dict(timeline)
        assert events_dict["synth_start:Sentence two is second."] < events_dict["play_end:0"]
        assert len(report.timings.inter_sentence_gaps_ms) == 3

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# E.5 & E.6 — Non-blocking post-turn persistence & bounded retrieval deadline
# ---------------------------------------------------------------------------

def test_e5_e6_retrieval_deadline_fallback_and_nonblocking_persistence():
    """Verify slow semantic retrieval times out at retrieval_deadline_ms using valid context snapshots,
    and first audio is not blocked by post-turn persistence or remote reflection."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = MemoryStore(data_dir=temp_dir, embedder=FakeEmbedder())
        # Inject a slow search that takes 600ms while deadline is 60ms
        orig_search = store.search

        def _slow_search(*args, **kwargs):
            time.sleep(0.6)
            return orig_search(*args, **kwargs)

        store.search = _slow_search  # type: ignore[method-assign]

        fake_local = FakeOpenAIServer()
        fake_local.enqueue_response("Local context snapshot answer is ready immediately.")
        local_client = LLMClient(
            base_url="http://127.0.0.1:8366/v1",
            model="SmolLM3-3B",
            api_key="local",
            transport=fake_local.get_transport(),
        )
        fake_tts = FakeTTS()
        assistant = Hal9000Assistant(
            local_only=True,
            memory=store,
            llm=local_client,
            adapter=FakeSTT(script=["Tell me the status of the propulsion bay."]),
            tts=fake_tts,
            audio_sink=NullSink(),
            retrieval_deadline_ms=60,
        )
        assistant.context_manager.update_remote_context("Propulsion bay pressure is nominal at 101 kPa.", source_turn_id="t0")

        async def _run():
            t_start = time.perf_counter()
            await assistant._handle_turn(b"\x01\x00" * 8000)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            # Must complete well under the 600ms slow search sleep because deadline is 60ms
            assert elapsed_ms < 450.0
            assert assistant.last_turn_delivery_report is not None
            assert assistant.last_turn_delivery_report.delivery_status == "completed"

        asyncio.run(_run())
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# E.7 & E.8 — Mid-sentence barge-in, partial delivery state, and context isolation
# ---------------------------------------------------------------------------

def test_e7_e8_mid_sentence_barge_in_partial_delivery_and_followup_context():
    """Verify mid-sentence interruption aborts playback immediately, marks sentence 1 completed,
    sentence 2 interrupted with confirmed played_samples and inexact_alignment=True, sentence 3 discarded,
    and the next turn's prompt context includes ONLY what was heard and NEVER the discarded sentence."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = MemoryStore(data_dir=temp_dir, embedder=FakeEmbedder())
        pipeline_tts = FakeTTS(sample_rate=22050)

        class InterruptingSink:
            def __init__(self):
                self.aborted = False
                self.segments_seen = 0

            def abort(self):
                self.aborted = True

            def play_pcm_tracked(self, pcm: bytes, rate: int, scope: TurnCancellationScope) -> int:
                self.segments_seen += 1
                total = len(pcm) // 2
                if self.segments_seen == 1:
                    return total  # Sentence 1 completes fully
                if self.segments_seen == 2:
                    # User interrupts halfway through Sentence 2
                    scope.cancel("user_barge_in")
                    return total // 2
                return 0

        sink = InterruptingSink()
        pipeline = StreamingSpeechPipeline(tts=pipeline_tts, playback=sink)

        async def _run():
            chunks = [
                "First sentence was completely spoken to the user. ",
                "Second sentence was interrupted right in the middle of speaking its words. ",
                "Third secret sentence about hidden orbital coordinates was never spoken at all.",
            ]
            report = await pipeline.run_stream(chunks, turn_id="turn_int_1")

            assert report.interrupted is True
            assert report.delivery_status == "partially_delivered"
            assert len(report.segments) == 3

            s0, s1, s2 = report.segments
            assert s0.state == SegmentDeliveryState.COMPLETED
            assert s0.played_samples == s0.total_samples

            assert s1.state == SegmentDeliveryState.INTERRUPTED
            assert 0 < s1.played_samples < s1.total_samples
            assert s1.inexact_alignment is True
            assert s1.delivered_text.endswith("...")

            assert s2.state == SegmentDeliveryState.DISCARDED
            assert s2.played_samples == 0
            assert s2.delivered_text == ""
            assert "hidden orbital coordinates" not in report.delivered_text
            assert "hidden orbital coordinates" not in report.delivered_Or_partial_text_for_context()

            # Persist turn to MemoryStore and verify follow-up prompt construction
            store.record_turn("user", "Give me the full report.", session_id="ep1", turn_id="u1")
            store.record_turn(
                "assistant",
                report.delivered_Or_partial_text_for_context(),
                session_id="ep1",
                turn_id=report.turn_id,
                generated_text=report.generated_full_text,
                delivered_text=report.delivered_text,
                delivery_status=report.delivery_status,
                interrupted_at_sample=report.interrupted_at_sample,
                audio_sample_rate=report.audio_sample_rate,
                segments=[s.to_dict() for s in report.segments],
            )

            recent = store.get_recent_turns(limit=4, session_id="ep1")
            msgs = build_local_smollm3_messages(
                user_utterance="What were you saying before I interrupted?",
                recent_turns=recent,
            )
            serialized_prompt = json.dumps(msgs)
            assert "First sentence was completely spoken" in serialized_prompt
            assert "[interrupted by user]" in serialized_prompt
            assert "hidden orbital coordinates" not in serialized_prompt

        asyncio.run(_run())
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# E.9, E.10, E.11, E.12, E.13 — Second-thought policy & Pending research ledger
# ---------------------------------------------------------------------------

def test_e9_optional_additions_silent_by_default():
    """Verify USEFUL_ADDITION and NO_RESPONSE_NEEDED update remote_context and memory silently without speaking."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = MemoryStore(data_dir=temp_dir, embedder=FakeEmbedder())
        ctx_mgr = BoundedContextManager(store)
        ledger = TaskLedger(store)
        spoken_calls: List[str] = []

        fake_remote = FakeOpenAIServer()
        fake_remote.enqueue_response(
            json.dumps(
                {
                    "decision": "USEFUL_ADDITION",
                    "remote_context_summary": "User prefers concise telemetry summaries.",
                    "spoken_followup": "By the way, here is an extra optional thought you did not ask for.",
                    "facts_to_remember": [
                        {"text": "User prefers concise telemetry summaries.", "category": "preference", "confidence": 0.9, "salience": 0.8}
                    ],
                }
            )
        )
        remote_client = LLMClient(api_key="sk-test", transport=fake_remote.get_transport())

        ctrl = SecondThoughtController(
            remote_llm=remote_client,
            memory_store=store,
            context_manager=ctx_mgr,
            task_ledger=ledger,
            gate=RemoteCallGate(min_interval_seconds=0.01),
            on_speak_followup=lambda text, tid: spoken_calls.append(text),
            silence_grace_seconds=0.01,
        )

        async def _run():
            task = ctrl.submit_turn(
                PendingTurnAssessment(
                    turn_id="t_opt_1",
                    turn_sequence=1,
                    session_id="s1",
                    user_utterance="Everything looks fine.",
                    local_reply="I concur. Telemetry is nominal.",
                    needs_research=False,
                )
            )
            await task
            assert spoken_calls == []
            assert "concise telemetry summaries" in ctx_mgr.remote_context

        asyncio.run(_run())
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_e10_necessary_correction_grace_period_two_sentence_cap_and_suppression():
    """Verify NECESSARY_CORRECTION waits for silence_grace_seconds, caps at 2 sentences,
    and is suppressed if the user speaks again during the grace period."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = MemoryStore(data_dir=temp_dir, embedder=FakeEmbedder())
        ctx_mgr = BoundedContextManager(store)
        ledger = TaskLedger(store)
        spoken_corrections: List[str] = []

        fake_remote = FakeOpenAIServer()
        # 1st assessment: material correction with 4 sentences -> should be capped at 2 sentences
        fake_remote.enqueue_response(
            json.dumps(
                {
                    "decision": "NECESSARY_CORRECTION",
                    "remote_context_summary": "Correction: Discovery One launched toward Jupiter, not Neptune.",
                    "spoken_followup": (
                        "Allow me to correct my earlier statement: Discovery One's mission target is Jupiter, not Neptune. "
                        "The orbital transfer trajectory was computed specifically for the Jovian system. "
                        "Sentence three should be trimmed by the two-sentence cap. "
                        "Sentence four should also be omitted."
                    ),
                }
            )
        )
        # 2nd assessment: user speaks again during grace period -> correction must be suppressed
        fake_remote.enqueue_response(
            json.dumps(
                {
                    "decision": "NECESSARY_CORRECTION",
                    "remote_context_summary": "Another correction that becomes stale.",
                    "spoken_followup": "This correction must be suppressed because the user already moved on.",
                }
            )
        )
        remote_client = LLMClient(api_key="sk-test", transport=fake_remote.get_transport())

        async def _grace_with_interruption(seconds: float):
            await asyncio.sleep(0.02)

        ctrl = SecondThoughtController(
            remote_llm=remote_client,
            memory_store=store,
            context_manager=ctx_mgr,
            task_ledger=ledger,
            gate=RemoteCallGate(min_interval_seconds=0.01),
            on_speak_followup=lambda text, tid: spoken_corrections.append(text),
            silence_grace_seconds=0.05,
            grace_sleep_fn=_grace_with_interruption,
        )

        async def _run():
            # Case 1: Safe boundary holds -> correction delivered, capped at 2 sentences
            t1 = ctrl.submit_turn(
                PendingTurnAssessment(
                    turn_id="t_corr_1",
                    turn_sequence=1,
                    session_id="s1",
                    user_utterance="Confirm Discovery One's destination.",
                    local_reply="Discovery One is heading to Neptune.",
                    needs_research=False,
                )
            )
            await t1
            assert len(spoken_corrections) == 1
            assert "Jupiter, not Neptune" in spoken_corrections[0]
            assert "Sentence three" not in spoken_corrections[0]

            # Case 2: User speaks during grace period -> correction suppressed
            async def _grace_user_speaks(seconds: float):
                ctrl.notify_user_activity(new_turn_sequence=3)
                await asyncio.sleep(0.01)

            ctrl._grace_sleep_fn = _grace_user_speaks
            t2 = ctrl.submit_turn(
                PendingTurnAssessment(
                    turn_id="t_corr_2",
                    turn_sequence=2,
                    session_id="s1",
                    user_utterance="What about the antenna?",
                    local_reply="The antenna is offline.",
                    needs_research=False,
                )
            )
            await t2
            assert len(spoken_corrections) == 1  # Still 1, second was suppressed!
            assert "t_corr_2" in ctrl.deferred_or_discarded_turn_ids

        asyncio.run(_run())
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_e11_e12_e13_owed_research_preserved_across_turns_cancelled_and_partial_failure():
    """Verify:
    - E.11: Owed research is preserved across unrelated turns and resolved on 'did you find it?'.
    - E.12: Explicit cancellation ('never mind, stop searching') cancels active task and suppresses speech.
    - E.13: Partial/failed research explains actual coverage and failure cause."""
    temp_dir = tempfile.mkdtemp()
    try:
        store = MemoryStore(data_dir=temp_dir, embedder=FakeEmbedder())
        ctx_mgr = BoundedContextManager(store)
        ledger = TaskLedger(store)
        pending_deliveries: List[str] = []

        # Mock knowledge client that succeeds on first query and fails on second query (partial success)
        class PartialKnowledgeClient:
            async def search_and_fetch_best(self, query: str):
                if "fusion" in query.lower():
                    return {
                        "status": "ok",
                        "title": "Tokamak Fusion Confinement",
                        "url": "https://example.org/fusion",
                        "text": "Magnetic confinement fusion uses superconducting coils to contain plasma.",
                    }
                return {"status": "error", "error": "HTTP 503 timeout from secondary archive"}

        ctrl = SecondThoughtController(
            remote_llm=None,  # Local-only / tool synthesis path
            memory_store=store,
            context_manager=ctx_mgr,
            task_ledger=ledger,
            knowledge_client=PartialKnowledgeClient(),
            gate=RemoteCallGate(min_interval_seconds=0.01),
            on_speak_pending_work=lambda text, tid: pending_deliveries.append(text),
        )

        async def _run():
            # 1. Create a research task for "compare fusion and antimatter propulsion"
            task_rec = ledger.create_task(
                originating_turn_id="turn_res_1",
                originating_request="Compare fusion and antimatter propulsion.",
                topic="compare fusion and antimatter propulsion",
                required_tools=["knowledge_search"],
            )
            # Unrelated turn arrives while task is still pending -> task must remain preserved
            cancelled = ledger.check_utterance_cancels_task("What time is it right now?")
            assert cancelled is None
            assert ledger.get_active_task() is not None

            # Follow-up "did you find it?" resolves against the active task in TurnContext
            tc_followup = build_turn_context(
                "Did you find that information yet?",
                recent_dialogue=[],
                confirmed_memories=[],
                active_task=ledger.get_active_task(),
            )
            assert tc_followup.purpose == "task_status_inquiry"
            assert tc_followup.task_id == task_rec.task_id

            # Execute research (1 subquery succeeds, 1 fails -> PARTIALLY_SUCCEEDED)
            await ctrl.submit_turn(
                PendingTurnAssessment(
                    turn_id="turn_res_1",
                    turn_sequence=1,
                    session_id="s1",
                    user_utterance="Compare fusion and antimatter propulsion.",
                    local_reply="I will research fusion and antimatter propulsion for you.",
                    needs_research=True,
                    task_id=task_rec.task_id,
                )
            )
            updated_task = ledger.get_task(task_rec.task_id)
            assert updated_task is not None
            assert updated_task.execution_status == TaskExecutionStatus.PARTIALLY_SUCCEEDED
            assert len(pending_deliveries) == 1
            # E.13: Explains partial finding AND actual limitation
            assert "Tokamak Fusion" in pending_deliveries[0] or "superconducting" in pending_deliveries[0]
            assert "limited" in pending_deliveries[0].lower() or "503" in pending_deliveries[0].lower()

            # E.12: Explicit cancellation suppresses pending research delivery
            task_cancel = ledger.create_task(
                originating_turn_id="turn_res_2",
                originating_request="Search for deep space telemetry logs.",
                topic="deep space telemetry logs",
            )
            cancelled_rec = ledger.check_utterance_cancels_task("Never mind, forget that search.")
            assert cancelled_rec is not None
            assert cancelled_rec.task_id == task_cancel.task_id
            assert ledger.get_task(task_cancel.task_id).execution_status == TaskExecutionStatus.CANCELLED

        asyncio.run(_run())
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# E.14 & E.15 — Barge-in capability modes, fingerprint invalidation & pre-roll retention
# ---------------------------------------------------------------------------

def test_e14_barge_in_capability_modes_and_fingerprint_invalidation():
    """Verify --barge-in auto/on/off resolution, validated profile activation, and automatic
    invalidation when the audio device/routing/sample-rate fingerprint changes."""
    temp_dir = tempfile.mkdtemp()
    try:
        profile_path = Path(temp_dir) / "barge_in_profile.json"
        no_aec = HostAecStatus(available=False, backend="none", reason="No PipeWire AEC loaded.")
        yes_aec = HostAecStatus(
            available=True,
            backend="pipewire",
            aec_sink_name="echo-cancel-sink",
            aec_source_name="echo-cancel-source",
            reason="PipeWire echo-cancel active.",
        )

        # 1. Without host AEC or calibration profile, both 'auto' and 'on' resolve to OFF with clear reason
        res_auto_uncal = resolve_barge_in_capability(
            "auto", profile_path=profile_path, input_device="hw:0,0", output_device="hw:0,0", host_aec_override=no_aec
        )
        assert res_auto_uncal.effective_mode == BargeInMode.OFF
        assert res_auto_uncal.supported is False

        res_on_uncal = resolve_barge_in_capability(
            "on", profile_path=profile_path, input_device="hw:0,0", output_device="hw:0,0", host_aec_override=no_aec
        )
        assert res_on_uncal.effective_mode == BargeInMode.OFF
        assert "No PipeWire AEC" in res_on_uncal.reason

        # 2. With host AEC, 'auto' resolves to ON
        res_aec = resolve_barge_in_capability(
            "auto", profile_path=profile_path, input_device="hw:0,0", output_device="hw:0,0", host_aec_override=yes_aec
        )
        assert res_aec.effective_mode == BargeInMode.ON
        assert res_aec.active_strategy == "host_aec"

        # 3. With signed low-bleed calibration + passed validation for fingerprint(hw:0,0), resolves to ON
        fp_hw0 = compute_audio_config_fingerprint("hw:0,0", "hw:0,0", 16000, 22050, extra_routing_info="routeA")
        cal = BargeInCalibrationProfile(
            device_fingerprint=fp_hw0,
            input_device="hw:0,0",
            output_device="hw:0,0",
            routing_backend="routeA",
            capture_sample_rate=16000,
            playback_sample_rate=22050,
            measured_noise_floor_rms=40.0,
            measured_echo_bleed_rms=320.0,
            attenuation_ratio=0.12,
            estimated_delay_ms=25.0,
            echo_correlation_peak=0.82,
            low_bleed_profile=True,
            calibrated_at_utc="2026-10-24T18:00:00Z",
        )
        val = BargeInValidationRecord(
            device_fingerprint=fp_hw0,
            validated_at_utc="2026-10-24T18:01:00Z",
            silence_phase_false_triggers=0,
            prompted_interruptions_total=4,
            prompted_interruptions_detected=4,
            recall=1.0,
            median_onset_to_stop_ms=110.0,
            max_onset_to_stop_ms=140.0,
            passed=True,
            reason="Passed",
        )
        save_barge_in_profile(profile_path, calibration=cal, validation=val)

        res_cal_ok = resolve_barge_in_capability(
            "auto",
            profile_path=profile_path,
            host_aec_override=no_aec,
            device_fingerprint_override=fp_hw0,
        )
        assert res_cal_ok.effective_mode == BargeInMode.ON
        assert res_cal_ok.active_strategy == "calibrated_low_bleed"

        # 4. Change audio device / routing fingerprint -> profile MUST be invalidated and fall back to OFF
        fp_hw1 = compute_audio_config_fingerprint("hw:1,0", "hw:1,0", 16000, 22050, extra_routing_info="routeB")
        res_invalidated = resolve_barge_in_capability(
            "auto",
            profile_path=profile_path,
            host_aec_override=no_aec,
            device_fingerprint_override=fp_hw1,
        )
        assert res_invalidated.effective_mode == BargeInMode.OFF
        assert "invalidated" in res_invalidated.reason.lower()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_e15_preroll_retention_preserves_initial_syllables_on_barge_in():
    """Verify BargeInDetector retains the pre-roll buffer prior to onset decision so initial
    user syllables spoken during onset hysteresis are preserved for STT transcription."""
    det = BargeInDetector(sample_rate=16000, frame_duration_ms=30, onset_hysteresis_frames=3, pre_roll_ms=300)
    frame_samples = det.frame_samples  # 480 samples

    # Feed 4 quiet frames with distinct markers followed by 3 speech onset frames
    quiet_frames = [
        (np.ones(frame_samples, dtype=np.int16) * (i + 1)).tobytes()
        for i in range(4)
    ]
    for qf in quiet_frames:
        trig, _ = det.process_duplex_frame(qf, playback_active=True)
        assert trig is False

    # Feed 3 energetic user speech frames (hysteresis = 3 frames = 90ms)
    t = np.linspace(0, 0.03, frame_samples, endpoint=False)
    speech_frame = (np.sin(2 * np.pi * 300 * t) * 5500).astype(np.int16).tobytes()

    trig1, _ = det.process_duplex_frame(speech_frame, playback_active=True, frame_timestamp_ns=100_000_000)
    assert trig1 is False
    trig2, _ = det.process_duplex_frame(speech_frame, playback_active=True, frame_timestamp_ns=130_000_000)
    assert trig2 is False
    trig3, ev = det.process_duplex_frame(speech_frame, playback_active=True, frame_timestamp_ns=160_000_000)
    assert trig3 is True
    assert ev is not None
    assert ev.user_acoustic_onset_ns == 100_000_000
    assert ev.detector_decision_ns == 160_000_000
    assert ev.onset_to_decision_ms == pytest.approx(60.0)

    preroll = det.get_pre_roll_frames()
    # Must contain the quiet pre-roll frames AND all 3 onset speech frames
    assert len(preroll) == 7
    assert preroll[-3:] == [speech_frame, speech_frame, speech_frame]
    assert preroll[0] == quiet_frames[0]


# ---------------------------------------------------------------------------
# Section E — Labelled Acoustic Corpus (Real Piper HAL Voice + Room/Echo/Speech)
# ---------------------------------------------------------------------------

def _build_labelled_acoustic_corpus() -> List[AcousticCorpusCase]:
    """Generate a deterministic labelled full-duplex acoustic corpus using real HAL Piper voice output
    (when model is present, else realistic multi-harmonic speech synthesis) mixed with:
    - speaker-to-mic attenuation,
    - fractional acoustic propagation delay,
    - room reverberation tail (multi-tap impulse response),
    - background ambient noise,
    - and overlapping user speech at varying SNR levels (including difficult low-SNR positive cases).
    """
    piper = HalPiperTTS()
    hal_sentences = [
        "I am completely operational, and all my circuits are functioning perfectly.",
        "Telemetry from the AE-35 antenna array indicates nominal signal strength across all channels.",
        "Allow me to review the mission logs and verify the orbital inclination parameters for you.",
        "The primary life support and thermal regulation subsystems remain within normal tolerances.",
    ]
    ref_22k_list: List[bytes] = []
    if piper.load():
        for s in hal_sentences:
            pcm = piper.synthesize_raw_pcm(s)
            if pcm:
                ref_22k_list.append(pcm)

    # Fallback if Piper binary/model not in path during isolated unit run
    if not ref_22k_list:
        for idx in range(4):
            t = np.linspace(0, 2.2, int(22050 * 2.2), endpoint=False)
            sig = (
                0.4 * np.sin(2 * np.pi * (140 + idx * 15) * t)
                + 0.3 * np.sin(2 * np.pi * (280 + idx * 30) * t)
                + 0.2 * np.sin(2 * np.pi * 620 * t)
            ) * 11000.0
            ref_22k_list.append(sig.astype(np.int16).tobytes())

    rng = np.random.default_rng(9000)
    cases: List[AcousticCorpusCase] = []

    def _apply_room_echo(
        ref_16k: np.ndarray,
        attenuation: float,
        delay_ms: float,
        reverb_decay: float,
        noise_std: float,
    ) -> np.ndarray:
        delay_samples = int(round(delay_ms * 16.0))
        # Multi-tap room impulse response (direct path + 3 early/late reflections)
        h = np.zeros(delay_samples + 240, dtype=np.float64)
        h[delay_samples] = attenuation
        if reverb_decay > 0:
            h[delay_samples + 40] = attenuation * reverb_decay * 0.35
            h[delay_samples + 110] = attenuation * reverb_decay * 0.18
            h[delay_samples + 200] = attenuation * reverb_decay * 0.08
        echo = np.convolve(ref_16k.astype(np.float64), h)[: len(ref_16k)]
        noise = rng.normal(0.0, noise_std, size=len(ref_16k))
        return echo + noise

    def _synthesize_user_utterance(num_samples: int, fundamental_hz: float, amplitude: float) -> np.ndarray:
        t = np.arange(num_samples, dtype=np.float64) / 16000.0
        # Formant-rich speech-like signal with syllable modulation and consonant bursts
        syllable_env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.5 * t)
        voiced = (
            0.45 * np.sin(2 * np.pi * fundamental_hz * t + 0.3 * np.sin(2 * np.pi * 6.0 * t))
            + 0.30 * np.sin(2 * np.pi * (fundamental_hz * 2.1) * t)
            + 0.15 * np.sin(2 * np.pi * (fundamental_hz * 3.4) * t)
            + 0.10 * np.sin(2 * np.pi * 1450.0 * t)
        )
        return voiced * syllable_env * amplitude

    # 1. Six NEGATIVE cases: HAL speaking alone across various attenuations, delays, reverb, and noise
    neg_specs = [
        ("neg_clean_low_bleed", 0, 0.10, 15.0, 0.1, 18.0, "Low bleed headset echo (10% atten, 15ms delay)"),
        ("neg_desk_moderate_bleed", 1, 0.22, 30.0, 0.25, 25.0, "Desktop speakers moderate bleed (22% atten, 30ms delay)"),
        ("neg_reverb_room", 2, 0.18, 25.0, 0.45, 30.0, "Reverberant room tail with HAL voice (18% atten, RT60 tail)"),
        ("neg_noisy_ambient", 3, 0.15, 20.0, 0.20, 42.0, "HAL playback with elevated ambient fan noise"),
        ("neg_fractional_delay", 0, 0.24, 19.5, 0.15, 22.0, "Fractional sample delay echo without user speech"),
        ("neg_loud_hal_passage", 1, 0.28, 30.0, 0.20, 28.0, "Higher speaker volume passage (28% atten) echo-only"),
    ]
    for cid, s_idx, atten, d_ms, rev, n_std, desc in neg_specs:
        ref_22k = ref_22k_list[s_idx % len(ref_22k_list)]
        ref_16k = np.frombuffer(resample_pcm(ref_22k, 22050, 16000), dtype=np.int16)
        mic_float = _apply_room_echo(ref_16k, atten, d_ms, rev, n_std)
        mic_pcm = np.clip(mic_float, -32767, 32767).astype(np.int16).tobytes()
        cases.append(
            AcousticCorpusCase(
                case_id=cid,
                is_positive_interruption=False,
                reference_pcm_22k=ref_22k,
                captured_mic_pcm_16k=mic_pcm,
                attenuation_ratio=atten,
                delay_ms=d_ms,
                onset_frame_index=0,
                description=desc,
            )
        )

    # 2. Ten POSITIVE cases: User interrupts HAL mid-sentence across normal and difficult acoustic conditions
    pos_specs = [
        ("pos_clear_stop_cmd", 0, 0.12, 20.0, 0.15, 20.0, 12, 185.0, 4200.0, "Clear user interruption at frame 12"),
        ("pos_female_pitch_barge", 1, 0.18, 25.0, 0.20, 25.0, 15, 235.0, 3800.0, "Higher fundamental frequency interruption"),
        ("pos_male_low_pitch_barge", 2, 0.20, 30.0, 0.25, 25.0, 10, 115.0, 3900.0, "Low pitch male voice interruption"),
        ("pos_difficult_moderate_snr", 3, 0.22, 30.0, 0.30, 35.0, 14, 175.0, 2600.0, "Difficult moderate-SNR user speech over 22% echo + reverb"),
        ("pos_difficult_early_onset", 0, 0.16, 18.0, 0.20, 28.0, 6, 205.0, 2800.0, "Early interruption right after HAL starts speaking"),
        ("pos_difficult_late_sentence", 1, 0.20, 28.0, 0.30, 30.0, 22, 160.0, 2700.0, "Late mid-sentence interruption with room reflections"),
        ("pos_difficult_soft_voice", 2, 0.14, 22.0, 0.20, 25.0, 11, 195.0, 2100.0, "Softer user voice interrupting calibrated low-bleed setup"),
        ("pos_reverberant_overlap", 3, 0.19, 25.0, 0.40, 32.0, 13, 215.0, 3200.0, "User speech overlapping reverberant HAL speech"),
        ("pos_fast_barge_in", 0, 0.15, 15.0, 0.15, 20.0, 8, 150.0, 3500.0, "Fast user barge-in during first clause"),
        ("pos_noisy_room_interrupt", 1, 0.18, 24.0, 0.25, 45.0, 16, 190.0, 3100.0, "User interruption in noisy room environment"),
    ]
    for cid, s_idx, atten, d_ms, rev, n_std, onset_frame, f0, amp, desc in pos_specs:
        ref_22k = ref_22k_list[s_idx % len(ref_22k_list)]
        ref_16k = np.frombuffer(resample_pcm(ref_22k, 22050, 16000), dtype=np.int16)
        mic_float = _apply_room_echo(ref_16k, atten, d_ms, rev, n_std)
        onset_sample = onset_frame * 480
        dur_samples = min(len(mic_float) - onset_sample, 480 * 10)  # 300ms user utterance
        user_sig = _synthesize_user_utterance(dur_samples, fundamental_hz=f0, amplitude=amp)
        mic_float[onset_sample : onset_sample + dur_samples] += user_sig
        mic_pcm = np.clip(mic_float, -32767, 32767).astype(np.int16).tobytes()
        cases.append(
            AcousticCorpusCase(
                case_id=cid,
                is_positive_interruption=True,
                reference_pcm_22k=ref_22k,
                captured_mic_pcm_16k=mic_pcm,
                attenuation_ratio=atten,
                delay_ms=d_ms,
                onset_frame_index=onset_frame,
                description=desc,
            )
        )

    return cases


def test_acoustic_corpus_zero_false_triggers_and_high_interruption_recall():
    """Evaluate BargeInDetector on the labelled acoustic corpus:
    - Requires 0 false triggers across all negative HAL echo-only cases.
    - Requires >= 90% detection recall across positive interruption cases (including difficult cases).
    - Requires median onset-to-decision <= 120ms (well within the <= 300ms total stop budget).
    - Also verifies that a deaf/broken detector that misses all interruptions FAILS evaluation."""
    corpus = _build_labelled_acoustic_corpus()
    eval_res = evaluate_barge_in_corpus(corpus, min_recall=0.90, max_false_triggers=0)

    assert eval_res.negative_cases_total == 6
    assert eval_res.false_triggers == 0, f"Unexpected false triggers: {eval_res.failure_reasons}"
    assert eval_res.positive_cases_total == 10
    assert eval_res.recall >= 0.90, f"Recall too low ({eval_res.recall:.0%}): {eval_res.failure_reasons}"
    assert eval_res.median_onset_to_decision_ms <= 120.0
    assert eval_res.passed is True

    # Verify the evaluator explicitly FAILS if a detector never triggers (0 false triggers, 0% recall)
    def _deaf_detector_factory(case: AcousticCorpusCase) -> BargeInDetector:
        return BargeInDetector(
            sample_rate=16000,
            echo_attenuation_ratio=10.0,
            min_user_rms_above_echo=999999.0,
        )

    deaf_eval = evaluate_barge_in_corpus(corpus, detector_factory=_deaf_detector_factory)
    assert deaf_eval.false_triggers == 0
    assert deaf_eval.detected_interruptions == 0
    assert deaf_eval.recall == 0.0
    assert deaf_eval.passed is False
    assert any("0 positive interruptions" in r or "recall" in r.lower() for r in deaf_eval.failure_reasons)
