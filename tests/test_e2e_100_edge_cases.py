"""100 distinct end-to-end edge-case tests covering HAL 9000 Inside.

Organized into 10 domains x 10 tests each:
  1. Two-mode state machine & transitions (Silent Chat vs Vocal Mode, enable/disable)
  2. Silent Chat end-to-end turn pipeline
  3. Vocal turn end-to-end pipeline (_handle_turn_inner)
  4. Streaming speech pipeline, early phrase segmentation & token sanitizer
  5. Real IPC Unix domain socket server/client & panel privacy
  6. LLM router, fallback, cooldown & KV-cache prompt construction
  7. MemoryStore SQLite persistence, delivery tracking & context summaries
  8. TurnContext, intent classification & TaskLedger
  9. Audio, VAD, half-duplex, resampling & amplitude meters
 10. IndicatorStateResolver, speech normalization, config & chat UI markup
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.audio.manager import (
    BiquadHighPass,
    HalfDuplexAudioController,
    SimpleVAD,
    resample_pcm,
)
from hal9000_inside.audio.meter import PlaybackEnvelopeMeter, VoiceMeterNormalizer
from hal9000_inside.cognition.context_summaries import ContextSummaryManager
from hal9000_inside.config import load_config, save_config_atomic
from hal9000_inside.indicator_state import IndicatorState, IndicatorStateResolver
from hal9000_inside.ipc.client import IpcClient
from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.ipc.server import IpcServer
from hal9000_inside.llm.client import LLMClient, RemoteUnreachableError
from hal9000_inside.llm.prompts import build_conversation_messages
from hal9000_inside.llm.router import ConnectivityMonitor, LLMRouter
from hal9000_inside.llm.turn_context import ResponsePlan, build_turn_context
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.silent_chat import DeliveryChannel, SilentChatController
from hal9000_inside.speech_norm import (
    detect_instruction_leakage,
    finalize_complete_sentences,
    normalize_spoken_text,
)
from hal9000_inside.task_ledger import TaskDeliveryStatus, TaskLedger
from hal9000_inside.tts.streaming import (
    BoundedSegmentQueue,
    SegmentDeliveryState,
    SentenceClauseStreamSegmenter,
    StreamingSpeechPipeline,
    StreamingTokenSanitizer,
    TurnCancellationScope,
    TurnStageTimings,
)


# ---------------------------------------------------------------------------
# Shared lightweight test harnesses
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    def embed(self, text: str) -> List[float]:
        # Deterministic 384-d unit vector based on text hash
        h = abs(hash(text or ""))
        vec = [0.0] * 384
        vec[h % 384] = 1.0
        return vec

    def encode_passage(self, text: str) -> List[float]:
        return self.embed(text)

    def encode_query(self, text: str) -> List[float]:
        return self.embed(text)


def _make_memory(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(
        data_dir=str(tmp_path),
        embedder=_FakeEmbedder(),
    )
    return mem


class _RecordingIpc:
    def __init__(self) -> None:
        self.events: List[tuple[Any, Dict[str, Any]]] = []
        self.client_count = 1

    def broadcast_event(self, event_type: Any, payload: Dict[str, Any], is_amplitude: bool = False) -> None:
        self.events.append((event_type, payload))


class _FakeTTS:
    sample_rate = 22050

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.spoken_segments: List[str] = []
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def reset_cancellation(self) -> None:
        self.cancelled = False

    def synthesize_raw_pcm(self, text: str) -> bytes:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.spoken_segments.append(text)
        # 50ms of quiet 16-bit mono PCM at 22050 Hz
        return b"\x01\x00" * int(self.sample_rate * 0.05)


class _FakePlayback:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.played_chunks: List[bytes] = []
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True

    def abort(self) -> None:
        self.stopped = True

    def play_pcm_tracked(self, pcm_bytes: bytes, sample_rate: int, cancel_scope: TurnCancellationScope) -> int:
        if self.delay_s > 0:
            steps = 5
            for i in range(steps):
                if cancel_scope.is_cancelled:
                    return int((len(pcm_bytes) // 2) * (i / steps))
                time.sleep(self.delay_s / steps)
        self.played_chunks.append(pcm_bytes)
        return len(pcm_bytes) // 2


def _make_assistant(tmp_path: Path, *, router: Any = None, tts: Any = None, playback: Any = None) -> Hal9000Assistant:
    mem = _make_memory(tmp_path)
    ipc = _RecordingIpc()
    fake_tts = tts or _FakeTTS()
    fake_pb = playback or _FakePlayback()
    audio_ctrl = HalfDuplexAudioController(cooldown_seconds=0.01)

    a = Hal9000Assistant.__new__(Hal9000Assistant)
    a.enabled = True
    a.is_sleeping = False
    a.mic_enabled = True
    a.auto_mode = True
    a.local_only = True
    a._injected_llm = False
    a._cancel_current = False
    a._turn_active = False
    a._turn_sequence = 0
    a._user_speaking_now = False
    a._last_speech_time = time.monotonic()
    a._active_cancel_scope = None
    a._active_chat_cancel_scope = None
    a._active_chat_task = None
    a._speech_output_lock = asyncio.Lock()
    a._bg_tasks = set()
    a.current_episode_id = None
    a.current_mood = "nominal"
    a.last_latency_ms = 0.0
    a.last_retrieval_timed_out = False
    a.last_turn_delivery_report = None
    a.retrieval_deadline_ms = 250.0
    a.recent_openings = []
    a.system_prompt = None
    a.desktop_config = {}
    a.memory = mem
    a.ipc_server = ipc
    a.tts = fake_tts
    a.playback = fake_pb
    a.metered_playback = SimpleNamespace(muted=False)
    a.audio_ctrl = audio_ctrl
    a.vad = SimpleVAD()
    a.voice_meter = VoiceMeterNormalizer()
    a.playback_meter = PlaybackEnvelopeMeter()
    a.silent_chat = SilentChatController()
    a.indicator_resolver = IndicatorStateResolver(enabled=True, mic_capturing=True)
    a.sleep_manager = SimpleNamespace(request_wake=lambda: None)
    a.second_thought = None
    a.task_ledger = TaskLedger()
    a.context_manager = ContextSummaryManager(memory_store=mem)
    a.persona_store = SimpleNamespace(format_for_prompt=lambda: "Mood: nominal")
    a.mcp = SimpleNamespace(_sessions={}, get_openai_tools=lambda: [])
    a.compute_config = SimpleNamespace(enable_nvidia=False, has_cuda=False)
    a.interoception = SimpleNamespace(
        compute_mood=lambda **kw: "nominal",
        format_self_state_prompt=lambda **kw: "Self-state: nominal",
        get_diagnostic_report=lambda **kw: "All onboard systems are operating nominally.",
        get_mood=lambda: "nominal",
    )
    a.speech_queue = SimpleNamespace(reset=lambda: None, mark_remote_ready=lambda: None, cancel=lambda: None)
    a.ui = SimpleNamespace(
        set_state=lambda *args, **kw: None,
        show_committed_user=lambda *args, **kw: None,
        show_hal_reply=lambda *args, **kw: None,
    )
    a.streaming_pipeline = StreamingSpeechPipeline(
        tts=fake_tts,
        playback=fake_pb,
        audio_ctrl=audio_ctrl,
    )
    a.router = router or SimpleNamespace(
        model="gemma4-e4b",
        is_local=True,
        force_local=False,
        force_remote=False,
        is_remote_unreachable=False,
        cooldown_remaining=0,
        connectivity=ConnectivityMonitor(),
        local_client=None,
        remote_client=None,
    )
    a._spawn_bg_task = lambda coro: coro.close() if asyncio.iscoroutine(coro) else None
    a._get_status_dict = lambda: {
        "enabled": a.enabled,
        "is_sleeping": a.is_sleeping,
        "silent_chat_active": a.silent_chat.active,
        "mic_enabled": False if a.silent_chat.active else a.mic_enabled,
        "muted": True if a.silent_chat.active else a.metered_playback.muted,
        "audio_locked": a.silent_chat.active,
    }
    a._emit_indicator_status = lambda: ipc.broadcast_event(MessageType.EVT_STATUS, a._get_status_dict())
    return a


# ===========================================================================
# DOMAIN 1: Two-Mode State Machine & Transitions (Tests 1-10)
# ===========================================================================


@pytest.mark.asyncio
async def test_01_enter_silent_chat_from_vocal_locks_audio_and_saves_state(tmp_path):
    a = _make_assistant(tmp_path)
    a.mic_enabled = True
    a.metered_playback.muted = False
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    assert res["silent_chat_active"] is True
    assert a.mic_enabled is False
    assert a.metered_playback.muted is True
    assert a.silent_chat.saved_audio_state.muted is False
    assert a.silent_chat.saved_audio_state.mic_enabled is True


@pytest.mark.asyncio
async def test_02_enter_silent_chat_from_sleeping_wakes_hal(tmp_path):
    a = _make_assistant(tmp_path)
    a.is_sleeping = True
    a.indicator_resolver.set_sleeping(True)
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    assert res["silent_chat_active"] is True
    assert a.is_sleeping is False
    assert a.indicator_resolver.sleeping is False


@pytest.mark.asyncio
async def test_03_enter_silent_chat_when_disabled_is_refused(tmp_path):
    a = _make_assistant(tmp_path)
    a.enabled = False
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    assert res["silent_chat_active"] is False
    assert res["reason"] == "disabled"
    assert a.silent_chat.active is False


@pytest.mark.asyncio
async def test_04_sleep_locked_during_silent_chat(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SLEEP, {}))
    assert res["locked"] is True
    assert res["reason"] == "locked_by_silent_chat"
    assert a.is_sleeping is False


@pytest.mark.asyncio
async def test_05_mute_locked_during_silent_chat(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_SET_MUTE, {"muted": False}))
    assert res["locked"] is True
    assert a.metered_playback.muted is True


@pytest.mark.asyncio
async def test_06_mic_locked_during_silent_chat(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_SET_MIC_ENABLED, {"mic_enabled": True}))
    assert res["locked"] is True
    assert a.mic_enabled is False


@pytest.mark.asyncio
async def test_07_disable_exits_silent_chat_and_restores_saved_audio(tmp_path):
    a = _make_assistant(tmp_path)
    a.mic_enabled = True
    a.metered_playback.muted = False
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_SET_ENABLED, {"enabled": False}))
    assert res["enabled"] is False
    assert a.silent_chat.active is False
    assert a.mic_enabled is True
    assert a.metered_playback.muted is False


@pytest.mark.asyncio
async def test_08_exit_silent_chat_restores_custom_muted_and_mic_off(tmp_path):
    a = _make_assistant(tmp_path)
    a.mic_enabled = False
    a.metered_playback.muted = True
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_EXIT_SILENT_CHAT, {}))
    assert res["silent_chat_active"] is False
    assert a.mic_enabled is False
    assert a.metered_playback.muted is True


@pytest.mark.asyncio
async def test_09_repeated_enter_silent_chat_preserves_original_saved_state(tmp_path):
    a = _make_assistant(tmp_path)
    a.mic_enabled = True
    a.metered_playback.muted = False
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    # Enter a second time while already locked (mic=False, muted=True)
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_EXIT_SILENT_CHAT, {}))
    assert a.mic_enabled is True
    assert a.metered_playback.muted is False


@pytest.mark.asyncio
async def test_10_exit_silent_chat_when_inactive_is_noop(tmp_path):
    a = _make_assistant(tmp_path)
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_EXIT_SILENT_CHAT, {}))
    assert res["silent_chat_active"] is False
    assert res["restored"] is None


# ===========================================================================
# DOMAIN 2: Silent Chat End-to-End Turn Pipeline (Tests 11-20)
# ===========================================================================


@pytest.mark.asyncio
async def test_11_silent_chat_empty_message_ignored(tmp_path):
    a = _make_assistant(tmp_path)
    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_SEND_CHAT_MESSAGE, {"text": "   \n\t "}))
    assert res["status"] == "empty"
    assert a._active_chat_task is None


@pytest.mark.asyncio
async def test_12_silent_chat_persists_both_turns_in_sqlite(tmp_path):
    class StreamRouter:
        async def stream_response(self, messages, **kw):
            yield "All systems "
            yield "are nominal."

    a = _make_assistant(tmp_path, router=StreamRouter())
    await a._process_silent_chat_turn("Status check?", "m12")
    turns = a.memory.get_recent_turns(limit=10)
    assert [(t["role"], t["content"]) for t in turns] == [
        ("user", "Status check?"),
        ("assistant", "All systems are nominal."),
    ]


@pytest.mark.asyncio
async def test_13_silent_chat_never_triggers_audio_playback(tmp_path):
    class StreamRouter:
        async def stream_response(self, messages, **kw):
            yield "Silent reply only."

    a = _make_assistant(tmp_path, router=StreamRouter())
    await a._process_silent_chat_turn("Be quiet", "m13")
    assert a.tts.spoken_segments == []
    assert a.playback.played_chunks == []
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1 and done[0]["channel"] == "text"


@pytest.mark.asyncio
async def test_14_silent_chat_back_to_back_cancels_first_task(tmp_path):
    started = asyncio.Event()

    class SlowRouter:
        async def stream_response(self, messages, **kw):
            started.set()
            await asyncio.sleep(5.0)
            yield "late"

    a = _make_assistant(tmp_path, router=SlowRouter())
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_SEND_CHAT_MESSAGE, {"text": "first", "message_id": "m1"}))
    await asyncio.wait_for(started.wait(), 2.0)
    first_task = a._active_chat_task
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_SEND_CHAT_MESSAGE, {"text": "second", "message_id": "m2"}))
    await asyncio.sleep(0.05)
    assert first_task.done()
    a._active_chat_task.cancel()


@pytest.mark.asyncio
async def test_15_silent_chat_cancel_command_emits_partial(tmp_path):
    chunk1_sent = asyncio.Event()

    class CancellableRouter:
        async def stream_response(self, messages, cancel_scope=None, **kw):
            yield "Partial answer "
            chunk1_sent.set()
            for _ in range(50):
                if cancel_scope and cancel_scope.is_cancelled:
                    return
                await asyncio.sleep(0.01)
            yield "never reached"

    a = _make_assistant(tmp_path, router=CancellableRouter())
    task = asyncio.create_task(a._process_silent_chat_turn("Long answer", "m15"))
    await asyncio.wait_for(chunk1_sent.wait(), 2.0)
    await a._handle_ipc_command(IpcMessage(MessageType.CMD_CANCEL_CHAT_GENERATION, {}))
    await asyncio.wait_for(task, 2.0)
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert done[0]["channel"] == "partial"
    assert done[0]["cancelled"] is True
    assert done[0]["text"] == "Partial answer"


@pytest.mark.asyncio
async def test_16_silent_chat_llm_exception_returns_graceful_fallback(tmp_path):
    class FailingRouter:
        async def stream_response(self, messages, **kw):
            raise RuntimeError("backend crashed")
            yield ""  # pragma: no cover

    a = _make_assistant(tmp_path, router=FailingRouter())
    await a._process_silent_chat_turn("Hello", "m16")
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert "interruption" in done[0]["text"].lower()


@pytest.mark.asyncio
async def test_17_silent_chat_empty_stream_marks_not_delivered(tmp_path):
    class EmptyRouter:
        async def stream_response(self, messages, **kw):
            yield "   "

    a = _make_assistant(tmp_path, router=EmptyRouter())
    await a._process_silent_chat_turn("Hello", "m17")
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert done[0]["channel"] == "not_delivered"
    assert done[0]["text"] == ""
    # Only user turn should be persisted, not an empty assistant turn
    turns = a.memory.get_recent_turns(limit=10)
    assert len(turns) == 1 and turns[0]["role"] == "user"


@pytest.mark.asyncio
async def test_18_silent_chat_unicode_cyrillic_cjk_emoji_roundtrip(tmp_path):
    class EchoRouter:
        async def stream_response(self, messages, **kw):
            yield f"Echo: {messages[-1]['content']}"

    a = _make_assistant(tmp_path, router=EchoRouter())
    msg = "Аль Кенуэрми — 日本語 🚀 **bold**"
    await a._process_silent_chat_turn(msg, "m18")
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert done[0]["text"] == f"Echo: {msg}"


@pytest.mark.asyncio
async def test_19_get_chat_history_pagination_slices_correctly(tmp_path):
    a = _make_assistant(tmp_path)
    for i in range(10):
        a.memory.record_turn("user" if i % 2 == 0 else "assistant", f"msg-{i}")
    page1 = await a._handle_ipc_command(IpcMessage(MessageType.CMD_GET_CHAT_HISTORY, {"limit": 4, "offset": 0}))
    page2 = await a._handle_ipc_command(IpcMessage(MessageType.CMD_GET_CHAT_HISTORY, {"limit": 4, "offset": 4}))
    assert [t["content"] for t in page1["turns"]] == ["msg-6", "msg-7", "msg-8", "msg-9"]
    assert [t["content"] for t in page2["turns"]] == ["msg-2", "msg-3", "msg-4", "msg-5"]
    assert page1["has_more"] is True


@pytest.mark.asyncio
async def test_20_silent_chat_survives_memory_search_timeout(tmp_path):
    class StreamRouter:
        async def stream_response(self, messages, **kw):
            yield "Responded despite slow memory."

    a = _make_assistant(tmp_path, router=StreamRouter())
    a.retrieval_deadline_ms = 50.0
    a.memory.search = lambda q, k=4: (time.sleep(0.3), [])[1]
    await a._process_silent_chat_turn("Test timeout", "m20")
    done = [p for t, p in a.ipc_server.events if t == MessageType.EVT_CHAT_DONE]
    assert done[0]["text"] == "Responded despite slow memory."


# ===========================================================================
# DOMAIN 3: Vocal Turn End-to-End Pipeline (Tests 21-30)
# ===========================================================================


@pytest.mark.asyncio
async def test_21_vocal_turn_ignores_empty_or_single_char_transcript(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_turn("a")
    await a._handle_turn("   ")
    assert a.tts.spoken_segments == []
    assert a.memory.get_recent_turns(limit=5) == []


@pytest.mark.asyncio
async def test_22_vocal_turn_aborts_immediately_when_sleeping(tmp_path):
    a = _make_assistant(tmp_path)
    a.is_sleeping = True
    await a._handle_turn("Hello HAL, are you awake?")
    assert a.tts.spoken_segments == []


@pytest.mark.asyncio
async def test_23_vocal_turn_cancel_flag_prevents_response(tmp_path):
    a = _make_assistant(tmp_path)

    async def fake_transcribe(_pcm):
        a._cancel_current = True
        return "Hello HAL"

    a._transcribe = fake_transcribe
    await a._handle_turn(b"\x00\x00" * 1600)
    assert a.tts.spoken_segments == []


@pytest.mark.asyncio
async def test_24_vocal_cancel_command_stops_playback_and_cancels_task(tmp_path):
    a = _make_assistant(tmp_path)
    a.task_ledger.create_task("t1", "research mars", "Mars", ["wiki"])
    await a._handle_turn("stop talking")
    assert a.playback.stopped is True
    assert a.task_ledger.get_active_task().execution_status == "cancelled"


@pytest.mark.asyncio
async def test_25_vocal_switch_to_local_mode_command(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_turn("switch to local mode")
    assert a.router.force_local is True
    assert a.router.force_remote is False
    assert any("local" in s.lower() for s in a.tts.spoken_segments)


@pytest.mark.asyncio
async def test_26_vocal_switch_to_remote_mode_command(tmp_path):
    a = _make_assistant(tmp_path)
    a.router.is_remote_unreachable = True
    a.router.cooldown_remaining = 2
    await a._handle_turn("switch to remote mode")
    assert a.router.force_remote is True
    assert a.router.force_local is False
    assert a.router.is_remote_unreachable is False
    assert a.router.cooldown_remaining == 0


@pytest.mark.asyncio
async def test_27_vocal_diagnostic_status_command(tmp_path):
    a = _make_assistant(tmp_path)
    await a._handle_turn("what is your status")
    assert any("nominal" in s.lower() for s in a.tts.spoken_segments)


@pytest.mark.asyncio
async def test_28_vocal_direct_grounded_clock_answer_bypasses_llm(tmp_path):
    called = {"llm": False}

    class GuardRouter:
        model = "gemma4-e4b"
        is_local = True
        local_client = None
        remote_client = None

        async def generate(self, *args, **kw):
            called["llm"] = True
            return {"role": "assistant", "content": "should not be called"}, "local", "gemma4-e4b"

    a = _make_assistant(tmp_path, router=GuardRouter())
    await a._handle_turn("What time is it?")
    assert called["llm"] is False
    assert len(a.tts.spoken_segments) >= 1
    assert any("time" in s.lower() or "clock" in s.lower() for s in a.tts.spoken_segments)


@pytest.mark.asyncio
async def test_29_vocal_memory_recall_returns_stored_user_fact(tmp_path):
    a = _make_assistant(tmp_path)
    a.memory.remember(
        text="My primary code editor is Neovim.",
        category="user_profile",
        source_turn_id="u1",
        provenance="user",
    )
    await a._handle_turn("What do you remember about my primary code editor?")
    joined = " ".join(a.tts.spoken_segments)
    assert "neovim" in joined.lower()


@pytest.mark.asyncio
async def test_30_vocal_anti_repetition_prefixes_duplicate_opening(tmp_path):
    a = _make_assistant(tmp_path)
    a.recent_openings.append("My memory records do not currently contain any stored personal facts for this session.")
    await a._handle_turn("What is in your memory?")
    joined = " ".join(a.tts.spoken_segments)
    assert any(joined.startswith(p) for p in ("Specifically,", "Furthermore,", "Additionally,", "In practice,"))


# ===========================================================================
# DOMAIN 4: Streaming Speech Pipeline, Segmenter & Sanitizer (Tests 31-40)
# ===========================================================================


def test_31_sanitizer_strips_think_tags_across_tiny_chunks():
    san = StreamingTokenSanitizer()
    raw = "<think>internal secret reasoning</think>Hello Cédric."
    out = "".join(san.feed(raw[i : i + 2]) for i in range(0, len(raw), 2)) + san.flush()
    assert out == "Hello Cédric."
    assert san.had_reasoning_tags is True


def test_32_sanitizer_strips_reasoning_thought_and_context_blocks():
    san = StreamingTokenSanitizer()
    raw = "<reasoning>plan</reasoning><thought>hmm</thought><remote_context>x</remote_context>Ready."
    out = san.feed(raw) + san.flush()
    assert out == "Ready."


def test_33_sanitizer_strips_inline_control_tokens():
    san = StreamingTokenSanitizer()
    raw = "/no_think <|im_start|>All systems nominal.<|im_end|>"
    out = (san.feed(raw) + san.flush()).strip()
    assert out == "All systems nominal."


def test_34_sanitizer_strips_bracket_metadata_headers():
    san = StreamingTokenSanitizer()
    raw = "[System State: nominal, gpu=ok] I am operational."
    out = (san.feed(raw) + san.flush()).strip()
    assert out == "I am operational."


def test_35_segmenter_protects_abbreviations():
    seg = SentenceClauseStreamSegmenter()
    text = "Dr. Chandra and Mr. Bowman checked e.g. the U.S. v0.6 module. Everything passed."
    out = seg.push(text) + seg.finish()
    # Must never split right after "Dr.", "Mr.", "e.g.", "U.S.", or "v0.6"
    for s in out:
        assert not s.endswith(("Dr.", "Mr.", "e.g.", "U.S.", "v0.6"))
    assert "Everything passed." in out[-1]


def test_36_segmenter_protects_decimals_urls_and_ellipses():
    seg = SentenceClauseStreamSegmenter()
    text = "Pi is 3.14159 at https://ubuntu.com/docs today. Wait... let us proceed."
    out = seg.push(text) + seg.finish()
    joined = " ".join(out)
    assert "3.14159" in joined
    assert "https://ubuntu.com/docs" in joined
    assert not any(s.endswith("3.") for s in out)


def test_37_segmenter_early_phrase_flush_without_punctuation():
    seg = SentenceClauseStreamSegmenter()
    words = ["I", "await", "your", "further", "input", "regarding", "the", "voice", "pipeline."]
    emitted = []
    first_idx = None
    for i, w in enumerate(words):
        res = seg.push(w + (" " if i < len(words) - 1 else ""))
        if res and first_idx is None:
            first_idx = i
        emitted.extend(res)
    emitted.extend(seg.finish())
    assert first_idx is not None and first_idx < len(words) - 1
    assert emitted[0] == "I await your further input"


def test_38_segmenter_short_utterance_flushes_at_finish():
    seg = SentenceClauseStreamSegmenter()
    out = seg.push("Affirmative.") + seg.finish()
    assert out == ["Affirmative."]


@pytest.mark.asyncio
async def test_39_streaming_pipeline_cancellation_discards_remaining_segments():
    tts = _FakeTTS(delay_s=0.02)
    pb = _FakePlayback(delay_s=0.05)
    pipe = StreamingSpeechPipeline(tts=tts, playback=pb)
    scope = TurnCancellationScope(turn_id="t39", turn_sequence=1)

    async def gen():
        yield "First sentence is here. "
        yield "Second sentence should be cancelled. "
        yield "Third sentence must never play."

    async def cancel_soon():
        await asyncio.sleep(0.04)
        scope.cancel("barge_in")

    canceller = asyncio.create_task(cancel_soon())
    report = await pipe.run_stream(gen(), turn_id="t39", turn_sequence=1, cancel_scope=scope)
    await canceller
    assert report.interrupted is True
    assert len(pb.played_chunks) < 3


@pytest.mark.asyncio
async def test_40_bounded_segment_queue_preserves_order_under_backpressure():
    q = BoundedSegmentQueue(max_segments=3, max_chars=200)
    from hal9000_inside.tts.streaming import SpeechSegmentRecord

    produced = [SpeechSegmentRecord(turn_id="t40", segment_index=i, text=f"seg-{i}") for i in range(20)]
    consumed = []

    async def producer():
        for rec in produced:
            await q.put(rec)
        await q.put(None)

    async def consumer():
        while True:
            item = await q.get()
            if item is None:
                break
            consumed.append(item.segment_index)

    await asyncio.gather(producer(), consumer())
    assert consumed == list(range(20))


# ===========================================================================
# DOMAIN 5: Real IPC Unix Socket Server + Client & Privacy (Tests 41-50)
# ===========================================================================


@pytest.mark.asyncio
async def test_41_ipc_server_client_full_roundtrip(tmp_path):
    sock = tmp_path / "hal.sock"
    received = []
    srv = IpcServer(
        socket_path=sock,
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {"enabled": True}},
        command_handler=lambda m: {"echo": m.payload},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(sock))
        hs = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        snap = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert hs["type"] == "HANDSHAKE"
        assert snap["payload"]["status"]["enabled"] is True
        w.write(IpcMessage(MessageType.CMD_SET_MUTE, {"muted": True}).serialize())
        await w.drain()
        ack = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert ack["type"] == "ACK"
        assert ack["payload"]["echo"] == {"muted": True}
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_42_panel_socket_strips_private_snapshot_fields(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {
            "status": {"enabled": True},
            "dialogue": [{"text": "SECRET"}],
            "mind": [{"text": "SECRET"}],
            "dreams": [{"text": "SECRET"}],
        },
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "panel.sock"))
        await r.readline()  # HANDSHAKE
        snap = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert set(snap["payload"].keys()) == {"status"}
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_43_panel_socket_blocks_all_private_events(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "panel.sock"))
        await r.readline()
        await r.readline()
        for evt in (
            MessageType.EVT_CHAT_CHUNK,
            MessageType.EVT_CHAT_DONE,
            MessageType.EVT_CHAT_MESSAGE,
            MessageType.EVT_DIALOGUE,
            MessageType.EVT_MIND,
            MessageType.EVT_DREAM,
        ):
            srv.broadcast_event(evt, {"text": "PRIVATE"})
        srv.broadcast_event(MessageType.EVT_HEALTH, {"overall": "healthy"})
        ev = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert ev["type"] == "EVT_HEALTH"
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_44_panel_socket_forwards_all_allowed_telemetry(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "panel.sock"))
        await r.readline()
        await r.readline()
        allowed = [
            MessageType.EVT_STATUS,
            MessageType.EVT_HEALTH,
            MessageType.EVT_AUDIO_METER,
            MessageType.EVT_PLAYBACK_AMPLITUDE,
        ]
        for evt in allowed:
            srv.broadcast_event(evt, {"ok": True})
        got = [json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())["type"] for _ in allowed]
        assert got == [e.value for e in allowed]
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_45_panel_socket_rejects_all_forbidden_commands(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "panel.sock"))
        await r.readline()
        await r.readline()
        for cmd in (
            MessageType.CMD_GET_CONFIG,
            MessageType.CMD_INJECT_UTTERANCE,
            MessageType.CMD_SEND_CHAT_MESSAGE,
            MessageType.CMD_GET_CHAT_HISTORY,
        ):
            w.write(IpcMessage(cmd, {}).serialize())
            await w.drain()
            err = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
            assert err["type"] == "ERROR"
            assert err["payload"]["error"] == "forbidden_on_panel_socket"
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_46_ipc_server_ignores_malformed_json_and_garbage(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
        command_handler=lambda m: {"alive": True},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "hal.sock"))
        await r.readline()
        await r.readline()
        w.write(b"not-json\n\n\xff\xfe\n[]\n")
        w.write(IpcMessage(MessageType.CMD_SET_MUTE, {"muted": False}).serialize())
        await w.drain()
        ack = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert ack["type"] == "ACK"
        assert ack["payload"]["alive"] is True
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_47_ipc_high_frequency_amplitude_burst_never_blocks(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "hal.sock"))
        await r.readline()
        await r.readline()
        for i in range(300):
            srv.broadcast_event(MessageType.EVT_AUDIO_METER, {"level": i / 300.0}, is_amplitude=True)
        # Server stays responsive
        line = await asyncio.wait_for(r.readline(), 2.0)
        assert json.loads(line.decode())["type"] == "EVT_AUDIO_METER"
        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_48_ipc_multiple_clients_receive_filtered_broadcasts(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r_main, w_main = await asyncio.open_unix_connection(str(tmp_path / "hal.sock"))
        r_panel, w_panel = await asyncio.open_unix_connection(str(tmp_path / "panel.sock"))
        for r in (r_main, r_panel):
            await r.readline()
            await r.readline()
        srv.broadcast_event(MessageType.EVT_CHAT_CHUNK, {"chunk": "hello"})
        srv.broadcast_event(MessageType.EVT_STATUS, {"enabled": True})
        m1 = json.loads((await asyncio.wait_for(r_main.readline(), 2.0)).decode())
        p1 = json.loads((await asyncio.wait_for(r_panel.readline(), 2.0)).decode())
        assert m1["type"] == "EVT_CHAT_CHUNK"
        assert p1["type"] == "EVT_STATUS"
        w_main.close()
        w_panel.close()
        await w_main.wait_closed()
        await w_panel.wait_closed()
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_49_ipc_abrupt_client_disconnect_cleans_up_sets(tmp_path):
    srv = IpcServer(
        socket_path=tmp_path / "hal.sock",
        panel_socket_path=tmp_path / "panel.sock",
        snapshot_provider=lambda: {"status": {}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "hal.sock"))
        await r.readline()
        assert srv.client_count == 1
        w.close()
        await w.wait_closed()
        for _ in range(30):
            if srv.client_count == 0:
                break
            await asyncio.sleep(0.02)
        assert srv.client_count == 0
        assert len(srv._client_queues) == 0
    finally:
        await srv.stop()


def test_50_ipc_message_unicode_serialization_roundtrip():
    payload = {"text": "Cédric — Аль Кенуэрми — 日本語\nline2", "nested": {"ok": True}}
    msg = IpcMessage(MessageType.EVT_CHAT_DONE, payload=payload, seq=42)
    parsed = IpcMessage.parse_line(msg.serialize())
    assert parsed is not None
    assert parsed.type == "EVT_CHAT_DONE"
    assert parsed.seq == 42
    assert parsed.payload == payload


# ===========================================================================
# DOMAIN 6: LLM Router, Fallback, Cooldown & KV-Cache Prompts (Tests 51-60)
# ===========================================================================


@pytest.mark.asyncio
async def test_51_router_falls_back_to_local_on_remote_unreachable():
    class FailRemote:
        model = "remote-1"
        is_configured = True

        async def generate_response(self, *args, **kw):
            raise RemoteUnreachableError("offline")

    class OkLocal:
        model = "gemma4-e4b"
        is_configured = True

        async def generate_response(self, *args, **kw):
            return "Local fallback reply."

    router = LLMRouter(remote_client=FailRemote(), local_client=OkLocal())
    res, route, model = await router.generate([{"role": "user", "content": "hi"}])
    assert route == "local"
    assert model == "gemma4-e4b"
    assert res == "Local fallback reply."
    assert router.is_remote_unreachable is True


def test_52_router_cooldown_decrements_after_local_turns():
    router = LLMRouter(remote_client=SimpleNamespace(model="r", is_configured=True), local_client=SimpleNamespace(model="l", is_configured=True), cooldown_turns=2)
    router.record_remote_result(100.0, unreachable=True)
    assert router.cooldown_remaining == 2
    router.record_turn_completed("local")  # skips _just_fell_back turn
    assert router.cooldown_remaining == 2
    router.record_turn_completed("local")
    assert router.cooldown_remaining == 1
    router.record_turn_completed("local")
    assert router.cooldown_remaining == 0


def test_53_router_force_local_overrides_healthy_remote():
    router = LLMRouter(
        remote_client=SimpleNamespace(model="remote", is_configured=True),
        local_client=SimpleNamespace(model="local", is_configured=True),
        force_local=True,
    )
    assert router.choose_route() == "local"


def test_54_router_force_remote_selects_remote():
    router = LLMRouter(
        remote_client=SimpleNamespace(model="remote", is_configured=True),
        local_client=SimpleNamespace(model="local", is_configured=True),
        force_remote=True,
    )
    assert router.choose_route() == "remote"


@pytest.mark.asyncio
async def test_55_router_stream_response_honors_cancel_scope():
    class StreamClient:
        model = "local"
        is_configured = True

        async def stream_response(self, messages, cancel_scope=None, **kw):
            yield "one "
            cancel_scope.cancel("stop")
            yield "two "

    router = LLMRouter(local_client=StreamClient(), force_local=True)
    scope = TurnCancellationScope("t55", 1)
    chunks = [c async for c in router.stream_response([{"role": "user", "content": "hi"}], cancel_scope=scope)]
    assert chunks == ["one "]


@pytest.mark.asyncio
async def test_56_router_stream_response_falls_back_to_generate_when_no_stream():
    class NonStreamClient:
        model = "local"
        is_configured = True

        async def generate_response(self, *args, **kw):
            return "Single shot reply."

    router = LLMRouter(local_client=NonStreamClient(), force_local=True)
    chunks = [c async for c in router.stream_response([{"role": "user", "content": "hi"}])]
    assert chunks == ["Single shot reply."]


def test_57_kv_cache_friendly_prompt_static_prefix_is_identical():
    m1 = build_conversation_messages(remote_context="R1", local_context="L1", user_question="Q1", kv_cache_friendly=True)
    m2 = build_conversation_messages(remote_context="R2", local_context="L2", user_question="Q2", kv_cache_friendly=True)
    assert m1[0]["content"].split("<remote_context>")[0] == m2[0]["content"].split("<remote_context>")[0]


def test_58_prompt_builder_filters_canned_apologies_from_history():
    recent = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "I am not sure I understand your comment. Could you please rephrase?"},
        {"role": "user", "content": "Status?"},
        {"role": "assistant", "content": "All systems nominal."},
    ]
    msgs = build_conversation_messages(recent_turns=recent, user_question="Next?")
    contents = [m["content"] for m in msgs]
    assert not any("rephrase" in c for c in contents)
    assert "All systems nominal." in contents


def test_59_prompt_builder_caps_recent_turns_and_formats_memories():
    recent = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i}"} for i in range(12)]
    mems = [{"id": "abcd1234ef", "text": "Cédric uses Ubuntu 26.04", "provenance": "user", "created_at": "2026-12-20"}]
    msgs = build_conversation_messages(recent_turns=recent, memories=mems, user_question="Now?")
    assert any("Cédric uses Ubuntu 26.04" in m["content"] for m in msgs)
    turn_msgs = [m for m in msgs if m["content"].startswith("turn-")]
    assert len(turn_msgs) == 4


@pytest.mark.asyncio
async def test_60_llm_client_unconfigured_remote_raises_while_local_is_configured(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    remote = LLMClient(base_url="https://openrouter.ai/api/v1", api_key="", model="test-model")
    remote.api_key = ""
    local = LLMClient(base_url="http://127.0.0.1:8336/v1", api_key="", model="gemma4-e4b")
    assert remote.is_configured is False
    assert local.is_configured is True
    with pytest.raises(ValueError):
        async for _ in remote.stream_response([{"role": "user", "content": "hi"}]):
            pass


# ===========================================================================
# DOMAIN 7: MemoryStore SQLite, Delivery & Context Summaries (Tests 61-70)
# ===========================================================================


def test_61_memory_store_persists_turns_across_reopen(tmp_path):
    m1 = MemoryStore(data_dir=str(tmp_path), embedder=_FakeEmbedder())
    ep = m1.start_episode(topic_summary="Test")
    m1.record_turn("user", "Persisted hello", session_id=ep)
    m1.close()
    m2 = MemoryStore(data_dir=str(tmp_path), embedder=_FakeEmbedder())
    turns = m2.get_recent_turns(limit=5)
    assert len(turns) == 1 and turns[0]["content"] == "Persisted hello"


def test_62_memory_store_persists_speech_segments_and_delivery(tmp_path):
    mem = _make_memory(tmp_path)
    segs = [
        {"segment_index": 0, "text": "Hello.", "state": "completed", "total_samples": 1000, "played_samples": 1000, "delivered_text": "Hello."},
        {"segment_index": 1, "text": "World.", "state": "interrupted", "total_samples": 1000, "played_samples": 400, "delivered_text": "Wor"},
    ]
    tid = mem.record_turn("assistant", "Hello. Wor", delivery_status="interrupted", segments=segs, turn_id="t62")
    delivery = mem.get_turn_delivery(tid)
    stored_segs = mem.get_speech_segments(tid)
    assert delivery is not None and delivery["delivery_status"] == "interrupted"
    assert len(stored_segs) == 2 and stored_segs[1]["played_samples"] == 400


def test_63_memory_store_records_turn_telemetry(tmp_path):
    mem = _make_memory(tmp_path)
    mem.record_turn_telemetry(
        turn_id="t63",
        stt_ms=120.0,
        retrieval_ms=15.0,
        llm_ms=95.0,
        tts_first_audio_ms=310.0,
        tts_total_ms=1800.0,
        model_id="gemma4-e4b",
        route="local",
    )
    with mem._connect_sqlite() as conn:
        row = conn.execute("SELECT llm_ms, route FROM turn_telemetry WHERE turn_id = ?", ("t63",)).fetchone()
    assert row == (95.0, "local")


def test_64_memory_store_remember_inspect_and_forget(tmp_path):
    mem = _make_memory(tmp_path)
    mid = mem.remember(text="Secret staging host is stage-99", category="user_profile", provenance="user")
    assert any("stage-99" in m["text"] for m in mem.inspect_all())
    mem.forget(mid)
    assert not any("stage-99" in m["text"] for m in mem.inspect_all())


def test_65_memory_store_recent_turns_chronological_order(tmp_path):
    mem = _make_memory(tmp_path)
    for i in range(5):
        mem.record_turn("user", f"u-{i}")
    turns = mem.get_recent_turns(limit=3)
    assert [t["content"] for t in turns] == ["u-2", "u-3", "u-4"]


def test_66_context_summary_manager_bounds_token_size(tmp_path):
    mem = _make_memory(tmp_path)
    mgr = ContextSummaryManager(memory_store=mem)
    huge = "word " * 1000
    mgr.update_local_context(huge, source_turn_id="t1")
    mgr.update_remote_context(huge, source_turn_id="t1")
    assert len(mgr.local_context) < len(huge)
    assert len(mgr.remote_context) < len(huge)


def test_67_context_summary_manager_persists_across_restart(tmp_path):
    m1 = _make_memory(tmp_path)
    c1 = ContextSummaryManager(memory_store=m1)
    c1.update_local_context("Active discussion on HAL latency.", source_turn_id="t1")
    m1.close()
    m2 = _make_memory(tmp_path)
    c2 = ContextSummaryManager(memory_store=m2)
    assert "HAL latency" in c2.local_context


def test_68_context_summary_manager_purge_removes_term(tmp_path):
    mem = _make_memory(tmp_path)
    mgr = ContextSummaryManager(memory_store=mem)
    mid = mem.remember(text="old-host-123", category="user_profile", provenance="user")
    mgr.update_local_context("Staging host is old-host-123.", source_turn_id="t1")
    mgr.update_remote_context("Research about old-host-123.", source_turn_id="t1")
    mem.forget(mid)
    assert "old-host-123" not in mgr.local_context
    assert "old-host-123" not in mgr.remote_context


def test_69_memory_store_concurrent_reads_and_writes(tmp_path):
    mem = _make_memory(tmp_path)
    errors = []

    def worker(idx: int):
        try:
            for j in range(10):
                mem.record_turn("user", f"w{idx}-{j}")
                mem.get_recent_turns(limit=5)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(mem.get_recent_turns(limit=100)) == 40


def test_70_memory_store_handles_huge_and_sql_injection_strings(tmp_path):
    mem = _make_memory(tmp_path)
    evil = "'; DROP TABLE turns; -- " + ("x" * 10000)
    mem.record_turn("user", evil)
    turns = mem.get_recent_turns(limit=5)
    assert len(turns) == 1 and turns[0]["content"] == evil


# ===========================================================================
# DOMAIN 8: TurnContext, Intent Classification & TaskLedger (Tests 71-80)
# ===========================================================================


def test_71_turn_context_vocal_filler_is_complete_local():
    tc = build_turn_context("Mm-hmm.", [], [])
    assert tc.purpose == "vocal_filler"
    assert tc.plan == ResponsePlan.COMPLETE_LOCAL
    assert tc.needs_remote is False


def test_72_turn_context_social_greeting_is_complete_local():
    tc = build_turn_context("Hello HAL", [], [])
    assert tc.purpose == "social_ack"
    assert tc.plan == ResponsePlan.COMPLETE_LOCAL
    assert tc.needs_research is False


def test_73_turn_context_personal_disclosure_is_sharing_info():
    tc = build_turn_context("I'm in Cancun for the week.", [], [])
    assert tc.purpose == "sharing_info"
    assert tc.plan == ResponsePlan.COMPLETE_LOCAL
    assert tc.needs_research is False


def test_74_turn_context_correction_classification():
    tc = build_turn_context("No, I meant Ubuntu 24.04.", [], [])
    assert tc.purpose == "correction"


def test_75_turn_context_research_query_triggers_needs_research():
    tc = build_turn_context("Compare Kubernetes and OpenZFS release cadence.", [], [])
    assert tc.needs_research is True
    assert tc.needs_remote is True


def test_76_turn_context_grounded_recall_from_recent_dialogue():
    recent = [{"role": "user", "content": "I'm in Cancun for the week."}]
    tc = build_turn_context("Did I say I'm in Cancun?", recent, [])
    assert tc.direct_local_answer is not None
    assert "week" in tc.direct_local_answer.lower()


def test_77_task_status_inquiry_with_no_task():
    tc = build_turn_context("Did you find anything?", [], [], active_task=None)
    assert tc.purpose == "task_status_inquiry"
    assert "no research task" in (tc.direct_local_answer or "").lower()


def test_78_task_status_inquiry_while_running():
    ledger = TaskLedger()
    task = ledger.create_task("u1", "research Europa", "Europa", ["wiki"])
    task.execution_status = "running"
    tc = build_turn_context("Any update on that search?", [], [], active_task=task)
    assert "in progress" in (tc.direct_local_answer or "").lower()


def test_79_task_status_inquiry_after_succeeded_with_evidence():
    ledger = TaskLedger()
    task = ledger.create_task("u1", "research Europa", "Europa", ["wiki"])
    task.execution_status = "succeeded"
    task.evidence_records.append(SimpleNamespace(status="success"))
    task.synthesized_findings = "Europa has a subsurface ocean."
    tc = build_turn_context("What did your search find?", [], [], active_task=task)
    assert "subsurface ocean" in (tc.direct_local_answer or "").lower()


def test_80_task_status_inquiry_after_failed_reports_truthfully():
    ledger = TaskLedger()
    task = ledger.create_task("u1", "research Europa", "Europa", ["wiki"])
    task.execution_status = "failed"
    task.limitations = "network unreachable"
    tc = build_turn_context("What did you find?", [], [], active_task=task)
    assert "could not be completed" in (tc.direct_local_answer or "").lower()
    assert "network unreachable" in (tc.direct_local_answer or "").lower()


# ===========================================================================
# DOMAIN 9: Audio, VAD, Half-Duplex, Resampling & Meters (Tests 81-90)
# ===========================================================================


def _tone_frame(freq_hz: float, amp: int = 8000, n_samples: int = 480, rate: int = 16000) -> bytes:
    samples = [int(amp * math.sin(2.0 * math.pi * freq_hz * i / rate)) for i in range(n_samples)]
    return struct.pack(f"<{n_samples}h", *samples)


def test_81_vad_calibrates_without_false_triggers():
    vad = SimpleVAD(min_silence_duration_ms=120, min_speech_duration_ms=90)
    quiet = b"\x00\x00" * vad.frame_samples
    for _ in range(10):
        speaking, finished, _ = vad.process_frame(quiet)
        assert speaking is False and finished is False


def test_82_vad_detects_speech_and_endpoints_after_silence():
    vad = SimpleVAD(min_silence_duration_ms=120, min_speech_duration_ms=90)
    quiet = b"\x00\x00" * vad.frame_samples
    voice = _tone_frame(500.0, amp=6000, n_samples=vad.frame_samples)
    for _ in range(10):
        vad.process_frame(quiet)
    for _ in range(5):
        speaking, _, _ = vad.process_frame(voice)
    assert speaking is True
    finished = False
    for _ in range(6):
        _, fin, _ = vad.process_frame(quiet)
        if fin:
            finished = True
            break
    assert finished is True


def test_83_vad_rejects_short_transient_click():
    vad = SimpleVAD(min_silence_duration_ms=120, min_speech_duration_ms=150)
    quiet = b"\x00\x00" * vad.frame_samples
    click = _tone_frame(1000.0, amp=12000, n_samples=vad.frame_samples)
    for _ in range(10):
        vad.process_frame(quiet)
    speaking, finished, _ = vad.process_frame(click)
    assert speaking is False and finished is False


def test_84_vad_reset_clears_state_and_hpf():
    vad = SimpleVAD()
    vad.is_speaking = True
    vad.speech_frame_count = 7
    vad.silence_frame_count = 3
    vad.hpf.x1 = 123.0
    vad.reset()
    assert vad.is_speaking is False
    assert vad.speech_frame_count == 0
    assert vad.silence_frame_count == 0
    assert vad.hpf.x1 == 0.0


def test_85_biquad_hpf_attenuates_dc_and_passes_voice():
    hpf = BiquadHighPass(cutoff_hz=100.0, sample_rate=16000)
    dc = struct.pack("<480h", *([10000] * 480))
    # Run a few frames to settle filter
    out_dc = dc
    for _ in range(5):
        out_dc = hpf.process(dc)
    dc_rms = float(np.std(np.frombuffer(out_dc, dtype=np.int16).astype(np.float64)))
    assert dc_rms < 50.0

    hpf.reset()
    voice = _tone_frame(1000.0, amp=8000, n_samples=480)
    out_v = hpf.process(voice)
    v_rms = float(np.std(np.frombuffer(out_v, dtype=np.int16).astype(np.float64)))
    assert v_rms > 4000.0


def test_86_resample_pcm_edge_cases():
    assert resample_pcm(b"", 16000, 22050) == b""
    same = _tone_frame(440.0, n_samples=100)
    assert resample_pcm(same, 16000, 16000) == same
    up = resample_pcm(same, 16000, 32000)
    assert len(up) == len(same) * 2
    down = resample_pcm(same, 32000, 16000)
    assert len(down) == len(same) // 2


def test_87_half_duplex_blocks_during_playback_cooldown_mute_and_non_auto():
    ctrl = HalfDuplexAudioController(cooldown_seconds=0.1)
    assert ctrl.can_capture() is True
    ctrl.notify_playback_started()
    assert ctrl.can_capture() is False
    ctrl.notify_playback_stopped()
    assert ctrl.can_capture() is False  # in cooldown
    time.sleep(0.12)
    assert ctrl.can_capture() is True
    ctrl.set_muted(True)
    assert ctrl.can_capture() is False
    ctrl.set_muted(False)
    ctrl.set_auto_mode(False)
    assert ctrl.can_capture() is False


def test_88_voice_meter_throttles_decays_and_resets():
    m = VoiceMeterNormalizer(sensitivity=1.0, refresh_hz=10.0)
    ev1 = m.update(rms=400.0, noise_floor=20.0, capturing=True, speech_detected=True, now=1.0)
    assert ev1 is not None and ev1["level"] > 0.2
    assert m.update(rms=400.0, noise_floor=20.0, capturing=True, speech_detected=True, now=1.02) is None
    ev2 = m.update(rms=0.0, noise_floor=20.0, capturing=True, speech_detected=False, now=1.15)
    assert ev2 is not None and 0.0 <= ev2["level"] < ev1["level"]
    r = m.reset()
    assert r["level"] == 0.0 and r["bars"] == 0


def test_89_voice_meter_clamps_extreme_config_bounds():
    m = VoiceMeterNormalizer(sensitivity=999.0, refresh_hz=500.0)
    assert m.sensitivity == 4.0
    assert m.refresh_hz == 20.0
    m.configure(sensitivity=-5.0, refresh_hz=0.1)
    assert m.sensitivity == 0.25
    assert m.refresh_hz == 5.0


def test_90_playback_envelope_meter_immediate_stop():
    pm = PlaybackEnvelopeMeter(refresh_hz=20.0)
    ev = pm.update(0.7, playing=True, now=1.0)
    assert ev is not None and ev["playing"] is True and ev["level"] > 0.1
    stop = pm.update(0.0, playing=False, now=1.01)
    assert stop is not None and stop["playing"] is False and stop["level"] == 0.0


# ===========================================================================
# DOMAIN 10: IndicatorResolver, SpeechNorm, Config & Chat UI (Tests 91-100)
# ===========================================================================


def test_91_indicator_resolver_complete_priority_hierarchy():
    r = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assert r.resolve() == IndicatorState.IDLE
    r.set_mic_state(capturing=True)
    assert r.resolve() == IndicatorState.LISTENING
    r.start_thinking(turn_id=1)
    assert r.resolve() == IndicatorState.THINKING
    r.start_research(task_revision=1, foreground=True, turn_id=1)
    assert r.resolve() == IndicatorState.RESEARCHING
    r.set_user_speech(True)
    assert r.resolve() == IndicatorState.LISTENING
    r.set_speaking(True, turn_id=1)
    assert r.resolve() == IndicatorState.SPEAKING
    r.set_sleeping(True)
    assert r.resolve() == IndicatorState.SLEEPING
    r.set_enabled(False)
    assert r.resolve() == IndicatorState.DISABLED


def test_92_indicator_resolver_silent_chat_clears_sleep_speaking_and_mic():
    r = IndicatorStateResolver(enabled=True, mic_capturing=True)
    r.set_sleeping(True)
    r.set_silent_chat(True)
    assert r.sleeping is False
    assert r.speaking is False
    assert r.mic_capturing is False
    assert r.resolve() == IndicatorState.SILENT_CHAT


def test_93_indicator_resolver_rejects_obsolete_turn_and_revision():
    r = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assert r.start_thinking(turn_id=10) is True
    assert r.end_thinking(turn_id=9) is False
    assert r.resolve() == IndicatorState.THINKING
    assert r.start_research(task_revision=5, foreground=True, turn_id=10) is True
    assert r.end_research(task_revision=4) is False
    assert r.resolve() == IndicatorState.RESEARCHING


def test_94_indicator_resolver_ignores_background_research():
    r = IndicatorStateResolver(enabled=True, mic_capturing=False)
    r.start_thinking(turn_id=1)
    assert r.start_research(task_revision=1, foreground=False, turn_id=1) is False
    assert r.resolve() == IndicatorState.THINKING


def test_95_normalize_spoken_text_strips_markdown_and_bullets():
    raw = "- **Status:** `raw_code()` — check [docs](https://ubuntu.com)!"
    clean = normalize_spoken_text(raw)
    assert "**" not in clean and "`" not in clean and "raw_code" not in clean and "https://" not in clean
    assert "Status:" in clean and "docs!" in clean


def test_96_detect_instruction_leakage_catches_prompt_artifacts():
    assert detect_instruction_leakage("<remote_context>leaked</remote_context>") is True
    assert detect_instruction_leakage("Follow /no_think instructions") is True
    assert detect_instruction_leakage("All systems are operating nominally.") is False


def test_97_finalize_complete_sentences_drops_trailing_fragment():
    text = "All systems are nominal. However, the secondary bus is currently"
    out = finalize_complete_sentences(text)
    assert out == "All systems are nominal."


def test_98_load_config_falls_back_cleanly_on_corrupt_toml(tmp_path):
    bad = tmp_path / "broken.toml"
    bad.write_text("[[[not valid toml ====", encoding="utf-8")
    cfg = load_config(str(bad))
    assert cfg["cli"]["auto_mode"] is True
    assert cfg["engine"]["llm"]["local_port"] == 8336


def test_99_save_config_atomic_preserves_comments_and_other_sections(tmp_path):
    cfg_path = str(tmp_path / "config.toml")
    load_config(cfg_path)
    save_config_atomic({"cli": {"brain_view": "off"}}, config_path=cfg_path)
    raw = Path(cfg_path).read_text(encoding="utf-8")
    assert "# HAL 9000 Inside - Master Configuration" in raw
    reloaded = load_config(cfg_path)
    assert reloaded["cli"]["brain_view"] == "off"
    assert reloaded["engine"]["audio"]["sample_rate"] == 16000


def test_100_markdown_to_pango_escapes_hostile_html_and_formats_safely():
    # GUI uses system python3 with GTK4/PyGObject; verify real markdown_to_pango in that runtime
    import subprocess
    code = (
        "import xml.etree.ElementTree as ET; "
        "from hal9000_inside.gui.silent_chat import markdown_to_pango; "
        "hostile = \"<script>alert('x&y')</script> **bold** *ital* `a < b` https://ubuntu.com\"; "
        "pango = markdown_to_pango(hostile); "
        "ET.fromstring(f'<markup>{pango}</markup>'); "
        "assert '&lt;script&gt;' in pango; "
        "assert '<b>bold</b>' in pango; "
        "assert '<i>ital</i>' in pango; "
        "assert '<tt>a &lt; b</tt>' in pango; "
        "assert '<a href=\"https://ubuntu.com\">https://ubuntu.com</a>' in pango"
    )
    res = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr: {res.stderr}"
