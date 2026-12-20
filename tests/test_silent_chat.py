"""Isolated unit & IPC tests for HAL 9000 Silent Chat mode and GNOME panel redesign."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from hal9000_inside.indicator_state import IndicatorState, IndicatorStateResolver
from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.ipc.server import IpcServer
from hal9000_inside.silent_chat import DeliveryChannel, SilentChatController


def test_silent_chat_enter_lock_and_restore():
    ctrl = SilentChatController()
    assert ctrl.active is False
    assert ctrl.is_audio_locked() is False
    gen0 = ctrl.generation_id
    assert ctrl.is_playback_generation_valid(gen0) is True

    # Enter Silent Chat preserving custom prior audio settings
    ack = ctrl.enter(muted=False, mic_enabled=True)
    assert ack["silent_chat_active"] is True
    assert ack["audio_disabled"] is True
    assert ctrl.active is True
    assert ctrl.is_audio_locked() is True
    # Stale playback generation is immediately invalidated
    assert ctrl.is_playback_generation_valid(gen0) is False

    # Exit restores exact previous audio configuration
    res = ctrl.exit(enabled=True, sleeping=False)
    assert res["silent_chat_active"] is False
    assert res["restored"] == {"muted": False, "mic_enabled": True}
    assert ctrl.is_audio_locked() is False


def test_silent_chat_respects_intentional_overrides_on_exit():
    ctrl = SilentChatController()
    ctrl.enter(muted=False, mic_enabled=True)
    ctrl.record_intentional_override("muted", True)

    res = ctrl.exit(enabled=True, sleeping=False)
    assert res["restored"]["muted"] is True
    assert res["restored"]["mic_enabled"] is True


def test_silent_chat_startup_mode_never_activates_audio():
    ctrl = SilentChatController(start_active=True)
    assert ctrl.active is True
    assert ctrl.is_audio_locked() is True
    assert ctrl.is_playback_generation_valid(0) is False


def test_indicator_resolver_silent_chat_never_shows_listening_or_speaking():
    r = IndicatorStateResolver(enabled=True, mic_capturing=True)
    r.set_silent_chat(True)
    assert r.resolve() == IndicatorState.SILENT_CHAT

    # Attempting to set speaking or user speech during Silent Chat is suppressed
    r.set_speaking(True, turn_id=1)
    r.set_user_speech(True)
    assert r.resolve() == IndicatorState.SILENT_CHAT

    # Thinking & Researching animations still work during Silent Chat
    r.start_thinking(turn_id=2)
    assert r.resolve() == IndicatorState.THINKING
    r.start_research(task_revision=1, foreground=True, turn_id=2)
    assert r.resolve() == IndicatorState.RESEARCHING
    r.end_research(task_revision=1)
    assert r.resolve() == IndicatorState.THINKING
    r.end_thinking(turn_id=2)
    assert r.resolve() == IndicatorState.SILENT_CHAT

    # Sleeping and Disabled still outrank Silent Chat
    r.set_sleeping(True)
    assert r.resolve() == IndicatorState.SLEEPING
    r.set_enabled(False)
    assert r.resolve() == IndicatorState.DISABLED


@pytest.mark.asyncio
async def test_panel_socket_blocks_chat_text_and_commands(tmp_path: Path):
    srv = IpcServer(
        socket_path=tmp_path / "hal9000.sock",
        panel_socket_path=tmp_path / "hal9000-panel.sock",
        snapshot_provider=lambda: {"status": {"silent_chat_active": True}},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "hal9000-panel.sock"))
        await r.readline()
        await r.readline()

        # Chat text events must NEVER be transmitted over panel socket
        srv.broadcast_event(MessageType.EVT_CHAT_CHUNK, {"chunk": "SECRET"})
        srv.broadcast_event(MessageType.EVT_CHAT_DONE, {"text": "SECRET"})
        srv.broadcast_event(MessageType.EVT_CHAT_MESSAGE, {"text": "SECRET"})
        srv.broadcast_event(MessageType.EVT_STATUS, {"silent_chat_active": True})

        ev = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert ev["type"] == "EVT_STATUS"

        # CMD_SEND_CHAT_MESSAGE is forbidden on telemetry-only panel socket
        w.write(IpcMessage(MessageType.CMD_SEND_CHAT_MESSAGE, {"text": "hi"}).serialize())
        await w.drain()
        err = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert err["type"] == "ERROR"
        assert err["payload"]["error"] == "forbidden_on_panel_socket"

        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()


def test_delivery_channel_enum():
    assert {c.value for c in DeliveryChannel} == {"voice", "text", "partial", "not_delivered"}


@pytest.mark.asyncio
async def test_process_silent_chat_turn_streams_and_persists_turns():
    """Regression test: _process_silent_chat_turn must stream chunks with TurnCancellationScope.is_cancelled
    and persist user + assistant turns via MemoryStore.record_turn (not nonexistent add_turn).
    """
    from types import SimpleNamespace
    from hal9000_inside.assistant import Hal9000Assistant

    recorded_turns = []

    class StrictMemory:
        def start_episode(self, topic_summary=None):
            return "ep_silent_1"

        def record_turn(self, role, content, session_id="default", **kwargs):
            recorded_turns.append({"role": role, "content": content, "session_id": session_id, **kwargs})
            return f"turn_{len(recorded_turns)}"

        def search(self, query, limit=4):
            return []

        def get_recent_turns(self, limit=8):
            return [{"role": t["role"], "content": t["content"]} for t in recorded_turns[-limit:]]

    broadcasts = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, is_amplitude=False):
            broadcasts.append((event_type, payload))

    class FakeRouter:
        async def stream_response(self, messages, max_tokens=256, temperature=0.2, cancel_scope=None):
            for chunk in ("Good afternoon, ", "Dave. ", "I am completely operational."):
                if cancel_scope is not None and cancel_scope.is_cancelled:
                    return
                yield chunk

    assistant = Hal9000Assistant.__new__(Hal9000Assistant)
    assistant._turn_sequence = 0
    assistant._active_chat_cancel_scope = None
    assistant.current_episode_id = None
    assistant.memory = StrictMemory()
    assistant.ipc_server = FakeIpc()
    assistant.retrieval_deadline_ms = 200
    assistant.system_prompt = None
    assistant.context_manager = SimpleNamespace(remote_context="", local_context="")
    assistant.router = FakeRouter()
    assistant.indicator_resolver = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assistant.indicator_resolver.set_silent_chat(True)
    assistant._emit_indicator_status = lambda: None

    await assistant._process_silent_chat_turn("Hello HAL, how are you?", "msg_1")

    chunks = [p["chunk"] for t, p in broadcasts if t == MessageType.EVT_CHAT_CHUNK]
    done_events = [p for t, p in broadcasts if t == MessageType.EVT_CHAT_DONE]

    assert chunks == ["Good afternoon, ", "Dave. ", "I am completely operational."]
    assert len(done_events) == 1
    assert done_events[0]["message_id"] == "msg_1"
    assert done_events[0]["text"] == "Good afternoon, Dave. I am completely operational."
    assert done_events[0]["channel"] == "text"
    assert done_events[0]["cancelled"] is False

    assert len(recorded_turns) == 2
    assert recorded_turns[0]["role"] == "user"
    assert recorded_turns[0]["content"] == "Hello HAL, how are you?"
    assert recorded_turns[1]["role"] == "assistant"
    assert recorded_turns[1]["content"] == "Good afternoon, Dave. I am completely operational."


@pytest.mark.asyncio
async def test_process_silent_chat_turn_honors_cancellation():
    """Verify cancelling _active_chat_cancel_scope stops streaming cleanly with partial delivery."""
    from types import SimpleNamespace
    from hal9000_inside.assistant import Hal9000Assistant

    recorded_turns = []

    class StrictMemory:
        def start_episode(self, topic_summary=None):
            return "ep_silent_2"

        def record_turn(self, role, content, session_id="default", **kwargs):
            recorded_turns.append({"role": role, "content": content, **kwargs})
            return f"turn_{len(recorded_turns)}"

        def search(self, query, limit=4):
            return []

        def get_recent_turns(self, limit=8):
            return [{"role": t["role"], "content": t["content"]} for t in recorded_turns[-limit:]]

    broadcasts = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, is_amplitude=False):
            broadcasts.append((event_type, payload))

    assistant = Hal9000Assistant.__new__(Hal9000Assistant)

    class CancellingRouter:
        async def stream_response(self, messages, max_tokens=256, temperature=0.2, cancel_scope=None):
            yield "First chunk. "
            cancel_scope.cancel("user_cancelled_chat")
            yield "Second chunk should be dropped."

    assistant._turn_sequence = 0
    assistant._active_chat_cancel_scope = None
    assistant.current_episode_id = None
    assistant.memory = StrictMemory()
    assistant.ipc_server = FakeIpc()
    assistant.retrieval_deadline_ms = 200
    assistant.system_prompt = None
    assistant.context_manager = SimpleNamespace(remote_context="", local_context="")
    assistant.router = CancellingRouter()
    assistant.indicator_resolver = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assistant.indicator_resolver.set_silent_chat(True)
    assistant._emit_indicator_status = lambda: None

    await assistant._process_silent_chat_turn("Tell me a long story", "msg_cancel")

    done_events = [p for t, p in broadcasts if t == MessageType.EVT_CHAT_DONE]
    assert len(done_events) == 1
    assert done_events[0]["text"] == "First chunk."
    assert done_events[0]["channel"] == "partial"
    assert done_events[0]["cancelled"] is True


@pytest.mark.asyncio
async def test_two_mode_invariants_silent_chat_vs_vocal_and_enable_disable():
    """Verify the two-mode contract:
    - Entering Silent Chat wakes HAL if sleeping, locks mic off / speaker muted / sleep disabled.
    - Entering Silent Chat is refused when HAL is disabled.
    - Disabling HAL exits Silent Chat and restores audio state cleanly.
    """
    from types import SimpleNamespace
    from hal9000_inside.assistant import Hal9000Assistant
    from hal9000_inside.audio.meter import PlaybackEnvelopeMeter, VoiceMeterNormalizer

    assistant = Hal9000Assistant.__new__(Hal9000Assistant)
    assistant.enabled = True
    assistant.is_sleeping = True
    assistant.mic_enabled = True
    assistant._cancel_current = False
    assistant._user_speaking_now = False
    assistant._last_speech_time = 0.0
    assistant._active_chat_cancel_scope = None
    assistant.silent_chat = SilentChatController()
    assistant.indicator_resolver = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assistant.indicator_resolver.set_sleeping(True)
    assistant.metered_playback = SimpleNamespace(muted=False)
    assistant.tts = SimpleNamespace(cancel=lambda: None)
    assistant.playback = SimpleNamespace(stop=lambda: None)
    assistant.audio_ctrl = SimpleNamespace(notify_playback_stopped=lambda: None, is_playing=False)
    assistant.vad = SimpleNamespace(reset=lambda: None)
    assistant.sleep_manager = SimpleNamespace(request_wake=lambda: None)
    assistant.voice_meter = VoiceMeterNormalizer()
    assistant.playback_meter = PlaybackEnvelopeMeter()
    assistant.ipc_server = None
    assistant.desktop_config = {}
    assistant._get_status_dict = lambda: {
        "enabled": assistant.enabled,
        "is_sleeping": assistant.is_sleeping,
        "silent_chat_active": assistant.silent_chat.active,
        "mic_enabled": assistant.mic_enabled,
        "muted": assistant.metered_playback.muted,
    }
    assistant._emit_indicator_status = lambda: None

    # 1. Entering Silent Chat wakes HAL from sleep and locks mic off + speaker muted
    res_enter = await assistant._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    assert res_enter["silent_chat_active"] is True
    assert assistant.is_sleeping is False
    assert assistant.mic_enabled is False
    assert assistant.metered_playback.muted is True

    # 2. Sleep is locked while in Silent Chat
    res_sleep = await assistant._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SLEEP, {}))
    assert res_sleep["locked"] is True
    assert res_sleep["reason"] == "locked_by_silent_chat"
    assert assistant.is_sleeping is False

    # 3. Disabling HAL (e.g. via F9 / CMD_SET_ENABLED) exits Silent Chat cleanly
    res_disable = await assistant._handle_ipc_command(IpcMessage(MessageType.CMD_SET_ENABLED, {"enabled": False}))
    assert res_disable["enabled"] is False
    assert assistant.silent_chat.active is False

    # 4. Entering Silent Chat is refused while HAL is disabled
    res_enter_disabled = await assistant._handle_ipc_command(IpcMessage(MessageType.CMD_ENTER_SILENT_CHAT, {}))
    assert res_enter_disabled["silent_chat_active"] is False
    assert res_enter_disabled["reason"] == "disabled"


def test_vocal_vs_silent_chat_prompts_are_distinct():
    from hal9000_inside.llm.prompts import (
        DEFAULT_HAL_PERSONA_INSTRUCTIONS,
        DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS,
        build_conversation_messages,
    )

    assert "under 50 words" in DEFAULT_HAL_PERSONA_INSTRUCTIONS
    assert "35 words" not in DEFAULT_HAL_PERSONA_INSTRUCTIONS
    assert "under 50 words" not in DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS
    assert "no artificial word-count limit" in DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS

    vocal_msgs = build_conversation_messages(user_question="Explain Docker.", silent_chat=False)
    chat_msgs = build_conversation_messages(user_question="Explain Docker.", silent_chat=True)
    assert "under 50 words" in vocal_msgs[0]["content"]
    assert "no artificial word-count limit" in chat_msgs[0]["content"]



