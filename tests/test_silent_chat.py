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
    ack = ctrl.enter(muted=False, mic_enabled=True, ptt_active=True)
    assert ack["silent_chat_active"] is True
    assert ack["audio_disabled"] is True
    assert ctrl.active is True
    assert ctrl.is_audio_locked() is True
    # Stale playback generation is immediately invalidated
    assert ctrl.is_playback_generation_valid(gen0) is False

    # Exit restores exact previous audio configuration
    res = ctrl.exit(enabled=True, sleeping=False)
    assert res["silent_chat_active"] is False
    assert res["restored"] == {"muted": False, "mic_enabled": True, "ptt_active": True}
    assert ctrl.is_audio_locked() is False


def test_silent_chat_respects_intentional_overrides_and_sleep_on_exit():
    ctrl = SilentChatController()
    ctrl.enter(muted=False, mic_enabled=True, ptt_active=True)
    ctrl.record_intentional_override("muted", True)

    res = ctrl.exit(enabled=True, sleeping=True)
    assert res["restored"]["muted"] is True
    assert res["restored"]["mic_enabled"] is True
    # PTT must not re-arm when exiting into sleeping state
    assert res["restored"]["ptt_active"] is False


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
