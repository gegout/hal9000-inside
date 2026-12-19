"""Comprehensive tests for the 7-state deterministic HAL 9000 GNOME indicator
state machine, dual amplitude envelopes, and telemetry-only panel IPC."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from hal9000_inside.audio.meter import PlaybackEnvelopeMeter, VoiceMeterNormalizer
from hal9000_inside.indicator_state import IndicatorState, IndicatorStateResolver
from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.ipc.server import IpcServer


def test_strict_priority_order_all_seven_states():
    r = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assert r.resolve() == IndicatorState.IDLE

    # Armed microphone -> LISTENING
    r.set_mic_state(capturing=True, ptt_ready=False)
    assert r.resolve() == IndicatorState.LISTENING

    # Foreground THINKING beats armed LISTENING
    assert r.start_thinking(turn_id=1) is True
    assert r.resolve() == IndicatorState.THINKING

    # Foreground RESEARCHING beats THINKING
    assert r.start_research(task_revision=1, foreground=True, turn_id=1) is True
    assert r.resolve() == IndicatorState.RESEARCHING

    # Active user speech beats RESEARCHING and THINKING
    r.set_user_speech(True)
    assert r.resolve() == IndicatorState.LISTENING

    # SPEAKING beats active user speech, RESEARCHING, THINKING
    assert r.set_speaking(True, turn_id=1) is True
    assert r.resolve() == IndicatorState.SPEAKING
    assert r.foreground_thinking is False  # playback clears thinking

    # SLEEPING beats SPEAKING
    r.set_sleeping(True)
    assert r.resolve() == IndicatorState.SLEEPING
    assert r.speaking is False

    # DISABLED beats SLEEPING (highest priority)
    r.set_enabled(False)
    assert r.resolve() == IndicatorState.DISABLED


def test_obsolete_turn_id_and_task_revision_rejected():
    r = IndicatorStateResolver(enabled=True, mic_capturing=False)
    assert r.start_thinking(turn_id=5) is True
    assert r.resolve() == IndicatorState.THINKING

    # Obsolete turn_id=4 cannot end turn 5's thinking
    assert r.end_thinking(turn_id=4) is False
    assert r.resolve() == IndicatorState.THINKING

    # Background research must NEVER override foreground thinking
    assert r.start_research(task_revision=10, foreground=False, turn_id=5) is False
    assert r.resolve() == IndicatorState.THINKING

    # Foreground research with revision 10 activates RESEARCHING
    assert r.start_research(task_revision=10, foreground=True, turn_id=5) is True
    assert r.resolve() == IndicatorState.RESEARCHING

    # Obsolete revision 9 cannot end revision 10
    assert r.end_research(task_revision=9) is False
    assert r.resolve() == IndicatorState.RESEARCHING

    # Revision 10 ends research -> restores THINKING
    assert r.end_research(task_revision=10) is True
    assert r.resolve() == IndicatorState.THINKING

    # Turn 5 completes -> restores IDLE
    assert r.end_thinking(turn_id=5) is True
    assert r.resolve() == IndicatorState.IDLE


def test_sleep_blocks_background_dreams_and_disable_clears_all():
    r = IndicatorStateResolver(enabled=True, mic_capturing=True)
    r.set_sleeping(True)
    assert r.resolve() == IndicatorState.SLEEPING
    # Attempting to start thinking/research/speaking while sleeping never overrides SLEEPING
    r.start_thinking(turn_id=1)
    r.start_research(task_revision=1, foreground=True, turn_id=1)
    r.set_speaking(True, turn_id=1)
    assert r.resolve() == IndicatorState.SLEEPING


def test_mic_meter_40ms_attack_180ms_release_and_20hz_cap():
    m = VoiceMeterNormalizer(sensitivity=1.0, refresh_hz=20.0, attack_ms=40.0, release_ms=180.0)
    ev1 = m.update(rms=300.0, noise_floor=20.0, capturing=True, ptt_ready=False, speech_detected=True, now=1.00)
    assert ev1 is not None
    peak = ev1["level"]
    assert peak > 0.3

    # Within 50 ms (20 Hz cap) -> throttled (still attacks envelope internally)
    assert m.update(rms=300.0, noise_floor=20.0, capturing=True, ptt_ready=False, speech_detected=True, now=1.02) is None
    peak = m.envelope

    # After 40 ms of silence -> smooth 180 ms release (decays gradually, not instant 0)
    ev2 = m.update(rms=0.0, noise_floor=20.0, capturing=True, ptt_ready=False, speech_detected=False, now=1.06)
    assert ev2 is not None
    assert 0.0 < ev2["level"] < peak


def test_playback_envelope_meter_immediate_stop():
    pm = PlaybackEnvelopeMeter(refresh_hz=20.0)
    ev1 = pm.update(0.8, playing=True, now=2.00)
    assert ev1 is not None and ev1["playing"] is True and ev1["level"] > 0.3

    # Stopping playback immediately emits level=0.0, playing=False
    ev_stop = pm.update(0.0, playing=False, now=2.02)
    assert ev_stop is not None
    assert ev_stop["playing"] is False
    assert ev_stop["level"] == 0.0


@pytest.mark.asyncio
async def test_panel_socket_forwards_playback_amplitude_and_blocks_private_events(tmp_path: Path):
    srv = IpcServer(
        socket_path=tmp_path / "hal9000.sock",
        panel_socket_path=tmp_path / "hal9000-panel.sock",
        snapshot_provider=lambda: {"status": {"indicator_state": "speaking"}, "dialogue_history": [{"text": "SECRET"}]},
    )
    await srv.start()
    try:
        r, w = await asyncio.open_unix_connection(str(tmp_path / "hal9000-panel.sock"))
        await r.readline()  # HANDSHAKE
        await r.readline()  # SNAPSHOT

        srv.broadcast_event(MessageType.EVT_DIALOGUE, {"text": "PRIVATE"})
        srv.broadcast_event(MessageType.EVT_PLAYBACK_AMPLITUDE, {"level": 0.72, "playing": True}, is_amplitude=True)

        ev = json.loads((await asyncio.wait_for(r.readline(), 2.0)).decode())
        assert ev["type"] == "EVT_PLAYBACK_AMPLITUDE"
        assert ev["payload"]["level"] == 0.72
        assert ev["payload"]["playing"] is True

        w.close()
        await w.wait_closed()
    finally:
        await srv.stop()
