"""Automated unit and IPC integration tests for HAL 9000 GNOME top-bar integration."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from hal9000_inside.audio.meter import VoiceMeterNormalizer
from hal9000_inside.config import get_default_config
from hal9000_inside.desktop_integration import sync_autostart_entry
from hal9000_inside.health import compute_health_summary
from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.ipc.server import IpcServer


# ---------------------------------------------------------------------------
# 1. VoiceMeterNormalizer tests
# ---------------------------------------------------------------------------


def test_voice_meter_attack_decay_and_reset():
    meter = VoiceMeterNormalizer(sensitivity=1.0, refresh_hz=12)

    # First high RMS sample: fast attack should jump sharply
    ev1 = meter.update(
        rms=250.0,
        noise_floor=20.0,
        capturing=True,
        ptt_ready=False,
        speech_detected=True,
        now=1.0,
    )
    assert ev1 is not None
    assert ev1["bars"] >= 3
    assert ev1["capturing"] is True
    assert ev1["speech_detected"] is True
    assert ev1["ptt_ready"] is False
    peak = ev1["level"]

    # Next sample within 1/12s window should be throttled
    assert meter.update(
        rms=0.0,
        noise_floor=20.0,
        capturing=True,
        ptt_ready=False,
        speech_detected=False,
        now=1.02,
    ) is None

    # After interval with silence: slower decay (should not drop to 0 in one frame)
    ev2 = meter.update(
        rms=0.0,
        noise_floor=20.0,
        capturing=True,
        ptt_ready=False,
        speech_detected=False,
        now=1.10,
    )
    assert ev2 is not None
    assert 0.0 < ev2["level"] < peak

    # Reset zeroes everything immediately
    reset_ev = meter.reset()
    assert reset_ev["level"] == 0.0
    assert reset_ev["bars"] == 0
    assert reset_ev["capturing"] is False
    assert reset_ev["speech_detected"] is False


def test_voice_meter_sensitivity_and_cadence():
    meter = VoiceMeterNormalizer(sensitivity=0.5, refresh_hz=10)
    ev_low = meter.update(
        rms=60.0,
        noise_floor=20.0,
        capturing=True,
        ptt_ready=False,
        speech_detected=False,
        now=10.0,
    )
    assert ev_low is not None

    meter.configure(sensitivity=3.0, refresh_hz=15)
    ev_high = meter.update(
        rms=60.0,
        noise_floor=20.0,
        capturing=True,
        ptt_ready=False,
        speech_detected=False,
        now=10.1,
    )
    assert ev_high is not None
    assert ev_high["level"] > ev_low["level"]


# ---------------------------------------------------------------------------
# 2. Health summary tests
# ---------------------------------------------------------------------------


def _make_fake_assistant(
    *,
    local_ok: bool = True,
    remote_client: object | None = object(),
    remote_ok: bool = True,
    stt_ok: bool = True,
    tts_ok: bool = True,
    mem_ok: bool = True,
    ipc_ok: bool = True,
):
    local_llm = SimpleNamespace(model="gemma4-e4b", base_url="http://localhost:8336/v1") if local_ok else None
    if remote_client is not None:
        remote_llm = SimpleNamespace(model="gemini-4-neon", is_configured=True)
    else:
        remote_llm = None

    return SimpleNamespace(
        local_only=remote_client is None,
        local_server=SimpleNamespace(is_running=local_ok),
        router=SimpleNamespace(
            local_client=local_llm,
            remote_client=remote_llm,
            connectivity=SimpleNamespace(is_connected=remote_ok),
            is_remote_unreachable=not remote_ok,
        ),
        adapter=SimpleNamespace(_onnx=object()) if stt_ok else None,
        tts=SimpleNamespace(_voice=object()) if tts_ok else None,
        memory=object() if mem_ok else None,
        ipc_server=SimpleNamespace(running=ipc_ok),
        interoception=SimpleNamespace(last_error=None),
        enabled=True,
        is_sleeping=False,
    )


def test_health_summary_healthy_and_intentional_offline():
    # Fully online healthy
    h1 = compute_health_summary(_make_fake_assistant(remote_client=object(), remote_ok=True))
    assert h1["overall"] == "healthy"
    assert h1["subsystems"]["local_inference"]["status"] == "healthy"
    assert h1["subsystems"]["remote_inference"]["status"] == "healthy"

    # Intentional local-only (remote_client is None): NOT a failure!
    h2 = compute_health_summary(_make_fake_assistant(remote_client=None))
    assert h2["overall"] == "healthy"
    assert h2["subsystems"]["remote_inference"]["status"] == "offline_intentional"


def test_health_summary_degraded_and_failed():
    # Remote degraded -> overall degraded
    h_deg = compute_health_summary(_make_fake_assistant(remote_ok=False))
    assert h_deg["overall"] == "degraded"
    assert h_deg["subsystems"]["remote_inference"]["status"] == "degraded"

    # Local inference down -> overall failed
    h_fail = compute_health_summary(_make_fake_assistant(local_ok=False))
    assert h_fail["overall"] == "failed"
    assert h_fail["subsystems"]["local_inference"]["status"] == "failed"


# ---------------------------------------------------------------------------
# 3. Desktop autostart & config defaults
# ---------------------------------------------------------------------------


def test_desktop_config_defaults():
    cfg = get_default_config()
    assert "desktop" in cfg
    d = cfg["desktop"]
    assert d["top_bar_enabled"] is True
    assert d["startup_mode"] == "active"
    assert 5 <= d["meter_refresh_hz"] <= 20


def test_autostart_entry_create_and_remove(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    entry = tmp_path / "autostart" / "hal9000-inside.desktop"
    p = sync_autostart_entry(enabled=True, startup_mode="sleeping")
    assert p == entry
    assert entry.is_file()
    text = entry.read_text(encoding="utf-8")
    assert "--startup-mode sleeping" in text

    sync_autostart_entry(enabled=False, startup_mode="active")
    assert not entry.exists()


# ---------------------------------------------------------------------------
# 4. Telemetry-only panel IPC socket & state transitions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_panel_ipc_privacy_and_state_matrix(tmp_path: Path):
    main_sock = tmp_path / "hal9000.sock"
    panel_sock = tmp_path / "hal9000-panel.sock"

    state = {
        "enabled": True,
        "is_muted": False,
        "mic_enabled": True,
        "ptt_active": False,
        "is_sleeping": False,
        "health": {"overall": "healthy", "subsystems": {}},
    }

    def snapshot_provider():
        return {
            "status": dict(state),
            "dialogue_history": [{"speaker": "user", "text": "SECRET_CONVERSATION"}],
            "mind_history": [{"text": "SECRET_THOUGHT"}],
            "dream_history": [{"text": "SECRET_DREAM"}],
        }

    def command_handler(msg: IpcMessage):
        t = msg.type
        p = msg.payload
        if t == MessageType.CMD_SET_ENABLED.value:
            state["enabled"] = bool(p.get("enabled"))
        elif t == MessageType.CMD_SET_MIC_ENABLED.value:
            state["mic_enabled"] = bool(p.get("enabled"))
        elif t == MessageType.CMD_SET_MUTE.value:
            state["is_muted"] = bool(p.get("muted"))
        elif t == MessageType.CMD_ENTER_SLEEP.value:
            state["is_sleeping"] = True
        elif t == MessageType.CMD_WAKE_UP.value:
            state["is_sleeping"] = False
        elif t == MessageType.CMD_TOGGLE_PTT.value:
            state["ptt_active"] = bool(p.get("active", not state["ptt_active"]))
        return {"status": dict(state)}

    server = IpcServer(
        socket_path=main_sock,
        panel_socket_path=panel_sock,
        snapshot_provider=snapshot_provider,
        command_handler=command_handler,
    )
    await server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(panel_sock))

        # 1. Handshake & filtered snapshot
        hs = json.loads((await asyncio.wait_for(reader.readline(), 2.0)).decode())
        assert hs["type"] == "HANDSHAKE"
        assert hs["payload"]["telemetry_only"] is True

        snap = json.loads((await asyncio.wait_for(reader.readline(), 2.0)).decode())
        assert snap["type"] == "SNAPSHOT"
        assert "status" in snap["payload"]
        assert "dialogue_history" not in snap["payload"]
        assert "mind_history" not in snap["payload"]
        assert "dream_history" not in snap["payload"]

        # 2. Private events MUST NOT reach panel socket; telemetry events MUST
        server.broadcast_event(MessageType.EVT_DIALOGUE, {"text": "PRIVATE"})
        server.broadcast_event(MessageType.EVT_MIND, {"text": "PRIVATE"})
        server.broadcast_event(MessageType.EVT_DREAM, {"text": "PRIVATE"})
        server.broadcast_event(MessageType.EVT_AMPLITUDE, {"level": 0.9}, is_amplitude=True)
        server.broadcast_event(
            MessageType.EVT_AUDIO_METER,
            {"level": 0.42, "bars": 2, "mic_active": True, "speech_detected": False},
            is_amplitude=True,
        )

        ev = json.loads((await asyncio.wait_for(reader.readline(), 2.0)).decode())
        assert ev["type"] == "EVT_AUDIO_METER"
        assert ev["payload"]["bars"] == 2

        # 3. Forbidden command on panel socket is rejected
        cmd_cfg = IpcMessage(MessageType.CMD_GET_CONFIG, {})
        writer.write(cmd_cfg.serialize())
        await writer.drain()
        err = json.loads((await asyncio.wait_for(reader.readline(), 2.0)).decode())
        assert err["type"] == "ERROR"
        assert err["payload"]["error"] == "forbidden_on_panel_socket"

        # 4. Rapid state-matrix toggling (enabled, mute, mic, sleep, wake, ptt)
        transitions = [
            (MessageType.CMD_SET_ENABLED, {"enabled": False}, "enabled", False),
            (MessageType.CMD_SET_MUTE, {"muted": True}, "is_muted", True),
            (MessageType.CMD_SET_MIC_ENABLED, {"enabled": False}, "mic_enabled", False),
            (MessageType.CMD_ENTER_SLEEP, {}, "is_sleeping", True),
            (MessageType.CMD_WAKE_UP, {}, "is_sleeping", False),
            (MessageType.CMD_TOGGLE_PTT, {"active": True}, "ptt_active", True),
            (MessageType.CMD_SET_ENABLED, {"enabled": True}, "enabled", True),
            (MessageType.CMD_SET_MIC_ENABLED, {"enabled": True}, "mic_enabled", True),
            (MessageType.CMD_SET_MUTE, {"muted": False}, "is_muted", False),
        ]
        for msg_type, payload, field, expected in transitions:
            writer.write(IpcMessage(msg_type, payload).serialize())
            await writer.drain()
            ack = json.loads((await asyncio.wait_for(reader.readline(), 2.0)).decode())
            assert ack["type"] == "ACK"
            assert ack["payload"]["status"][field] is expected

        writer.close()
        await writer.wait_closed()
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# 5. GNOME extension bundle integrity
# ---------------------------------------------------------------------------


def test_gnome_extension_bundle_integrity():
    ext_dir = Path(__file__).resolve().parent.parent / "gnome-extension" / "hal9000@canonical.com"
    meta = json.loads((ext_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["uuid"] == "hal9000@canonical.com"
    assert "50" in meta["shell-version"]

    js_src = (ext_dir / "extension.js").read_text(encoding="utf-8")
    referenced_svgs = set(re.findall(r"hal-[a-z0-9-]+\.svg", js_src))
    assert len(referenced_svgs) >= 10
    for svg_name in referenced_svgs:
        svg_path = ext_dir / "icons" / svg_name
        assert svg_path.is_file(), f"Missing SVG icon: {svg_name}"
        content = svg_path.read_text(encoding="utf-8")
        assert "<svg" in content
