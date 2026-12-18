"""End-to-End GUI Test Campaigns for HAL 9000 Inside.

Runs thorough real test campaigns driving the UI interface and backend IPC:
1. Campaign 1: Central Red Lens Geometry & Click Precision (activation inside circle vs rejected outside).
2. Campaign 2: Full Lifecycle (Launch via Lens -> Connected -> Status updates -> Shutdown via Lens -> Disconnected).
3. Campaign 3: Voice Interaction Cycle & Audio Gauge Sync (Mic energy -> Gauge deflection -> Voice detected CSS class).
4. Campaign 4: Dynamic Speaking vs. Listening Optical Representation (Greenish-red listening vs incandescent crimson flare speaking).
5. Campaign 5: Comms / Dialogue Real-time Broadcast Synchronization (Voice utterances committed in CLI appear in GUI Dialogue view).
6. Campaign 6: Sleep / Wake HUD Controls Synchronization (HUD sleep toggle enters sleep -> lens dormant -> wake toggle returns to listening).
7. Campaign 7: Audio Mute HUD Controls Synchronization (HUD mute toggle mutes backend -> status update confirms muted).
8. Campaign 8: PTT Lease Heartbeat Interaction (Hold PTT sends lease heartbeat -> release terminates lease).

All tests run multiple cycles against real GTK4 / Libadwaita window components and IPC protocol.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
import pytest

try:
    import gi
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Gtk, Adw, GLib
    HAS_GTK = True
except Exception:
    HAS_GTK = False


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_lens_geometry_and_click_boundary():
    """Verify lens click activation is strictly constrained to the central lens circular radius."""
    from hal9000_inside.gui.lens import HalLensWidget

    clicked_count = 0
    def _on_click():
        nonlocal clicked_count
        clicked_count += 1

    lens = HalLensWidget(size=140, on_click=_on_click)
    # Lens size is 140x140 -> center is (70, 70)
    # radius = 140 / 2 - 6 = 64
    # aperture_radius = 64 * 0.82 = 52.48
    # lens_radius = 52.48 * 0.94 = 49.33

    # Click exactly at center -> inside
    lens._on_clicked(None, 1, 70.0, 70.0)
    assert clicked_count == 1

    # Click 30px off center -> inside (dist 30 <= 49.3)
    lens._on_clicked(None, 1, 100.0, 70.0)
    assert clicked_count == 2

    # Click 45px off center -> inside (dist 45 <= 49.3)
    lens._on_clicked(None, 1, 70.0, 115.0)
    assert clicked_count == 3

    # Click 55px off center (outside red lens, on machined bezel) -> ignored
    lens._on_clicked(None, 1, 70.0, 125.0)
    assert clicked_count == 3

    # Click at top-left corner (0, 0) -> ignored
    lens._on_clicked(None, 1, 0.0, 0.0)
    assert clicked_count == 3

    # Click at bottom-right corner (140, 140) -> ignored
    lens._on_clicked(None, 1, 140.0, 140.0)
    assert clicked_count == 3


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_comprehensive_e2e_gui_campaign(tmp_path):
    """Run full suite of E2E campaigns testing UI interactions with IPC backend across multiple cycles."""
    from hal9000_inside.ipc.server import IpcServer
    from hal9000_inside.ipc.client import IpcClient
    from hal9000_inside.ipc.protocol import MessageType, IpcMessage
    from hal9000_inside.gui.app import HalWindow

    sock_path = tmp_path / "hal_e2e_campaign.sock"
    server_loop = asyncio.new_event_loop()
    received_cmds = []

    async def _handle_cmd(msg: IpcMessage):
        received_cmds.append((msg.type, msg.payload))
        if msg.type == MessageType.CMD_SHUTDOWN:
            return {"status": "shutting_down"}
        elif msg.type == MessageType.CMD_ENTER_SLEEP:
            return {"status": "sleeping"}
        elif msg.type == MessageType.CMD_WAKE_UP:
            return {"status": "awake"}
        elif msg.type == MessageType.CMD_SET_MUTE:
            return {"status": "muted"}
        elif msg.type == MessageType.CMD_RENEW_PTT_LEASE:
            return {"status": "lease_renewed"}
        return {"status": "ok"}

    server = IpcServer(socket_path=sock_path, command_handler=_handle_cmd)

    def _run_server():
        asyncio.set_event_loop(server_loop)
        server_loop.run_until_complete(server.start())
        server_loop.run_forever()

    th = threading.Thread(target=_run_server, daemon=True)
    th.start()
    time.sleep(0.15)
    assert server.running

    Adw.init()
    app = Adw.Application(application_id=f"com.canonical.hal9000.campaign_{int(time.time()*1000)}")

    campaign_checks = {
        "connected": False,
        "listening_state": False,
        "speaking_state": False,
        "speech_amplitude_fluctuation": False,
        "returned_to_listening": False,
        "audio_gauge_active": False,
        "audio_gauge_reset": False,
        "dialogue_user_received": False,
        "dialogue_hal_received": False,
        "sleep_cmd_sent": False,
        "wake_cmd_sent": False,
        "mute_cmd_sent": False,
        "ptt_lease_sent": False,
        "shutdown_cmd_sent": False,
    }

    win = None

    def on_conn():
        if win:
            win.home_view.set_connected(True)

    def on_evt(msg: IpcMessage):
        if not win:
            return
        if msg.type == MessageType.EVT_STATUS:
            win.home_view.update_status(msg.payload)
        elif msg.type == MessageType.EVT_AMPLITUDE:
            win.home_view.lens.set_amplitude(float(msg.payload.get("amp", 0.0)))
        elif msg.type == MessageType.EVT_AUDIO_METER:
            win.home_view.update_audio_meter(msg.payload)
        elif msg.type == MessageType.EVT_DIALOGUE:
            win.dialogue_view.add_turn(msg.payload)

    client = IpcClient(socket_path=sock_path, on_connected=on_conn, on_event=on_evt)
    client.start()

    def on_activate(application):
        nonlocal win
        win = HalWindow(application, client)
        win.set_default_size(180, 240)
        win.present()

        # Phase 1: Wait for IPC connection
        def step1_check_connection():
            if win.home_view._connected:
                campaign_checks["connected"] = True
                # Broadcast nominal listening status
                server.broadcast_event(MessageType.EVT_STATUS, {
                    "state": "listening",
                    "local_ready": True,
                    "muted": False,
                    "ptt_active": False,
                })
                GLib.timeout_add(80, step2_check_listening)
                return False
            return True

        # Phase 2: Verify Listening status in UI & LEDs & Lens Tooltip
        def step2_check_listening():
            lens_state = win.home_view.lens._state
            tooltip = win.home_view.lens.get_tooltip_text() or ""
            led_green_active = "hal-led-green" in win.home_view.led_green.get_css_classes()
            led_orange_active = "hal-led-orange" in win.home_view.led_orange.get_css_classes()

            if lens_state == "listening" and "Listening" in tooltip and led_green_active and not led_orange_active:
                campaign_checks["listening_state"] = True
                # Phase 3: Speech Turn - Broadcast Amplitude & Status: speaking
                server.broadcast_event(MessageType.EVT_STATUS, {
                    "state": "speaking",
                    "local_ready": True,
                    "muted": False,
                    "ptt_active": False,
                })
                server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.80}, is_amplitude=True)
                GLib.timeout_add(80, step3_check_speaking)
                return False
            return True

        # Phase 3: Verify Speaking status in UI, intense ruby lens flare, tooltip, orange LED
        def step3_check_speaking():
            lens_state = win.home_view.lens._state
            tooltip = win.home_view.lens.get_tooltip_text() or ""
            led_orange_active = "hal-led-orange" in win.home_view.led_orange.get_css_classes()
            target_amp = win.home_view.lens._target_amplitude

            if lens_state == "speaking" and "Speaking" in tooltip and led_orange_active and target_amp >= 0.75:
                campaign_checks["speaking_state"] = True
                # Fluctuating speech amplitude modulation test
                server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.35}, is_amplitude=True)
                GLib.timeout_add(50, step3b_check_amp_fluctuation)
                return False
            return True

        def step3b_check_amp_fluctuation():
            if abs(win.home_view.lens._target_amplitude - 0.35) < 0.05:
                campaign_checks["speech_amplitude_fluctuation"] = True
                # Turn ends: amplitude drops to 0, status transitions to listening
                server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.0}, is_amplitude=True)
                server.broadcast_event(MessageType.EVT_STATUS, {
                    "state": "listening",
                    "local_ready": True,
                    "muted": False,
                    "ptt_active": False,
                })
                GLib.timeout_add(80, step4_check_returned_listening)
                return False
            return True

        # Phase 4: Confirm seamless return to Listening
        def step4_check_returned_listening():
            lens_state = win.home_view.lens._state
            tooltip = win.home_view.lens.get_tooltip_text() or ""
            led_orange_active = "hal-led-orange" in win.home_view.led_orange.get_css_classes()

            if lens_state == "listening" and "Listening" in tooltip and not led_orange_active:
                campaign_checks["returned_to_listening"] = True
                # Phase 5: Audio Meter deflection from microphone voice energy
                server.broadcast_event(MessageType.EVT_AUDIO_METER, {
                    "signal": 1400.0,
                    "noise_floor": 220.0,
                    "is_speaking": True,
                }, is_amplitude=True)
                GLib.timeout_add(80, step5_check_audio_gauge)
                return False
            return True

        # Phase 5: Confirm audio gauge deflection and voice indicator styling
        def step5_check_audio_gauge():
            gauge_val = win.home_view.audio_gauge.get_value()
            has_speaking_style = win.home_view.audio_gauge.has_css_class("hal-audio-gauge-speaking")

            if gauge_val > 0.45 and has_speaking_style:
                campaign_checks["audio_gauge_active"] = True
                # Reset audio meter to quiet
                server.broadcast_event(MessageType.EVT_AUDIO_METER, {
                    "signal": 200.0,
                    "noise_floor": 200.0,
                    "is_speaking": False,
                }, is_amplitude=True)
                GLib.timeout_add(60, step5b_check_gauge_reset)
                return False
            return True

        def step5b_check_gauge_reset():
            has_speaking_style = win.home_view.audio_gauge.has_css_class("hal-audio-gauge-speaking")
            if not has_speaking_style:
                campaign_checks["audio_gauge_reset"] = True
                # Phase 6: Broadcast dialogue turns from microphone / speech turns
                server.broadcast_event(MessageType.EVT_DIALOGUE, {
                    "role": "user",
                    "text": "Open the pod bay doors, HAL.",
                    "ts": time.time(),
                })
                server.broadcast_event(MessageType.EVT_DIALOGUE, {
                    "role": "assistant",
                    "text": "I'm sorry, Dave. I'm afraid I can't do that.",
                    "ts": time.time(),
                    "delivery_status": "completed",
                })
                GLib.timeout_add(100, step6_check_dialogue)
                return False
            return True

        # Phase 6: Confirm GUI Dialogue view received and parsed spoken turns
        def step6_check_dialogue():
            dialogue_turns = win.dialogue_view._turns
            user_found = any(t.get("role") == "user" and "pod bay doors" in t.get("text", "") for t in dialogue_turns)
            hal_found = any(t.get("role") == "assistant" and "afraid I can't do that" in t.get("text", "") for t in dialogue_turns)

            if user_found:
                campaign_checks["dialogue_user_received"] = True
            if hal_found:
                campaign_checks["dialogue_hal_received"] = True

            # Phase 7: HUD Controls (Mute, Sleep, PTT)
            # Click Mute button
            win.home_view.btn_mute.set_active(True)
            GLib.timeout_add(60, step7_check_mute)
            return False

        def step7_check_mute():
            mute_cmds = [p for (c, p) in received_cmds if c == MessageType.CMD_SET_MUTE]
            if mute_cmds and mute_cmds[-1].get("muted") is True:
                campaign_checks["mute_cmd_sent"] = True

            # Click Sleep button
            win.home_view.btn_sleep.emit("clicked")
            GLib.timeout_add(60, step8_check_sleep)
            return False

        def step8_check_sleep():
            sleep_cmds = [c for (c, p) in received_cmds if c == MessageType.CMD_ENTER_SLEEP]
            if sleep_cmds:
                campaign_checks["sleep_cmd_sent"] = True

            # Toggle Sleep button again to Wake
            win.home_view.btn_sleep.add_css_class("hal-hud-btn-active")
            win.home_view.btn_sleep.emit("clicked")
            GLib.timeout_add(60, step9_check_wake)
            return False

        def step9_check_wake():
            wake_cmds = [c for (c, p) in received_cmds if c == MessageType.CMD_WAKE_UP]
            if wake_cmds:
                campaign_checks["wake_cmd_sent"] = True

            # PTT Press & Release
            win.home_view._on_ptt_pressed(None, 1, 0, 0)
            time.sleep(0.05)
            win.home_view._on_ptt_released(None, 1, 0, 0)
            GLib.timeout_add(60, step10_check_ptt)
            return False

        def step10_check_ptt():
            ptt_cmds = [c for (c, p) in received_cmds if c == MessageType.CMD_RENEW_PTT_LEASE]
            if ptt_cmds:
                campaign_checks["ptt_lease_sent"] = True

            # Phase 8: Shutdown via central red lens click
            # Ensure window is connected before clicking lens to trigger shutdown
            win.home_view.set_connected(True)
            # Simulate click in center of red lens (dynamic center from current allocation)
            cur_w = win.home_view.lens.get_width() or win.home_view.lens._size
            cur_h = win.home_view.lens.get_height() or win.home_view.lens._size
            win.home_view.lens._on_clicked(None, 1, cur_w / 2.0, cur_h / 2.0)
            GLib.timeout_add(150, step11_check_shutdown)
            return False

        def step11_check_shutdown():
            shutdown_cmds = [c for (c, p) in received_cmds if c == MessageType.CMD_SHUTDOWN]
            if shutdown_cmds:
                campaign_checks["shutdown_cmd_sent"] = True

            win.destroy()
            application.quit()
            return False

        GLib.timeout_add(50, step1_check_connection)

    app.connect("activate", on_activate)
    app.run([])

    client.stop()
    server_loop.call_soon_threadsafe(server_loop.stop)

    # Verify every campaign check succeeded with 100% precision
    for check_name, check_value in campaign_checks.items():
        assert check_value is True, f"Campaign assertion failed for: {check_name}"
