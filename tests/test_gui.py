"""Tests for GTK4 & Libadwaita HAL 9000 GUI components."""

import sys
import os
import pytest

# Check if PyGObject and GTK are available
try:
    import gi
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Gtk, Adw, Graphene
    HAS_GTK = True
except Exception:
    HAS_GTK = False


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_gtk_lens_widget_instantiation():
    from hal9000_inside.gui.lens import HalLensWidget
    clicked = []
    lens = HalLensWidget(size=120, on_click=lambda: clicked.append(True))
    assert lens is not None
    lens.set_amplitude(0.5)
    assert lens._target_amplitude == 0.5
    lens.set_state("speaking")
    assert lens._state == "speaking"
    lens.set_state("disconnected")
    assert lens._state == "disconnected"

    # Simulate click at center (60, 60) -> strictly inside lens circle
    lens._on_clicked(None, 1, 60, 60)
    assert len(clicked) == 1

    # Simulate click outside lens radius (e.g. corner at 0, 0) -> should be ignored
    lens._on_clicked(None, 1, 0, 0)
    assert len(clicked) == 1


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_gtk_views_instantiation():
    from hal9000_inside.gui.home import HomeView
    from hal9000_inside.gui.dialogue import DialogueView
    from hal9000_inside.gui.mind import MindView
    from hal9000_inside.gui.dreams import DreamsView
    from hal9000_inside.gui.settings import SettingsView

    cmds = []
    def _mock_cmd(c, p):
        cmds.append((c, p))

    home = HomeView(send_cmd=_mock_cmd)
    assert home is not None
    home.set_connected(True)
    home.update_status({"state": "idle", "local_ready": True, "engine": "intel-gpu"})
    home.update_mood({"mood": "nominal", "cpu_load": 0.15, "mem_pressure": 0.0})

    dialogue = DialogueView(send_cmd=_mock_cmd)
    dialogue.add_turn({
        "role": "assistant",
        "text": "Good afternoon, Dave.",
        "delivery_status": "completed",
    })

    mind = MindView(send_cmd=_mock_cmd)
    mind.add_event({
        "event": "SECOND_THOUGHT",
        "decision": "monitor",
        "action": "standby",
        "confidence": 0.98,
        "summary": "Internal systems nominal.",
    })

    dreams = DreamsView(send_cmd=_mock_cmd)
    dreams.add_sleep_session({
        "duration_seconds": 120.0,
        "tokens_used": 450,
        "web_fetches_used": 2,
        "notes_added": 3,
        "questions_explored": ["How does gravity bend light?"],
    })

    settings = SettingsView()
    assert settings is not None


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_gtk_window_snapshot_rendering(tmp_path):
    from gi.repository import GLib
    from hal9000_inside.gui.app import HalWindow
    from hal9000_inside.ipc.client import IpcClient

    Adw.init()
    app = Adw.Application(application_id="com.canonical.hal9000.inside.test")
    client = IpcClient()
    out_png = str(tmp_path / "test_gui_render.png")

    def on_activate(application):
        win = HalWindow(application, client)
        win.set_default_size(420, 560)
        win.present()
        win.home_view.set_connected(True)
        win.home_view.lens.set_amplitude(0.4)

        def do_snapshot():
            paintable = Gtk.WidgetPaintable.new(win)
            snapshot = Gtk.Snapshot()
            paintable.snapshot(snapshot, 420, 560)
            node = snapshot.to_node()
            assert node is not None
            renderer = win.get_native().get_renderer()
            rect = Graphene.Rect()
            rect.init(0, 0, 420, 560)
            texture = renderer.render_texture(node, rect)
            texture.save_to_png(out_png)
            win.destroy()
            application.quit()
            return False

        GLib.idle_add(do_snapshot)

    app.connect("activate", on_activate)
    app.run([])

    assert os.path.exists(out_png)
    assert os.path.getsize(out_png) > 1000


@pytest.mark.skipif(not HAS_GTK, reason="PyGObject/GTK4/libadwaita not available in current python")
def test_gtk_gui_real_e2e_listening_and_speaking(tmp_path):
    """Real end-to-end test connecting GUI to IpcServer and verifying state & lens transitions."""
    import asyncio
    import threading
    import time
    from gi.repository import GLib
    from hal9000_inside.ipc.server import IpcServer
    from hal9000_inside.ipc.protocol import MessageType
    from hal9000_inside.gui.app import HalWindow
    from hal9000_inside.ipc.client import IpcClient

    sock_path = tmp_path / "test_hal_e2e.sock"
    server = IpcServer(socket_path=sock_path)

    server_loop = asyncio.new_event_loop()
    def _run_server():
        asyncio.set_event_loop(server_loop)
        server_loop.run_until_complete(server.start())
        server_loop.run_forever()

    th = threading.Thread(target=_run_server, daemon=True)
    th.start()
    time.sleep(0.15)
    assert server.running

    Adw.init()
    app = Adw.Application(application_id=f"com.canonical.hal9000.inside.test_e2e_{int(time.time()*1000)}")

    win = None
    test_results = {"connected": False, "listening": False, "speaking": False, "returned": False, "gauge": False}

    def on_conn():
        if win:
            win.home_view.set_connected(True)

    def on_evt(msg):
        if not win:
            return
        if msg.type == MessageType.EVT_AMPLITUDE:
            win.home_view.lens.set_amplitude(float(msg.payload.get("amp", 0.0)))
        elif msg.type == MessageType.EVT_STATUS:
            win.home_view.update_status(msg.payload)
        elif msg.type == MessageType.EVT_AUDIO_METER:
            win.home_view.update_audio_meter(msg.payload)

    client = IpcClient(socket_path=sock_path, on_connected=on_conn, on_event=on_evt)
    client.start()

    def on_activate(application):
        nonlocal win
        win = HalWindow(application, client)
        win.set_default_size(420, 560)
        win.present()

        def check_connected():
            if win.home_view._connected:
                test_results["connected"] = True
                # Step 1: EVT_STATUS listening
                server.broadcast_event(MessageType.EVT_STATUS, {
                    "state": "listening",
                    "local_ready": True,
                    "muted": False,
                    "ptt_active": False,
                })
                GLib.timeout_add(100, check_listening)
                return False
            return True

        def check_listening():
            if win.home_view.lens._state == "listening":
                test_results["listening"] = True
                # Step 2: EVT_AMPLITUDE speaking flare
                server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.85}, is_amplitude=True)
                GLib.timeout_add(100, check_speaking)
                return False
            return True

        def check_speaking():
            if win.home_view.lens._state == "speaking" and win.home_view.lens._target_amplitude == 0.85:
                test_results["speaking"] = True
                # Step 3: Finished speaking -> returns to listening
                server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.0}, is_amplitude=True)
                GLib.timeout_add(100, check_returned)
                return False
            return True

        def check_returned():
            if win.home_view.lens._state == "listening":
                test_results["returned"] = True
                # Step 4: Audio meter event
                server.broadcast_event(MessageType.EVT_AUDIO_METER, {
                    "signal": 1200.0,
                    "noise_floor": 200.0,
                    "is_speaking": True,
                }, is_amplitude=True)
                GLib.timeout_add(100, check_gauge)
                return False
            return True

        def check_gauge():
            val = win.home_view.audio_gauge.get_value()
            if val > 0.4 and win.home_view.audio_gauge.has_css_class("hal-audio-gauge-speaking"):
                test_results["gauge"] = True
            win.destroy()
            application.quit()
            return False

        GLib.timeout_add(50, check_connected)

    app.connect("activate", on_activate)
    app.run([])

    client.stop()
    server_loop.call_soon_threadsafe(server_loop.stop)

    assert test_results["connected"] is True
    assert test_results["listening"] is True
    assert test_results["speaking"] is True
    assert test_results["returned"] is True
    assert test_results["gauge"] is True



