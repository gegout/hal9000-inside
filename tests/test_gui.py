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

    # Simulate click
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
