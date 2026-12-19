"""Compact Sci-Fi HUD Application Window for HAL 9000 Desktop Interface.

Pixel-accurate implementation matching user's design reference:
- Main instrument panel: Fixed 310 x 218 non-resizable window without text or bloated bars.
- Resizable auxiliary tab windows (Comms/Dialogue, Mind/Cognition, Setup/Settings)
  open on demand upon clicking the respective right-column icon buttons.
- F9 shortcut toggles visibility of the main window.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw, Gio, GLib, Gdk

from .dialogue import DialogueView
from .dreams import DreamsView
from .home import HomeView
from .mind import MindView
from .settings import SettingsView
from ..ipc.client import IpcClient
from ..ipc.protocol import IpcMessage, MessageType


class HalTabWindow(Gtk.Window):
    """Fully resizable auxiliary window displaying a specific tab (Comms, Mind, Setup)."""

    def __init__(
        self,
        title: str,
        child_widget: Gtk.Widget,
        parent_window: Optional[Gtk.Window] = None,
        application: Optional[Gtk.Application] = None,
        default_size: tuple[int, int] = (480, 520),
    ):
        super().__init__(application=application, title=f"HAL 9000 — {title}")
        if parent_window is not None:
            self.set_transient_for(parent_window)
        self.set_resizable(True)
        self.set_default_size(default_size[0], default_size[1])
        self.add_css_class("hal-aux-window")

        header = Gtk.HeaderBar()
        header.set_show_title_buttons(True)
        self.set_titlebar(header)

        self.set_child(child_widget)
        self.connect("close-request", self._on_close)

    def _on_close(self, *_) -> bool:
        self.set_visible(False)
        return True


class HalWindow(Gtk.Window):
    """Fixed 310x218 non-resizable instrument window matching user specification."""

    def __init__(self, app: Gtk.Application, client: IpcClient):
        super().__init__(application=app, title="HAL 9000")
        self.client = client

        # Fixed, non-resizable 310x218 window
        self.set_resizable(False)
        self.set_default_size(310, 218)
        self.set_decorated(False)  # Frameless HUD pod matching reference image
        self.add_css_class("hal-main-window")

        # Draggable window handle wrapper
        win_handle = Gtk.WindowHandle()

        # Home View (Exact 310x218 pixel layout)
        self.home_view = HomeView(
            send_cmd=self._send_command,
            on_open_tab=self._open_tab,
            on_close_ui=self.hide_panel,
        )
        win_handle.set_child(self.home_view)
        self.set_child(win_handle)

        # Child view widgets for auxiliary resizable windows
        self.dialogue_view = DialogueView(send_cmd=self._send_command)
        self.mind_view = MindView(send_cmd=self._send_command)
        self.dreams_view = DreamsView(send_cmd=self._send_command)
        self.settings_view = SettingsView(send_cmd=self._send_command)

        # Tab windows dictionary
        self._tab_windows: Dict[str, HalTabWindow] = {}

        # Intercept close-request to hide instead of terminate
        self.connect("close-request", self._on_close_request)

        # Key controller for F9 toggle & Esc to hide
        key_ctrl = Gtk.EventControllerKey.new()
        key_ctrl.connect("key-pressed", self._on_key_pressed)
        self.add_controller(key_ctrl)

        # Load Custom Space Odyssey CSS
        self._load_css()

    def _load_css(self) -> None:
        css_file = Path(__file__).parent / "style.css"
        if css_file.exists():
            provider = Gtk.CssProvider()
            provider.load_from_path(str(css_file))
            display = Gdk.Display.get_default()
            if display:
                Gtk.StyleContext.add_provider_for_display(
                    display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

    def _open_tab(self, tab_name: str) -> None:
        """Open or present a fully resizable tab window."""
        if tab_name not in self._tab_windows:
            if tab_name == "dialogue":
                w = HalTabWindow("Communications", self.dialogue_view, self)
            elif tab_name == "mind":
                w = HalTabWindow("Cognitive Mind", self.mind_view, self)
            elif tab_name == "settings":
                w = HalTabWindow(
                    "Setup & Config",
                    self.settings_view,
                    parent_window=None,
                    application=self.get_application(),
                    default_size=(640, 740),
                )
            elif tab_name == "dreams":
                w = HalTabWindow("Sleep Consolidation", self.dreams_view, self)
            else:
                return
            self._tab_windows[tab_name] = w

        tab_win = self._tab_windows[tab_name]
        tab_win.set_visible(True)
        tab_win.present()

    def _send_command(self, cmd_type: str, payload: Dict[str, Any]) -> None:
        self.client.send_command(cmd_type, payload)

    def _on_key_pressed(self, controller, keyval, keycode, state) -> bool:
        if keyval == Gdk.KEY_F9:
            self.toggle_visibility()
            return True
        elif keyval == Gdk.KEY_Escape:
            self.hide_panel()
            return True
        return False

    def _on_close_request(self, window) -> bool:
        self.hide_panel()
        return True

    def hide_panel(self) -> None:
        self.set_visible(False)

    def toggle_visibility(self) -> None:
        if self.get_visible():
            self.set_visible(False)
        else:
            self.set_visible(True)
            self.present()


class HalGuiApp(Adw.Application):
    """Gtk.Application supporting single-instance activation and --toggle CLI flag."""

    def __init__(self, application_id: str = "com.canonical.hal9000.inside.gui"):
        super().__init__(
            application_id=application_id,
            flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE,
        )
        self.window: Optional[HalWindow] = None
        self.client = IpcClient(
            on_event=self._on_ipc_event,
            on_connected=self._on_ipc_connected,
            on_disconnected=self._on_ipc_disconnected,
        )

        # Add quit_gui action
        quit_action = Gio.SimpleAction.new("quit_gui", None)
        quit_action.connect("activate", lambda *_: self.quit())
        self.add_action(quit_action)

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        # Register custom asset paths and application icon
        try:
            display = Gdk.Display.get_default()
            if display:
                theme = Gtk.IconTheme.get_for_display(display)
                asset_dir = Path(__file__).parent / "assets"
                if asset_dir.exists():
                    theme.add_search_path(str(asset_dir))
                user_icons = Path.home() / ".local" / "share" / "icons" / "hicolor"
                if user_icons.exists():
                    theme.add_search_path(str(user_icons))
        except Exception:
            pass

        try:
            Gtk.Window.set_default_icon_name("hal9000")
        except Exception:
            pass

        self.client.start()

    def do_activate(self) -> None:
        if not self.window:
            self.window = HalWindow(self, self.client)
        self.window.set_visible(True)
        self.window.present()

    def do_command_line(self, command_line: Gio.ApplicationCommandLine) -> int:
        args = command_line.get_arguments()
        toggle = "--toggle" in args or "-t" in args
        open_settings = "--open-settings" in args

        if not self.window:
            self.window = HalWindow(self, self.client)

        if open_settings:
            # Open ONLY the standalone native Adwaita Settings window (not the 310x218 HUD)
            self.window._open_tab("settings")
        elif toggle:
            self.window.toggle_visibility()
        else:
            self.window.set_visible(True)
            self.window.present()
        return 0

    def do_shutdown(self) -> None:
        self.client.stop()
        Adw.Application.do_shutdown(self)

    def _on_ipc_connected(self) -> None:
        if self.window:
            self.window.home_view.set_connected(True)
            self.client.send_command(MessageType.CMD_GET_SNAPSHOT, {})

    def _on_ipc_disconnected(self) -> None:
        if self.window:
            self.window.home_view.set_connected(False)

    def _on_ipc_event(self, msg: IpcMessage) -> None:
        if not self.window:
            return

        m_type = msg.type
        payload = msg.payload

        if m_type == MessageType.SNAPSHOT:
            status = payload.get("status", {})
            self.window.home_view.update_status(status)
            mood = payload.get("mood", {})
            self.window.home_view.update_mood(mood)
            dialogue_history = payload.get("dialogue", [])
            for turn in dialogue_history:
                self.window.dialogue_view.add_turn(turn)
            mind_events = payload.get("mind", [])
            self.window.mind_view.set_second_thoughts(mind_events)
            dreams = payload.get("dreams", [])
            self.window.mind_view.set_dreams(dreams)
            for d in dreams:
                self.window.dreams_view.add_sleep_session(d)

        elif m_type == MessageType.EVT_STATUS:
            self.window.home_view.update_status(payload)

        elif m_type == MessageType.EVT_MOOD:
            self.window.home_view.update_mood(payload)

        elif m_type == MessageType.EVT_AMPLITUDE:
            amp = float(payload.get("amp", 0.0))
            self.window.home_view.lens.set_amplitude(amp)

        elif m_type == MessageType.EVT_AUDIO_METER:
            self.window.home_view.update_audio_meter(payload)

        elif m_type == MessageType.EVT_DIALOGUE:
            self.window.dialogue_view.add_turn(payload)

        elif m_type == MessageType.EVT_MIND:
            self.window.mind_view.add_event(payload)
            self.window.home_view.update_cognitive_activity(payload)

        elif m_type == MessageType.EVT_DREAM:
            self.window.dreams_view.add_sleep_session(payload)


def main(argv: Optional[list] = None) -> int:
    """Entrypoint for hal9000-inside gui."""
    app = HalGuiApp()
    return app.run(argv or sys.argv)

if __name__ == "__main__":
    sys.exit(main())
