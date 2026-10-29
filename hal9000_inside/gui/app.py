"""Application Window and Entry for HAL 9000 Desktop Interface.

Adw.Application managing single-instance window lifecycle:
- Window size: ~420 x 560 initial.
- View Switcher: Home, Dialogue, Mind, Dreams, Settings (disabled in Run A).
- Keyboard shortcuts: F9 toggles visibility locally.
- CLI argument `--toggle`: brings forward or hides running window.
- Closing window hides it, keeping background IPC connection active.
- Dedicated Quit action leaves HAL core assistant process running.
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


class HalWindow(Adw.ApplicationWindow):
    """Main desktop instrument window."""

    def __init__(self, app: Adw.Application, client: IpcClient):
        super().__init__(application=app, title="HAL 9000")
        self.client = client
        self.set_default_size(420, 560)

        # Intercept close-request to hide instead of terminate
        self.connect("close-request", self._on_close_request)

        # Main vertical box
        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.set_content(main_box)

        # Header Bar
        header = Adw.HeaderBar()
        header.set_show_end_title_buttons(True)
        main_box.append(header)

        # Menu button with Quit GUI action
        menu = Gio.Menu()
        menu.append("Quit GUI (HAL stays running)", "app.quit_gui")
        menu_btn = Gtk.MenuButton()
        menu_btn.set_icon_name("open-menu-symbolic")
        menu_btn.set_menu_model(menu)
        header.pack_end(menu_btn)

        # View Stack & Switcher
        self.view_stack = Adw.ViewStack()
        self.view_stack.set_vexpand(True)

        # Home View
        self.home_view = HomeView(send_cmd=self._send_command)
        self.view_stack.add_titled_with_icon(
            self.home_view, "home", "Home", "camera-photo-symbolic"
        )

        # Dialogue View
        self.dialogue_view = DialogueView(send_cmd=self._send_command)
        self.view_stack.add_titled_with_icon(
            self.dialogue_view, "dialogue", "Dialogue", "user-available-symbolic"
        )

        # Mind View
        self.mind_view = MindView(send_cmd=self._send_command)
        self.view_stack.add_titled_with_icon(
            self.mind_view, "mind", "Mind", "applications-science-symbolic"
        )

        # Dreams View
        self.dreams_view = DreamsView(send_cmd=self._send_command)
        self.view_stack.add_titled_with_icon(
            self.dreams_view, "dreams", "Dreams", "weather-clear-night-symbolic"
        )

        # Settings View (Gated/Disabled for Run A)
        self.settings_view = SettingsView()
        self.view_stack.add_titled_with_icon(
            self.settings_view, "settings", "Settings", "emblem-system-symbolic"
        )

        main_box.append(self.view_stack)

        # Bottom View Switcher Bar
        switcher_bar = Adw.ViewSwitcherBar()
        switcher_bar.set_stack(self.view_stack)
        switcher_bar.set_reveal(True)
        main_box.append(switcher_bar)

        # Key controller for F9 toggle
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

    def _send_command(self, cmd_type: str, payload: Dict[str, Any]) -> None:
        self.client.send_command(cmd_type, payload)

    def _on_key_pressed(self, controller, keyval, keycode, state) -> bool:
        if keyval == Gdk.KEY_F9:
            self.toggle_visibility()
            return True
        return False

    def _on_close_request(self, window) -> bool:
        # Hide window instead of quitting application
        self.set_visible(False)
        return True

    def toggle_visibility(self) -> None:
        if self.get_visible():
            self.set_visible(False)
        else:
            self.set_visible(True)
            self.present()


class HalGuiApp(Adw.Application):
    """Gtk.Application supporting single-instance activation and --toggle CLI flag."""

    def __init__(self):
        super().__init__(
            application_id="com.canonical.hal9000.inside.gui",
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
        self.client.start()

    def do_activate(self) -> None:
        if not self.window:
            self.window = HalWindow(self, self.client)
        self.window.set_visible(True)
        self.window.present()

    def do_command_line(self, command_line: Gio.ApplicationCommandLine) -> int:
        args = command_line.get_arguments()
        toggle = "--toggle" in args or "-t" in args

        if not self.window:
            self.window = HalWindow(self, self.client)

        if toggle:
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
            # Request initial state snapshot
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
            for evt in mind_events:
                self.window.mind_view.add_event(evt)
            dreams = payload.get("dreams", [])
            for d in dreams:
                self.window.dreams_view.add_sleep_session(d)

        elif m_type == MessageType.EVT_STATUS:
            self.window.home_view.update_status(payload)

        elif m_type == MessageType.EVT_MOOD:
            self.window.home_view.update_mood(payload)

        elif m_type == MessageType.EVT_AMPLITUDE:
            amp = float(payload.get("amp", 0.0))
            self.window.home_view.lens.set_amplitude(amp)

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
