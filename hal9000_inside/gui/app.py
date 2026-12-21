"""Native GTK4/Adwaita Desktop Window for HAL 9000 Inside.

Replaces the legacy 310x218 frameless HUD pod (now superseded by the native
GNOME Shell top-bar indicator) with a clean, resizable Adwaita tabbed window:
- Dialogue (live conversation history)
- Mind (reflections & second thoughts)
- Dreams (sleep consolidation sessions)
- Settings (Desktop Integration, HAL 9000 System Prompt, Models, Audio, etc.)

Closing the window hides it while keeping HAL 9000 and its GNOME top-bar
indicator running in the background. Left-clicking the top-bar indicator
toggles visibility.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk

from .dialogue import DialogueView
from .dreams import DreamsView
from .mind import MindView
from .settings import SettingsView
from .silent_chat import SilentChatWindow
from ..ipc.client import IpcClient
from ..ipc.protocol import IpcMessage, MessageType


class HalWindow(Adw.ApplicationWindow):
    """Native resizable GTK4/Adwaita tabbed window for HAL 9000."""

    def __init__(self, app: Adw.Application, client: IpcClient):
        super().__init__(application=app, title="HAL 9000")
        self.client = client
        self.set_default_size(760, 740)
        self.set_resizable(True)

        # Views
        self.dialogue_view = DialogueView(send_cmd=self._send_command)
        self.mind_view = MindView(send_cmd=self._send_command)
        self.dreams_view = DreamsView(send_cmd=self._send_command)
        self.settings_view = SettingsView(send_cmd=self._send_command)

        # Stack & Switcher
        self.stack = Adw.ViewStack()
        self._add_tab(self.dialogue_view, "dialogue", "Dialogue", "mail-unread-symbolic")
        self._add_tab(self.mind_view, "mind", "Mind", "system-search-symbolic")
        self._add_tab(self.dreams_view, "dreams", "Dreams", "weather-clear-night-symbolic")
        self._add_tab(self.settings_view, "settings", "Settings", "emblem-system-symbolic")

        switcher = Adw.ViewSwitcher()
        switcher.set_stack(self.stack)
        switcher.set_policy(Adw.ViewSwitcherPolicy.WIDE)

        # HeaderBar with live status badge
        header = Adw.HeaderBar()
        header.set_title_widget(switcher)

        self._status_badge = Gtk.Label(label="Stopped")
        self._status_badge.add_css_class("dim-label")
        self._status_badge.set_margin_start(8)
        header.pack_start(self._status_badge)

        self._stop_speaking_btn = Gtk.Button(label="Stop speaking")
        self._stop_speaking_btn.add_css_class("destructive-action")
        self._stop_speaking_btn.set_visible(False)
        self._stop_speaking_btn.connect(
            "clicked", lambda _b: self._send_command(MessageType.CMD_STOP_SPEAKING, {})
        )
        header.pack_end(self._stop_speaking_btn)

        toolbar_view = Adw.ToolbarView()
        toolbar_view.add_top_bar(header)
        toolbar_view.set_content(self.stack)
        self.set_content(toolbar_view)

        # Hide on close instead of terminating the app/daemon
        self.connect("close-request", self._on_close_request)

        # F9 stops HAL speaking immediately so the user can speak
        win_key_ctrl = Gtk.EventControllerKey.new()
        win_key_ctrl.connect("key-pressed", self._on_window_key_pressed)
        self.add_controller(win_key_ctrl)

    def _on_window_key_pressed(self, _ctrl, keyval: int, _keycode: int, _state: Gdk.ModifierType) -> bool:
        if keyval == Gdk.KEY_F9:
            self._send_command(MessageType.CMD_STOP_SPEAKING, {})
            return True
        return False

    def _add_tab(self, widget: Gtk.Widget, name: str, title: str, icon_name: str) -> None:
        page = self.stack.add_titled(widget, name, title)
        page.set_icon_name(icon_name)

    def select_tab(self, tab_name: str) -> None:
        if tab_name in ("dialogue", "mind", "dreams", "settings"):
            self.stack.set_visible_child_name(tab_name)

    def set_connected(self, connected: bool) -> None:
        self._status_badge.set_text("Connected" if connected else "Stopped")

    def update_status(self, status: Dict[str, Any]) -> None:
        is_speaking = bool(status.get("is_speaking", False))
        self._stop_speaking_btn.set_visible(is_speaking)
        if not status.get("enabled", True):
            self._status_badge.set_text("Disabled")
        elif status.get("is_sleeping", False):
            self._status_badge.set_text("Sleeping")
        elif status.get("is_thinking", False):
            self._status_badge.set_text("Thinking")
        elif status.get("is_speaking", False):
            self._status_badge.set_text("Speaking")
        elif status.get("mic_enabled", True):
            self._status_badge.set_text("Listening")
        else:
            self._status_badge.set_text("Ready (Mic off)")

    def _send_command(self, msg_type: Any, payload: Optional[Dict[str, Any]] = None) -> None:
        self.client.send_command(msg_type, payload or {})

    def _on_close_request(self, *_) -> bool:
        self.set_visible(False)
        return True

    def toggle_visibility(self) -> None:
        if self.is_visible():
            self.set_visible(False)
        else:
            self.set_visible(True)
            self.present()


class HalGuiApp(Adw.Application):
    """Single-instance Adwaita desktop application for HAL 9000."""

    def __init__(self):
        super().__init__(
            application_id="com.canonical.hal9000.gui",
            flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE,
        )
        self.window: Optional[HalWindow] = None
        self.chat_window: Optional[SilentChatWindow] = None
        self._pending_silent_chat: bool = False
        self._hal_enabled: bool = True
        self.client = IpcClient(
            on_event=self._on_ipc_event,
            on_connected=self._on_ipc_connected,
            on_disconnected=self._on_ipc_disconnected,
        )

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        try:
            display = Gdk.Display.get_default()
            if display:
                theme = Gtk.IconTheme.get_for_display(display)
                asset_dir = Path(__file__).parent / "assets"
                if asset_dir.exists():
                    theme.add_search_path(str(asset_dir))
                user_icons = Path.home() / ".local/share/icons/hicolor"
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
        open_silent_chat = "--silent-chat" in args

        if open_silent_chat:
            self._open_silent_chat_window()
            return 0

        if not self.window:
            self.window = HalWindow(self, self.client)

        if open_settings:
            self.window.select_tab("settings")
            self.window.set_visible(True)
            self.window.present()
        elif toggle:
            self.window.toggle_visibility()
        else:
            self.window.set_visible(True)
            self.window.present()
        return 0

    def _open_silent_chat_window(self) -> None:
        if not self.chat_window:
            self.chat_window = SilentChatWindow(
                self,
                send_cmd=lambda t, p: self.client.send_command(t, p),
                on_explicit_close=lambda: self.client.send_command(MessageType.CMD_EXIT_SILENT_CHAT, {}),
            )
        self._pending_silent_chat = True
        self.chat_window.set_visible(True)
        self.chat_window.present()
        # Request HAL to enter Silent Chat authoritatively and fetch unified history
        self.client.send_command(MessageType.CMD_ENTER_SILENT_CHAT, {})
        self.client.send_command(MessageType.CMD_GET_CHAT_HISTORY, {"limit": 30, "offset": 0})

    def do_shutdown(self) -> None:
        self.client.stop()
        Adw.Application.do_shutdown(self)

    def _on_ipc_connected(self) -> None:
        if self.window:
            GLib.idle_add(self.window.set_connected, True)
        self.client.send_command(MessageType.CMD_GET_SNAPSHOT, {})
        if self._pending_silent_chat and self.chat_window and self.chat_window.is_visible():
            self.client.send_command(MessageType.CMD_ENTER_SILENT_CHAT, {})
            self.client.send_command(MessageType.CMD_GET_CHAT_HISTORY, {"limit": 30, "offset": 0})

    def _on_ipc_disconnected(self) -> None:
        if self.window:
            GLib.idle_add(self.window.set_connected, False)
        if self.chat_window:
            GLib.idle_add(self.chat_window.set_silent_chat_confirmed, False)

    def _on_ipc_event(self, msg: IpcMessage) -> None:
        GLib.idle_add(self._apply_ipc_event_on_main, msg)

    def _apply_ipc_event_on_main(self, msg: IpcMessage) -> bool:
        m_type = msg.type
        payload = msg.payload

        if m_type == MessageType.ACK:
            if "enabled" in payload:
                self._hal_enabled = bool(payload["enabled"])
            if isinstance(payload.get("status"), dict) and "enabled" in payload["status"]:
                self._hal_enabled = bool(payload["status"]["enabled"])
            if self.chat_window:
                if isinstance(payload.get("status"), dict):
                    self.chat_window.update_hal_status(payload["status"])
                elif "silent_chat_active" in payload:
                    self.chat_window.set_silent_chat_confirmed(bool(payload["silent_chat_active"]))
                if isinstance(payload.get("turns"), list):
                    req_offset = payload.get("offset")
                    is_prepend = bool(req_offset > 0) if isinstance(req_offset, int) else (self.chat_window._history_offset > 0)
                    self.chat_window.load_history_turns(
                        payload["turns"],
                        has_more=bool(payload.get("has_more", False)),
                        prepend=is_prepend,
                    )
            return False

        if m_type == MessageType.EVT_CHAT_CHUNK and self.chat_window:
            self.chat_window.handle_chat_chunk(str(payload.get("message_id", "")), str(payload.get("chunk", "")))
            return False

        if m_type == MessageType.EVT_CHAT_DONE and self.chat_window:
            self.chat_window.handle_chat_done(
                str(payload.get("message_id", "")),
                str(payload.get("text", "")),
                cancelled=bool(payload.get("cancelled", False)),
                evidence=payload.get("evidence") or [],
            )
            return False

        if m_type == MessageType.EVT_CHAT_MESSAGE and self.chat_window:
            self.chat_window.append_message(str(payload.get("role", "assistant")), str(payload.get("text", "")))
            return False

        if m_type == MessageType.EVT_DIALOGUE and self.chat_window:
            self.chat_window.handle_vocal_dialogue_turn(payload)

        if m_type == MessageType.EVT_STATUS:
            if "enabled" in payload:
                self._hal_enabled = bool(payload["enabled"])
            if self.chat_window:
                self.chat_window.update_hal_status(payload)

        if not self.window:
            if m_type == MessageType.SNAPSHOT and self.chat_window:
                status = payload.get("status", {})
                if isinstance(status, dict):
                    if "enabled" in status:
                        self._hal_enabled = bool(status["enabled"])
                    self.chat_window.update_hal_status(status)
                dlg = payload.get("dialogue", [])
                if dlg:
                    self.chat_window.load_history_turns(dlg, has_more=False)
            return False

        if m_type == MessageType.SNAPSHOT:
            status = payload.get("status", {})
            if isinstance(status, dict):
                if "enabled" in status:
                    self._hal_enabled = bool(status["enabled"])
                self.window.update_status(status)
                if self.chat_window:
                    self.chat_window.update_hal_status(status)
            for turn in payload.get("dialogue", []):
                self.window.dialogue_view.add_turn(turn)
            mind_events = payload.get("mind", [])
            self.window.mind_view.set_second_thoughts(mind_events)
            dreams = payload.get("dreams", [])
            self.window.mind_view.set_dreams(dreams)
            for d in dreams:
                self.window.dreams_view.add_sleep_session(d)

        elif m_type == MessageType.EVT_STATUS:
            self.window.update_status(payload)

        elif m_type == MessageType.EVT_DIALOGUE:
            self.window.dialogue_view.add_turn(payload)

        elif m_type == MessageType.EVT_MIND:
            self.window.mind_view.add_event(payload)

        elif m_type == MessageType.EVT_DREAM:
            self.window.dreams_view.add_sleep_session(payload)

        return False


def main(argv: Optional[list] = None) -> int:
    """Entrypoint for hal9000-inside gui."""
    app = HalGuiApp()
    return app.run(argv or sys.argv)


if __name__ == "__main__":
    sys.exit(main())
