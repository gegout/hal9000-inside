"""Dedicated single-instance GTK4/libadwaita Silent Chat window for HAL 9000.

Matches the visual specification:
- 600 x 560 logical pixels initially, resizable.
- Header with HAL 9000 lens avatar, bold 'HAL 9000' title, and close button.
- Persistent pale-orange privacy banner: 'Silent chat · Microphone and speaker off'
  (only shown as active after HAL acknowledges its audio pipeline is disabled).
- Scrollable paginated conversation history with right-aligned pale-orange user
  bubbles and left-aligned light-grey HAL bubbles with HAL lens avatar.
- Selectable/copyable text, clickable links, readable basic Markdown.
- Rounded multiline input ('Message HAL…', Enter to send, Shift+Enter newline)
  with circular Ubuntu-orange Send (↑) / Stop (■) button.
- Footer: 'Closing chat restores your previous audio settings.'
"""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib, Gtk

SILENT_CHAT_CSS = """
.hal-chat-window {
    background-color: @window_bg_color;
}
.hal-chat-window-grayed .hal-input-frame {
    opacity: 0.45;
    background-color: rgba(128, 132, 140, 0.14);
}
.hal-chat-window-grayed .hal-bubble-user {
    background-color: rgba(128, 132, 140, 0.18);
}
.hal-chat-window-grayed .hal-bubble-hal {
    background-color: rgba(128, 132, 140, 0.10);
}
.hal-chat-window-grayed .hal-send-btn {
    background-color: rgba(128, 132, 140, 0.45);
}
.hal-chat-header-title {
    font-size: 14pt;
    font-weight: 700;
}
.hal-chat-banner {
    background-color: rgba(233, 84, 32, 0.16);
    border-radius: 10px;
    padding: 8px 14px;
    margin: 6px 16px 8px 16px;
}
.hal-chat-banner-pending {
    background-color: rgba(136, 136, 136, 0.18);
}
.hal-chat-banner-label {
    font-size: 10.5pt;
    font-weight: 600;
}
.hal-bubble-user {
    background-color: rgba(233, 84, 32, 0.18);
    border-radius: 14px;
    padding: 10px 14px;
}
.hal-bubble-hal {
    background-color: rgba(128, 132, 140, 0.14);
    border-radius: 14px;
    padding: 10px 14px;
}
.hal-bubble-text {
    font-size: 11pt;
}
.hal-input-frame {
    border: 1px solid rgba(128, 132, 140, 0.35);
    border-radius: 22px;
    padding: 6px 8px 6px 14px;
    margin: 8px 16px 4px 16px;
}
.hal-send-btn {
    background-color: #E95420;
    color: #FFFFFF;
    border-radius: 99px;
    min-width: 34px;
    min-height: 34px;
    padding: 0;
    font-weight: 700;
    font-size: 13pt;
}
.hal-send-btn:hover {
    background-color: #D44717;
}
.hal-stop-btn {
    background-color: #C01C28;
    color: #FFFFFF;
    border-radius: 99px;
    min-width: 34px;
    min-height: 34px;
    padding: 0;
    font-weight: 700;
}
.hal-chat-footer {
    font-size: 9pt;
    opacity: 0.72;
    margin: 2px 16px 10px 16px;
}
"""

_LINK_RE = re.compile(r"(https?://[^\s<>()]+)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE_RE = re.compile(r"`([^`]+)`")


def markdown_to_pango(text: str) -> str:
    """Convert basic Markdown & URLs safely into Pango markup."""
    escaped = html.escape(text or "")
    escaped = _CODE_RE.sub(r"<tt>\1</tt>", escaped)
    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    escaped = _LINK_RE.sub(r'<a href="\1">\1</a>', escaped)
    return escaped


def _resolve_lens_icon_path() -> Optional[Path]:
    p = Path(__file__).resolve().parent / "assets" / "hal9000.png"
    return p if p.is_file() else None


class SilentChatWindow(Adw.ApplicationWindow):
    """Dedicated single-instance Silent Chat window (600x560 initial, resizable)."""

    def __init__(
        self,
        app: Adw.Application,
        send_cmd: Callable[[Any, Dict[str, Any]], Any],
        on_explicit_close: Optional[Callable[[], None]] = None,
    ):
        super().__init__(application=app, title="HAL 9000 — Silent Chat")
        self.send_cmd = send_cmd
        self.on_explicit_close = on_explicit_close
        self.set_default_size(600, 560)
        self.set_resizable(True)
        self.add_css_class("hal-chat-window")

        self._silent_chat_confirmed = False
        self._hal_enabled = True
        self._hal_sleeping = False
        self._generating = False
        self._active_msg_id: Optional[str] = None
        self._streaming_label: Optional[Gtk.Label] = None
        self._streaming_text: str = ""
        self._history_offset: int = 0
        self._seen_turns: set[tuple[str, str]] = set()
        self._stick_to_bottom: bool = True
        self._programmatic_scroll: bool = False
        self._scroll_timeout_id: Optional[int] = None
        self._lens_path = _resolve_lens_icon_path()

        self._install_css()
        self._build_ui()
        self.connect("close-request", self._on_close_request)

        # F9 stops HAL speaking immediately so the user can speak
        win_key_ctrl = Gtk.EventControllerKey.new()
        win_key_ctrl.connect("key-pressed", self._on_window_key_pressed)
        self.add_controller(win_key_ctrl)

    def _on_window_key_pressed(self, _ctrl, keyval: int, _keycode: int, _state: Gdk.ModifierType) -> bool:
        if keyval == Gdk.KEY_F9:
            from ..ipc.protocol import MessageType
            self.send_cmd(MessageType.CMD_STOP_SPEAKING, {})
            return True
        return False

    def _install_css(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_data(SILENT_CHAT_CSS.encode("utf-8"))
        display = Gdk.Display.get_default()
        if display:
            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

    def _make_lens_avatar(self, size: int = 28) -> Gtk.Widget:
        if self._lens_path:
            img = Gtk.Image.new_from_file(str(self._lens_path))
            img.set_pixel_size(size)
            img.set_valign(Gtk.Align.START)
            return img
        img = Gtk.Image.new_from_icon_name("hal9000")
        img.set_pixel_size(size)
        return img

    def _build_ui(self) -> None:
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        # 1. HeaderBar with HAL lens + bold HAL 9000 title + close button
        header = Adw.HeaderBar()
        header.set_show_end_title_buttons(True)
        title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        title_box.set_valign(Gtk.Align.CENTER)
        title_box.append(self._make_lens_avatar(30))
        title_lbl = Gtk.Label(label="HAL 9000")
        title_lbl.add_css_class("hal-chat-header-title")
        title_box.append(title_lbl)
        header.pack_start(title_box)
        header.set_title_widget(Gtk.Box())
        root.append(header)

        # 2. Persistent privacy banner (confirmed only after HAL ACK)
        self._banner = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self._banner.add_css_class("hal-chat-banner")
        self._banner.add_css_class("hal-chat-banner-pending")

        mic_off_icon = Gtk.Image.new_from_icon_name("microphone-disabled-symbolic")
        mic_off_icon.set_pixel_size(16)
        spk_off_icon = Gtk.Image.new_from_icon_name("audio-volume-muted-symbolic")
        spk_off_icon.set_pixel_size(16)
        self._banner_label = Gtk.Label(label="Connecting to HAL · Disabling microphone and speaker…")
        self._banner_label.add_css_class("hal-chat-banner-label")
        self._banner_label.set_xalign(0.0)
        self._banner_label.set_hexpand(True)

        self._banner.append(mic_off_icon)
        self._banner.append(spk_off_icon)
        self._banner.append(self._banner_label)
        root.append(self._banner)

        # 3. Scrollable conversation history
        self._scroller = Gtk.ScrolledWindow()
        self._scroller.set_vexpand(True)
        self._scroller.set_hexpand(True)
        self._scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        vadj = self._scroller.get_vadjustment()
        vadj.connect("notify::upper", self._on_vadjustment_bounds_changed)
        vadj.connect("notify::page-size", self._on_vadjustment_bounds_changed)
        vadj.connect("value-changed", self._on_vadjustment_value_changed)

        self._history_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self._history_container.set_margin_top(8)
        self._history_container.set_margin_bottom(12)
        self._history_container.set_margin_start(16)
        self._history_container.set_margin_end(16)

        self._load_more_btn = Gtk.Button(label="Load earlier messages")
        self._load_more_btn.add_css_class("flat")
        self._load_more_btn.set_halign(Gtk.Align.CENTER)
        self._load_more_btn.set_visible(False)
        self._load_more_btn.connect("clicked", self._on_load_more_clicked)
        self._history_container.append(self._load_more_btn)

        self._messages_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self._history_container.append(self._messages_box)

        self._scroller.set_child(self._history_container)
        root.append(self._scroller)

        # 4. Rounded multiline input + circular Ubuntu-orange Send / Stop button
        self._input_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._input_row.add_css_class("hal-input-frame")
        self._input_row.set_valign(Gtk.Align.CENTER)

        input_scroller = Gtk.ScrolledWindow()
        input_scroller.set_hexpand(True)
        input_scroller.set_min_content_height(34)
        input_scroller.set_max_content_height(110)
        input_scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        self._input_overlay = Gtk.Overlay()
        self._input_view = Gtk.TextView()
        self._input_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._input_view.set_top_margin(6)
        self._input_view.set_bottom_margin(6)
        self._input_view.set_accepts_tab(False)
        self._input_buf = self._input_view.get_buffer()
        self._input_buf.connect("changed", self._on_input_changed)

        key_ctrl = Gtk.EventControllerKey.new()
        key_ctrl.connect("key-pressed", self._on_input_key_pressed)
        self._input_view.add_controller(key_ctrl)

        self._placeholder = Gtk.Label(label="Message HAL…")
        self._placeholder.add_css_class("dim-label")
        self._placeholder.set_halign(Gtk.Align.START)
        self._placeholder.set_valign(Gtk.Align.CENTER)
        self._placeholder.set_margin_start(4)
        self._placeholder.set_can_target(False)

        self._input_overlay.set_child(self._input_view)
        self._input_overlay.add_overlay(self._placeholder)
        input_scroller.set_child(self._input_overlay)
        self._input_row.append(input_scroller)

        self._send_btn = Gtk.Button(label="↑")
        self._send_btn.add_css_class("hal-send-btn")
        self._send_btn.set_valign(Gtk.Align.END)
        self._send_btn.set_tooltip_text("Send message (Enter)")
        self._send_btn.connect("clicked", self._on_send_or_stop_clicked)
        self._input_row.append(self._send_btn)

        root.append(self._input_row)

        # 5. Footer
        self._footer = Gtk.Label(label="Closing chat restores your previous audio settings.")
        self._footer.add_css_class("hal-chat-footer")
        self._footer.set_halign(Gtk.Align.CENTER)
        root.append(self._footer)

        self.set_content(root)

    # -------------------------------------------------------------------------
    # Authoritative Silent Chat Confirmation & History
    # -------------------------------------------------------------------------

    def set_silent_chat_confirmed(self, active: bool) -> None:
        self._silent_chat_confirmed = bool(active)
        self._refresh_mode_appearance()

    def update_hal_status(self, status: Dict[str, Any]) -> None:
        """Synchronize active Silent Chat vs grayed Vocal/Disabled appearance from HAL status."""
        if "enabled" in status:
            self._hal_enabled = bool(status["enabled"])
        if "is_sleeping" in status:
            self._hal_sleeping = bool(status["is_sleeping"])
        if "silent_chat_active" in status:
            self._silent_chat_confirmed = bool(status["silent_chat_active"])
        self._refresh_mode_appearance()

    def _refresh_mode_appearance(self) -> None:
        is_active_chat = bool(self._hal_enabled and self._silent_chat_confirmed)
        if is_active_chat:
            self.remove_css_class("hal-chat-window-grayed")
            self._banner.remove_css_class("hal-chat-banner-pending")
            self._banner_label.set_text("Silent chat  ·  Microphone and speaker off")
            self._input_row.set_sensitive(True)
            self._input_view.set_editable(True)
            self._send_btn.set_sensitive(True)
            self._placeholder.set_text("Message HAL…")
            self._footer.set_text("Closing chat restores your previous audio settings.")
        else:
            self.add_css_class("hal-chat-window-grayed")
            self._banner.add_css_class("hal-chat-banner-pending")
            self._input_row.set_sensitive(False)
            self._input_view.set_editable(False)
            self._send_btn.set_sensitive(False)
            if not self._hal_enabled:
                self._banner_label.set_text("HAL 9000 disabled  ·  Enable from the GNOME top bar")
                self._placeholder.set_text("HAL 9000 is disabled")
                self._footer.set_text("Enable HAL 9000 from the GNOME top-bar menu.")
            elif self._hal_sleeping:
                self._banner_label.set_text("Vocal mode (Sleeping)  ·  Live voice transcript")
                self._placeholder.set_text("Read-only in vocal mode")
                self._footer.set_text("Vocal interactions appear here live while HAL is in vocal mode.")
            else:
                self._banner_label.set_text("Vocal mode  ·  Live voice transcript")
                self._placeholder.set_text("Read-only in vocal mode")
                self._footer.set_text("Vocal interactions appear here live while HAL is in vocal mode.")

    def handle_vocal_dialogue_turn(self, payload: Dict[str, Any]) -> None:
        """Append live vocal interaction turns so the user can read them when chat is open and grayed."""
        channel = str(payload.get("channel", "")).lower()
        if channel == "text":
            return  # Already streamed via EVT_CHAT_CHUNK / EVT_CHAT_DONE
        text = str(payload.get("text", payload.get("content", ""))).strip()
        if not text:
            return
        raw_role = str(payload.get("role", payload.get("speaker", ""))).lower()
        role = "user" if raw_role in ("user", "you") else "assistant"
        if (role, text) not in self._seen_turns:
            self.append_message(role, text)

    def _is_near_bottom(self) -> bool:
        adj = self._scroller.get_vadjustment()
        return (adj.get_upper() - adj.get_page_size() - adj.get_value()) < 120.0

    def _apply_scroll_bottom(self) -> None:
        adj = self._scroller.get_vadjustment()
        target = max(0.0, adj.get_upper() - adj.get_page_size())
        self._programmatic_scroll = True
        try:
            adj.set_value(target)
        finally:
            self._programmatic_scroll = False

    def _on_vadjustment_bounds_changed(self, _adj: Gtk.Adjustment, _pspec: Any) -> None:
        if self._stick_to_bottom:
            self._apply_scroll_bottom()

    def _on_vadjustment_value_changed(self, adj: Gtk.Adjustment) -> None:
        if self._programmatic_scroll:
            return
        # Follow user intent: stay pinned at bottom unless user scrolls well above it.
        self._stick_to_bottom = (adj.get_upper() - adj.get_page_size() - adj.get_value()) < 120.0

    def _scroll_to_bottom(self) -> None:
        self._stick_to_bottom = True
        def _do_idle() -> bool:
            if self._stick_to_bottom:
                self._apply_scroll_bottom()
            return False

        def _do_settled() -> bool:
            self._scroll_timeout_id = None
            if self._stick_to_bottom:
                self._apply_scroll_bottom()
            return False

        GLib.idle_add(_do_idle)
        if self._scroll_timeout_id is not None:
            try:
                GLib.source_remove(self._scroll_timeout_id)
            except Exception:
                pass
        self._scroll_timeout_id = GLib.timeout_add(80, _do_settled)

    def _make_bubble_row(self, role: str, text: str) -> tuple[Gtk.Box, Gtk.Label]:
        is_user = role == "user"
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row.set_hexpand(True)
        row.set_halign(Gtk.Align.END if is_user else Gtk.Align.START)

        lbl = Gtk.Label()
        lbl.set_markup(markdown_to_pango(text))
        lbl.set_wrap(True)
        lbl.set_max_width_chars(46)
        lbl.set_xalign(0.0)
        lbl.set_selectable(True)
        lbl.add_css_class("hal-bubble-text")

        bubble = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        bubble.add_css_class("hal-bubble-user" if is_user else "hal-bubble-hal")
        bubble.append(lbl)

        if not is_user:
            row.append(self._make_lens_avatar(28))
        row.append(bubble)
        return row, lbl

    def append_message(self, role: str, text: str, *, prepend: bool = False, force_scroll: bool = False) -> Gtk.Label:
        clean = (text or "").strip()
        key = (role, clean)
        if clean:
            self._seen_turns.add(key)

        auto_scroll = force_scroll or self._stick_to_bottom or self._is_near_bottom()
        row, lbl = self._make_bubble_row(role, clean)
        if prepend:
            first = self._messages_box.get_first_child()
            if first is not None:
                self._messages_box.insert_child_after(row, None)
            else:
                self._messages_box.append(row)
        else:
            self._messages_box.append(row)
            if auto_scroll:
                self._scroll_to_bottom()
        return lbl

    def load_history_turns(self, turns: List[Dict[str, Any]], *, has_more: bool = False, prepend: bool = False) -> None:
        adj = self._scroller.get_vadjustment()
        old_upper = adj.get_upper()
        old_val = adj.get_value()

        iterable = reversed(turns) if prepend else turns
        for t in iterable:
            role = "user" if str(t.get("role", t.get("speaker", ""))).lower() in ("user", "you") else "assistant"
            txt = str(t.get("content", t.get("text", ""))).strip()
            if txt and (role, txt) not in self._seen_turns:
                self.append_message(role, txt, prepend=prepend)

        self._history_offset += len(turns)
        self._load_more_btn.set_visible(bool(has_more))

        if prepend:
            self._stick_to_bottom = False
            def _restore_scroll() -> bool:
                new_upper = adj.get_upper()
                self._programmatic_scroll = True
                try:
                    adj.set_value(old_val + max(0.0, new_upper - old_upper))
                finally:
                    self._programmatic_scroll = False
                return False
            GLib.idle_add(_restore_scroll)
        else:
            self._scroll_to_bottom()

    def handle_chat_chunk(self, message_id: str, chunk: str) -> None:
        if not chunk:
            return
        if self._active_msg_id and message_id and message_id != self._active_msg_id and self._generating:
            return
        if self._streaming_label is None or self._active_msg_id != message_id:
            self._active_msg_id = message_id
            self._streaming_text = ""
            self._streaming_label = self.append_message("assistant", "", force_scroll=True)
            self._set_generating(True)

        auto_scroll = self._stick_to_bottom or self._is_near_bottom()
        self._streaming_text += chunk
        self._streaming_label.set_markup(markdown_to_pango(self._streaming_text))
        if auto_scroll:
            self._scroll_to_bottom()

    def handle_chat_done(
        self,
        message_id: str,
        text: str,
        *,
        cancelled: bool = False,
        evidence: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        # Ignore stale completion events from an earlier cancelled turn when a newer message is active.
        if self._active_msg_id and message_id and message_id != self._active_msg_id:
            return
        clean = (text or "").strip()
        if self._streaming_label is not None and clean:
            self._streaming_label.set_markup(markdown_to_pango(clean))
            self._seen_turns.add(("assistant", clean))
            if evidence:
                parent_bubble = self._streaming_label.get_parent()
                if isinstance(parent_bubble, Gtk.Box):
                    expander = Gtk.Expander(label=f"Sources ({len(evidence)})")
                    ev_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
                    ev_box.set_margin_top(4)
                    for item in evidence:
                        url = str(item.get("url") or item.get("source") or "").strip()
                        if not url:
                            continue
                        title = str(item.get("title") or url[:50]).strip()
                        link_btn = Gtk.LinkButton.new_with_label(url, title)
                        link_btn.set_halign(Gtk.Align.START)
                        ev_box.append(link_btn)
                    expander.set_child(ev_box)
                    parent_bubble.append(expander)
            if self._stick_to_bottom or self._is_near_bottom():
                self._scroll_to_bottom()
        elif clean and ("assistant", clean) not in self._seen_turns:
            self.append_message("assistant", clean, force_scroll=True)
        elif self._streaming_label is not None and not clean and not cancelled:
            fallback = "I did not receive a response from the inference backend. Please try again."
            self._streaming_label.set_markup(markdown_to_pango(fallback))
            if self._stick_to_bottom or self._is_near_bottom():
                self._scroll_to_bottom()
        self._streaming_label = None
        self._streaming_text = ""
        self._active_msg_id = None
        self._set_generating(False)

    # -------------------------------------------------------------------------
    # Input & Controls
    # -------------------------------------------------------------------------

    def _set_generating(self, active: bool) -> None:
        self._generating = bool(active)
        if active:
            self._send_btn.set_label("■")
            self._send_btn.remove_css_class("hal-send-btn")
            self._send_btn.add_css_class("hal-stop-btn")
            self._send_btn.set_tooltip_text("Stop generation")
        else:
            self._send_btn.set_label("↑")
            self._send_btn.remove_css_class("hal-stop-btn")
            self._send_btn.add_css_class("hal-send-btn")
            self._send_btn.set_tooltip_text("Send message (Enter)")

    def _on_input_changed(self, buf: Gtk.TextBuffer) -> None:
        self._placeholder.set_visible(buf.get_char_count() == 0)

    def _on_input_key_pressed(self, _ctrl, keyval: int, _keycode: int, state: Gdk.ModifierType) -> bool:
        if not (self._hal_enabled and self._silent_chat_confirmed):
            return True
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            if state & Gdk.ModifierType.SHIFT_MASK:
                return False  # Shift+Enter inserts newline
            self._submit_input()
            return True
        return False

    def _on_send_or_stop_clicked(self, _btn: Gtk.Button) -> None:
        if not (self._hal_enabled and self._silent_chat_confirmed):
            return
        if self._generating:
            from ..ipc.protocol import MessageType
            self.send_cmd(MessageType.CMD_CANCEL_CHAT_GENERATION, {})
            self._set_generating(False)
            return
        self._submit_input()

    def _submit_input(self) -> None:
        if not (self._hal_enabled and self._silent_chat_confirmed):
            return
        start, end = self._input_buf.get_bounds()
        text = self._input_buf.get_text(start, end, False).strip()
        if not text:
            return
        self._input_buf.set_text("")
        msg_id = f"chat_{time.monotonic_ns()}"
        self._active_msg_id = msg_id
        self._streaming_label = None
        self._streaming_text = ""
        self.append_message("user", text, force_scroll=True)
        self._set_generating(True)
        from ..ipc.protocol import MessageType
        self.send_cmd(MessageType.CMD_SEND_CHAT_MESSAGE, {"text": text, "message_id": msg_id})

    def _on_load_more_clicked(self, _btn: Gtk.Button) -> None:
        from ..ipc.protocol import MessageType
        self.send_cmd(MessageType.CMD_GET_CHAT_HISTORY, {"limit": 30, "offset": self._history_offset})

    def _on_close_request(self, *_) -> bool:
        # Explicit close restores prior audio settings via HAL if Silent Chat is active
        if self._silent_chat_confirmed and self.on_explicit_close:
            self.on_explicit_close()
        self.set_visible(False)
        return True
