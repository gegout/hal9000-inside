"""Dialogue View for HAL 9000 Desktop Interface with Sci-Fi Streamlined Layout.

Features:
- Streamlined chat flow with sci-fi telemetry cards.
- Icon-based actions and delivery state indicators (spoken, interrupted, partial).
- Expandable research citations.
- Clean text submission with send icon button.
"""

from __future__ import annotations

import datetime
import html
import time
from typing import Any, Callable, Dict, List, Optional

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw, GLib, Pango


class DialogueView(Gtk.Box):
    """Paginated conversation history panel."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.send_cmd = send_cmd

        self.set_margin_top(10)
        self.set_margin_bottom(10)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # Scrolled window
        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_vexpand(True)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._stick_to_bottom = True
        self._programmatic_scroll = False
        self._scroll_timeout_id: Optional[int] = None
        vadj = self.scrolled.get_vadjustment()
        vadj.connect("notify::upper", self._on_vadjustment_bounds_changed)
        vadj.connect("notify::page-size", self._on_vadjustment_bounds_changed)
        vadj.connect("value-changed", self._on_vadjustment_value_changed)
        self.append(self.scrolled)

        self.turns_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.scrolled.set_child(self.turns_box)
        self._turns: List[Dict[str, Any]] = []

        # Bottom utterance input bar with icon action
        input_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        input_bar.set_margin_top(4)

        self.entry_text = Gtk.Entry()
        self.entry_text.set_hexpand(True)
        self.entry_text.set_placeholder_text("Transmit message to HAL 9000...")
        self.entry_text.connect("activate", self._on_send_clicked)
        input_bar.append(self.entry_text)

        btn_send = Gtk.Button()
        btn_send.set_icon_name("mail-send-symbolic")
        btn_send.set_tooltip_text("Transmit")
        btn_send.add_css_class("suggested-action")
        btn_send.connect("clicked", self._on_send_clicked)
        input_bar.append(btn_send)

        self.append(input_bar)

    def add_turn(self, turn: Dict[str, Any]) -> None:
        """Add or update a dialogue turn in the timeline."""
        role = turn.get("role", "assistant")
        text = str(turn.get("text", "")).strip()
        ts = turn.get("ts", time.time())
        delivery_status = turn.get("delivery_status", "completed")
        evidence = turn.get("evidence", [])

        if not text:
            return

        self._turns.append(turn)

        row_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        row_card.add_css_class("hal-dialogue-card")
        if role == "user":
            row_card.add_css_class("hal-dialogue-user")
        else:
            row_card.add_css_class("hal-dialogue-assistant")

        # Header: Role, Time, and Delivery Status Badge
        header_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        
        icon = Gtk.Image.new_from_icon_name(
            "user-available-symbolic" if role == "user" else "camera-web-symbolic"
        )
        icon.set_pixel_size(14)
        header_box.append(icon)

        role_label = Gtk.Label()
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        name = "TRANSMISSION" if role == "user" else "HAL 9000"
        role_label.set_markup(f"<b>{name}</b> <span alpha='50%'>{time_str}</span>")
        role_label.set_xalign(0.0)
        role_label.set_hexpand(True)
        header_box.append(role_label)

        if role == "assistant":
            badge = Gtk.Label()
            if delivery_status == "completed":
                badge.set_markup("<span size='small' foreground='#2ec27e'>✔ DELIVERED</span>")
            elif delivery_status == "interrupted":
                badge.set_markup("<span size='small' foreground='#f5c211'>⚡ INTERRUPTED</span>")
            elif delivery_status == "partially_spoken":
                badge.set_markup("<span size='small' foreground='#e01b24'>⚠ PARTIAL</span>")
            else:
                badge.set_markup(f"<span size='small' alpha='60%'>{html.escape(delivery_status.upper())}</span>")
            header_box.append(badge)

        row_card.append(header_box)

        # Message Text
        msg_label = Gtk.Label(wrap=True, selectable=True, xalign=0.0)
        msg_label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        msg_label.set_text(text)
        row_card.append(msg_label)

        # Expandable citations
        if evidence:
            expander = Gtk.Expander(label=f"Sources ({len(evidence)})")
            ev_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            ev_box.set_margin_top(4)
            for item in evidence:
                url = item.get("url") or item.get("source") or str(item)
                lbl_ev = Gtk.LinkButton.new_with_label(url, item.get("title") or url[:45] + "...")
                lbl_ev.set_halign(Gtk.Align.START)
                ev_box.append(lbl_ev)
            expander.set_child(ev_box)
            row_card.append(expander)

        self.turns_box.append(row_card)

        # Auto-scroll to bottom if pinned or near end
        if self._stick_to_bottom or self._is_near_bottom():
            self._scroll_to_bottom()

    def _is_near_bottom(self) -> bool:
        adj = self.scrolled.get_vadjustment()
        return (adj.get_upper() - adj.get_value() - adj.get_page_size()) < 120.0

    def _apply_scroll_bottom(self) -> None:
        adj = self.scrolled.get_vadjustment()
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
        self._stick_to_bottom = (adj.get_upper() - adj.get_value() - adj.get_page_size()) < 120.0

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

    def _on_send_clicked(self, widget) -> None:
        text = self.entry_text.get_text().strip()
        if text:
            self.entry_text.set_text("")
            self._stick_to_bottom = True
            self.send_cmd("CMD_INJECT_UTTERANCE", {"text": text})
            self.add_turn({
                "role": "user",
                "text": text,
                "ts": time.time(),
                "delivery_status": "delivered",
            })
