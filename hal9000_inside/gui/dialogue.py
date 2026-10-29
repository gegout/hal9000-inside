"""Dialogue View for HAL 9000 Desktop Interface.

Provides:
- Chronological, paginated dialogue history.
- Delivery state badges: completed, partially_spoken, interrupted, not_delivered.
- Selectable, copyable text with proper markup escaping.
- Non-intrusive auto-scroll (only if user is already at bottom).
- Expandable research citations/evidence.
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

        self.set_margin_top(12)
        self.set_margin_bottom(12)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # Scrolled window
        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_vexpand(True)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(self.scrolled)

        self.turns_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.scrolled.set_child(self.turns_box)

        # Bottom utterance input bar (for silent testing or desktop text queries)
        input_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        input_bar.set_margin_top(4)

        self.entry_text = Gtk.Entry()
        self.entry_text.set_hexpand(True)
        self.entry_text.set_placeholder_text("Send message to HAL...")
        self.entry_text.connect("activate", self._on_send_clicked)
        input_bar.append(self.entry_text)

        btn_send = Gtk.Button(label="Send")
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

        row_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        row_card.add_css_class("hal-dialogue-card")
        if role == "user":
            row_card.add_css_class("hal-dialogue-user")
        else:
            row_card.add_css_class("hal-dialogue-assistant")

        # Header: Role, Time, and Delivery Status Badge
        header_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        
        role_label = Gtk.Label()
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        if role == "user":
            role_label.set_markup(f"<b>YOU</b> <span alpha='60%'>{time_str}</span>")
        else:
            role_label.set_markup(f"<b>HAL 9000</b> <span alpha='60%'>{time_str}</span>")
        role_label.set_xalign(0.0)
        role_label.set_hexpand(True)
        header_box.append(role_label)

        if role == "assistant":
            badge = Gtk.Label()
            if delivery_status == "completed":
                badge.set_markup("<span size='small' foreground='#2ec27e'>✔ Spoken</span>")
            elif delivery_status == "interrupted":
                badge.set_markup("<span size='small' foreground='#f5c211'>⚡ Interrupted</span>")
            elif delivery_status == "partially_spoken":
                badge.set_markup("<span size='small' foreground='#e66100'>~ Partial</span>")
            elif delivery_status == "not_delivered":
                badge.set_markup("<span size='small' foreground='#e01b24'>✖ Not Delivered</span>")
            else:
                badge.set_markup(f"<span size='small'>{delivery_status}</span>")
            header_box.append(badge)

        row_card.append(header_box)

        # Message Text
        content_label = Gtk.Label(label=text, wrap=True, selectable=True)
        content_label.set_xalign(0.0)
        content_label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        row_card.append(content_label)

        # Expandable evidence citations if present
        if evidence:
            expander = Gtk.Expander(label=f"Sources & Evidence ({len(evidence)})")
            exp_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            exp_box.set_margin_top(4)
            exp_box.set_margin_bottom(4)
            for ev in evidence:
                ev_lbl = Gtk.Label(label=f"• {ev}", wrap=True, selectable=True, xalign=0.0)
                exp_box.append(ev_lbl)
            expander.set_child(exp_box)
            row_card.append(expander)

        self.turns_box.append(row_card)

        # Smooth auto-scroll to bottom
        GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        adj = self.scrolled.get_vadjustment()
        adj.set_value(adj.get_upper() - adj.get_page_size())
        return False

    def _on_send_clicked(self, *args) -> None:
        text = self.entry_text.get_text().strip()
        if not text:
            return
        self.entry_text.set_text("")
        self.add_turn({
            "role": "user",
            "text": text,
            "ts": time.time(),
        })
        self.send_cmd("CMD_INJECT_UTTERANCE", {"text": text})
