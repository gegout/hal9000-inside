"""Mind View for HAL 9000 Desktop Interface with Sci-Fi Cognitive Flow.

Renders structured cognitive records matching the 🧠 stdout brain view:
- Icon-led cognitive stages: Second Thought, Deep Search, Findings, Reflection.
- Operational decisions and uncalibrated confidence/uncertainty.
- Concise sci-fi data chips for queries and evidence.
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


class MindView(Gtk.Box):
    """Mind view panel presenting structured cognitive events."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.send_cmd = send_cmd

        self.set_margin_top(10)
        self.set_margin_bottom(10)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # Scrolled container
        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_vexpand(True)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(self.scrolled)

        self.events_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.scrolled.set_child(self.events_box)

    def add_event(self, event: Dict[str, Any]) -> None:
        """Add a structured brain event to the mind timeline."""
        evt_type = event.get("event", "SECOND_THOUGHT")
        ts = event.get("ts", time.time())
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        card.add_css_class("hal-mind-card")

        # Header
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        
        lbl_type = Gtk.Label()
        lbl_type.set_xalign(0.0)
        lbl_type.set_hexpand(True)

        if evt_type == "SECOND_THOUGHT":
            lbl_type.set_markup(f"<b>SECOND THOUGHT</b> <span alpha='50%'>{time_str}</span>")
            card.add_css_class("hal-mind-st")
        elif evt_type == "DEEP_SEARCH":
            lbl_type.set_markup(f"<b>DEEP SEARCH</b> <span alpha='50%'>{time_str}</span>")
            card.add_css_class("hal-mind-search")
        elif evt_type == "FINDINGS":
            lbl_type.set_markup(f"<b>FINDINGS</b> <span alpha='50%'>{time_str}</span>")
            card.add_css_class("hal-mind-findings")
        elif evt_type == "CONTEXT":
            lbl_type.set_markup(f"<b>CONTEXT SNAPSHOT</b> <span alpha='50%'>{time_str}</span>")
            card.add_css_class("hal-mind-context")
        elif evt_type == "REFLECTION":
            lbl_type.set_markup(f"<b>REFLECTION &amp; LEARNING</b> <span alpha='50%'>{time_str}</span>")
            card.add_css_class("hal-mind-reflect")
        else:
            lbl_type.set_markup(f"<b>{html.escape(evt_type)}</b> <span alpha='50%'>{time_str}</span>")

        header.append(lbl_type)

        # Decision or Status Badge
        decision = event.get("decision")
        if decision:
            badge = Gtk.Label()
            badge.set_markup(f"<span size='small' weight='bold' foreground='#00e5ff'>{html.escape(str(decision).upper())}</span>")
            header.append(badge)

        card.append(header)

        # Body items
        body_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)

        if "action" in event or "confidence" in event:
            act = event.get("action", "none")
            conf = event.get("confidence")
            unc = event.get("uncertainty")
            meta_str = f"Action: <b>{html.escape(str(act))}</b>"
            if conf is not None:
                meta_str += f" • Conf: {conf:.2f}"
            if unc is not None:
                meta_str += f" • Unc: {unc:.2f}"
            lbl_meta = Gtk.Label(xalign=0.0, wrap=True)
            lbl_meta.set_markup(f"<span size='small'>{meta_str}</span>")
            body_box.append(lbl_meta)

        summary = event.get("summary")
        if summary:
            lbl_summary = Gtk.Label(label=str(summary), wrap=True, xalign=0.0, selectable=True)
            body_box.append(lbl_summary)

        queries = event.get("queries")
        if queries:
            lbl_q = Gtk.Label(
                label="Searches: " + ", ".join(f"\"{q}\"" for q in queries),
                xalign=0.0, wrap=True
            )
            body_box.append(lbl_q)

        evidence = event.get("evidence")
        if evidence:
            ev_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            ev_box.set_margin_top(2)
            for item in evidence:
                url = item.get("url") or item.get("source") or str(item)
                lbl_ev = Gtk.LinkButton.new_with_label(url, item.get("title") or url[:45] + "...")
                lbl_ev.set_halign(Gtk.Align.START)
                ev_box.append(lbl_ev)
            body_box.append(ev_box)

        card.append(body_box)
        self.events_box.append(card)

        # Auto-scroll to latest
        adj = self.scrolled.get_vadjustment()
        if adj.get_upper() - adj.get_value() - adj.get_page_size() < 100:
            GLib.idle_add(lambda: adj.set_value(adj.get_upper() - adj.get_page_size()) or False)
