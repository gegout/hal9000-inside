r"""Mind View for HAL 9000 Desktop Interface.

Renders structured cognitive records matching the 🧠 stdout brain view:
- Second-thought operational summaries, decisions, and intended actions.
- Model-reported confidence and uncertainty estimates (explicitly marked uncalibrated).
- Deep search lifecycles, queries, and deduplicated evidence URLs.
- Context summaries (local & remote $\le 64$ tokens).
- Never displays raw chain-of-thought, hidden analysis, or system prompts.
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

        self.set_margin_top(12)
        self.set_margin_bottom(12)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # Scrolled container
        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_vexpand(True)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(self.scrolled)

        self.events_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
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
            lbl_type.set_markup(f"<b>🧠 SECOND THOUGHT</b> <span alpha='60%'>{time_str}</span>")
            card.add_css_class("hal-mind-st")
        elif evt_type == "DEEP_SEARCH":
            lbl_type.set_markup(f"<b>🔍 DEEP SEARCH</b> <span alpha='60%'>{time_str}</span>")
            card.add_css_class("hal-mind-search")
        elif evt_type == "FINDINGS":
            lbl_type.set_markup(f"<b>📑 FINDINGS</b> <span alpha='60%'>{time_str}</span>")
            card.add_css_class("hal-mind-findings")
        elif evt_type == "CONTEXT":
            lbl_type.set_markup(f"<b>🌐 CONTEXT SNAPSHOT</b> <span alpha='60%'>{time_str}</span>")
            card.add_css_class("hal-mind-context")
        elif evt_type == "REFLECTION":
            lbl_type.set_markup(f"<b>✨ REFLECTION & LEARNING</b> <span alpha='60%'>{time_str}</span>")
            card.add_css_class("hal-mind-reflect")
        else:
            lbl_type.set_markup(f"<b>COGNITION: {html.escape(evt_type)}</b> <span alpha='60%'>{time_str}</span>")

        header.append(lbl_type)

        # Decision or Status Badge
        decision = event.get("decision")
        if decision:
            badge = Gtk.Label()
            badge.set_markup(f"<span size='small' weight='bold' foreground='#3584e4'>{html.escape(str(decision).upper())}</span>")
            header.append(badge)

        card.append(header)

        # Body items
        body_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)

        # Intended action & confidence
        if "action" in event or "confidence" in event:
            act = event.get("action", "none")
            conf = event.get("confidence")
            unc = event.get("uncertainty")
            meta_str = f"Action: <b>{html.escape(str(act))}</b>"
            if conf is not None:
                meta_str += f" • Conf: {conf:.2f} <i>(Model estimate)</i>"
            if unc is not None:
                meta_str += f" • Uncertainty: {unc:.2f}"
            lbl_meta = Gtk.Label(wrap=True, xalign=0.0)
            lbl_meta.set_markup(meta_str)
            body_box.append(lbl_meta)

        # Summary or Text
        summary = event.get("summary") or event.get("text")
        if summary:
            lbl_sum = Gtk.Label(label=str(summary), wrap=True, selectable=True, xalign=0.0)
            lbl_sum.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            body_box.append(lbl_sum)

        # Evidence URLs
        evidence = event.get("evidence", [])
        if evidence:
            expander = Gtk.Expander(label=f"Evidence Links ({len(evidence)})")
            exp_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            exp_box.set_margin_top(4)
            for url in evidence:
                u_lbl = Gtk.Label(label=f"• {url}", wrap=True, selectable=True, xalign=0.0)
                exp_box.append(u_lbl)
            expander.set_child(exp_box)
            body_box.append(expander)

        card.append(body_box)
        self.events_box.append(card)

        GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        adj = self.scrolled.get_vadjustment()
        adj.set_value(adj.get_upper() - adj.get_page_size())
        return False
