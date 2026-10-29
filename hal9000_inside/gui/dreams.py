"""Dreams View for HAL 9000 Desktop Interface.

Presents sleep cycle records and autonomous curiosity explorations:
- Chronological sleep sessions with timestamps, durations, and budget consumption.
- Questions explored during endogenous curiosity cycles.
- Proposed vs validated vs applied learning changes.
- Honest empty state when no sleep records exist yet.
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


class DreamsView(Gtk.Box):
    """Dreams and autonomous consolidation panel."""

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

        self.content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.scrolled.set_child(self.content_box)

        # Empty state status page (default when no dreams yet)
        self.empty_page = Adw.StatusPage()
        self.empty_page.set_icon_name("weather-clear-night-symbolic")
        self.empty_page.set_title("No Sleep Records")
        self.empty_page.set_description("HAL has not completed an autonomous sleep or consolidation cycle yet.")
        self.content_box.append(self.empty_page)

        # Container for dream cards
        self.cards_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.cards_box.set_visible(False)
        self.content_box.append(self.cards_box)

    def add_sleep_session(self, session: Dict[str, Any]) -> None:
        """Add a completed sleep cycle record."""
        self.empty_page.set_visible(False)
        self.cards_box.set_visible(True)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        card.add_css_class("hal-dream-card")

        ts = session.get("ts", time.time())
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        duration = float(session.get("duration_seconds", 0.0))
        dur_str = f"{duration:.1f}s" if duration < 60 else f"{duration / 60.0:.1f}m"

        # Header
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        lbl_title = Gtk.Label()
        lbl_title.set_markup(f"<b>🌙 SLEEP CYCLE</b> <span alpha='60%'>{time_str}</span>")
        lbl_title.set_xalign(0.0)
        lbl_title.set_hexpand(True)
        header.append(lbl_title)

        badge_dur = Gtk.Label()
        badge_dur.set_markup(f"<span size='small' foreground='#9141ac'>{dur_str}</span>")
        header.append(badge_dur)
        card.append(header)

        # Telemetry & Budget
        tokens = session.get("tokens_used", 0)
        fetches = session.get("web_fetches_used", 0)
        notes = session.get("notes_added", 0)
        q_explored = session.get("questions_explored", [])

        meta_lbl = Gtk.Label(xalign=0.0, wrap=True)
        meta_lbl.set_markup(
            f"Budget: <b>{tokens}</b> tokens • <b>{fetches}</b> web fetches • <b>{notes}</b> memory notes added"
        )
        card.append(meta_lbl)

        # Questions explored
        if q_explored:
            expander = Gtk.Expander(label=f"Explored Questions ({len(q_explored)})")
            q_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            q_box.set_margin_top(4)
            for q in q_explored:
                q_lbl = Gtk.Label(label=f"• {q}", wrap=True, selectable=True, xalign=0.0)
                q_box.append(q_lbl)
            expander.set_child(q_box)
            card.append(expander)

        # Learnings / tunables changes
        learnings = session.get("learnings", [])
        if learnings:
            exp_l = Gtk.Expander(label=f"Consolidated Self-Model Tunables ({len(learnings)})")
            l_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            l_box.set_margin_top(4)
            for l in learnings:
                l_lbl = Gtk.Label(label=f"✔ {l}", wrap=True, selectable=True, xalign=0.0)
                l_box.append(l_lbl)
            exp_l.set_child(l_box)
            card.append(exp_l)

        self.cards_box.append(card)
