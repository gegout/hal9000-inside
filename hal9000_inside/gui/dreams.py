"""Dreams View for HAL 9000 Desktop Interface with Sci-Fi Sleep Telemetry.

Features:
- Sleep cycle records with timestamps, durations, and budget telemetry.
- Curiosity research questions explored.
- Clean minimal sci-fi cards.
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

        self.content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.scrolled.set_child(self.content_box)

        # Empty state status page (default when no dreams yet)
        self.empty_page = Adw.StatusPage()
        self.empty_page.set_icon_name("weather-clear-night-symbolic")
        self.empty_page.set_title("No Sleep Telemetry")
        self.empty_page.set_description("Consolidation and curiosity cycles run automatically when idle.")
        self.content_box.append(self.empty_page)

        # Container for dream cards
        self.cards_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.cards_box.set_visible(False)
        self.content_box.append(self.cards_box)

    def add_sleep_session(self, session: Any) -> None:
        """Add a completed sleep cycle record or dream topic string."""
        self.empty_page.set_visible(False)
        self.cards_box.set_visible(True)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        card.add_css_class("hal-dream-card")

        if isinstance(session, str):
            # Formatted dream string
            header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            icon = Gtk.Image.new_from_icon_name("weather-clear-night-symbolic")
            icon.set_pixel_size(14)
            header.append(icon)

            lbl_title = Gtk.Label()
            lbl_title.set_markup("<b>DREAM SYNTHESIS</b>")
            lbl_title.set_xalign(0.0)
            lbl_title.set_hexpand(True)
            header.append(lbl_title)
            card.append(header)

            lbl_dream = Gtk.Label(label=session, wrap=True, xalign=0.0, selectable=True)
            card.append(lbl_dream)
            self.cards_box.append(card)
            return

        ts = session.get("ts", time.time())
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        duration = float(session.get("duration_seconds", 0.0))
        dur_str = f"{duration:.1f}s" if duration < 60 else f"{duration / 60.0:.1f}m"

        # Header
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        
        icon = Gtk.Image.new_from_icon_name("weather-clear-night-symbolic")
        icon.set_pixel_size(14)
        header.append(icon)

        lbl_title = Gtk.Label()
        lbl_title.set_markup(f"<b>SLEEP CYCLE</b> <span alpha='50%'>{time_str}</span>")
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
            f"Budget: <b>{tokens}</b> tokens • <b>{fetches}</b> fetches • <b>{notes}</b> memory notes"
        )
        card.append(meta_lbl)

        # Questions explored
        if q_explored:
            expander = Gtk.Expander(label=f"Explored Questions ({len(q_explored)})")
            q_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            q_box.set_margin_top(4)
            for q in q_explored:
                lbl_q = Gtk.Label(label=f"• {q}", wrap=True, xalign=0.0)
                q_box.append(lbl_q)
            expander.set_child(q_box)
            card.append(expander)

        self.cards_box.append(card)
