"""Mind View for HAL 9000 Desktop Interface with Sci-Fi Cognitive Flow.

Presents:
- Overview header with an explanation of HAL 9000's Second Thoughts & Cognitive Pipeline.
- Last 5 Second Thoughts (autonomous evaluation of dialogue, corrections, facts, confidence).
- Last 5 Dreams & Autonomous Consolidations (curiosity exploration and synthesis during sleep).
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
    """Mind view panel presenting structured cognitive reflection and sleep consolidation."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.send_cmd = send_cmd

        self.set_margin_top(14)
        self.set_margin_bottom(14)
        self.set_margin_start(16)
        self.set_margin_end(16)

        # Scrolled container
        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_vexpand(True)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(self.scrolled)

        self.main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        self.scrolled.set_child(self.main_box)

        # 1. Header explanation card
        self._build_header_card()

        # 2. Section: Last 5 Second Thoughts
        self.st_header = Gtk.Label()
        self.st_header.set_xalign(0.0)
        self.st_header.set_markup(
            "<span font_desc='monospace 9' weight='bold' letter_spacing='1500' foreground='#00e5ff'>"
            "HAL 9000 // SECOND THOUGHTS &amp; COGNITIVE REFLECTION (LAST 5)"
            "</span>"
        )
        self.main_box.append(self.st_header)

        self.st_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.main_box.append(self.st_container)

        self.st_empty = Gtk.Label()
        self.st_empty.set_xalign(0.0)
        self.st_empty.set_markup("<span alpha='60%' size='small'><i>No recent second thoughts recorded.</i></span>")
        self.st_container.append(self.st_empty)

        # Separator
        sep = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
        sep.set_margin_top(4)
        sep.set_margin_bottom(4)
        self.main_box.append(sep)

        # 3. Section: Last 5 Dreams & Autonomous Consolidations
        self.dreams_header = Gtk.Label()
        self.dreams_header.set_xalign(0.0)
        self.dreams_header.set_markup(
            "<span font_desc='monospace 9' weight='bold' letter_spacing='1500' foreground='#a371f7'>"
            "HAL 9000 // SLEEP CONSOLIDATION &amp; DREAMS (LAST 5)"
            "</span>"
        )
        self.main_box.append(self.dreams_header)

        self.dreams_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.main_box.append(self.dreams_container)

        self.dreams_empty = Gtk.Label()
        self.dreams_empty.set_xalign(0.0)
        self.dreams_empty.set_markup("<span alpha='60%' size='small'><i>No autonomous sleep consolidation records available.</i></span>")
        self.dreams_container.append(self.dreams_empty)

        self._second_thoughts_cache: List[Dict[str, Any]] = []
        self._dreams_cache: List[Any] = []

    def _build_header_card(self) -> None:
        """Construct the informational description banner explaining Second Thoughts."""
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        card.add_css_class("hal-mind-card")
        card.add_css_class("hal-mind-info-banner")

        title = Gtk.Label(xalign=0.0)
        title.set_markup(
            "<span font_desc='monospace 10' weight='heavy' foreground='#00e5ff'>"
            "🧠 COGNITIVE ARCHITECTURE // SECOND THOUGHT PIPELINE"
            "</span>"
        )
        card.append(title)

        desc = Gtk.Label(xalign=0.0, wrap=True)
        desc.set_markup(
            "<span size='small' foreground='#c0c8d8'>"
            "HAL 9000 maintains an asynchronous cognitive reflection loop operating in the background. "
            "After spoken turns, HAL's higher-tier reasoning engine scrutinizes the exchange to evaluate validity, "
            "determine if immediate clarification or correction is required, extract persistent memory facts, "
            "and dispatch autonomous research queries.\n\n"
            "During idle sleep cycles, HAL synthesizes open curiosities into consolidated memory dreams."
            "</span>"
        )
        card.append(desc)
        self.main_box.append(card)

    def set_second_thoughts(self, thoughts: List[Dict[str, Any]]) -> None:
        """Update the list of the last 5 second thoughts."""
        self._second_thoughts_cache = thoughts[-5:]
        self._render_second_thoughts()

    def set_dreams(self, dreams: List[Any]) -> None:
        """Update the list of the last 5 dreams."""
        # Filter out dummy/synthetic placeholders like 'autonomous cognitive synthesis #123'
        filtered = [
            d for d in dreams
            if not (isinstance(d, str) and d.strip().startswith("autonomous cognitive synthesis #"))
        ]
        chosen = filtered if filtered else dreams
        self._dreams_cache = chosen[-5:]
        self._render_dreams()

    def add_event(self, event: Dict[str, Any]) -> None:
        """Append or prepend a real-time cognitive event."""
        self._second_thoughts_cache.append(event)
        if len(self._second_thoughts_cache) > 5:
            self._second_thoughts_cache = self._second_thoughts_cache[-5:]
        self._render_second_thoughts()

    def add_dream(self, dream: Any) -> None:
        """Add a newly completed dream or sleep cycle."""
        if isinstance(dream, str) and dream.strip().startswith("autonomous cognitive synthesis #"):
            return
        self._dreams_cache.append(dream)
        if len(self._dreams_cache) > 5:
            self._dreams_cache = self._dreams_cache[-5:]
        self._render_dreams()

    def _render_second_thoughts(self) -> None:
        # Clear container
        while child := self.st_container.get_first_child():
            self.st_container.remove(child)

        if not self._second_thoughts_cache:
            self.st_container.append(self.st_empty)
            return

        for item in reversed(self._second_thoughts_cache):
            card = self._create_thought_card(item)
            self.st_container.append(card)

    def _render_dreams(self) -> None:
        # Clear container
        while child := self.dreams_container.get_first_child():
            self.dreams_container.remove(child)

        if not self._dreams_cache:
            self.dreams_container.append(self.dreams_empty)
            return

        for item in reversed(self._dreams_cache):
            card = self._create_dream_card(item)
            self.dreams_container.append(card)

    def _create_thought_card(self, item: Dict[str, Any]) -> Gtk.Box:
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
        card.add_css_class("hal-mind-card")
        card.add_css_class("hal-mind-st")

        # Top line: Decision badge + Timestamp + Confidence
        top_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        
        decision = str(item.get("decision", "NO_RESPONSE_NEEDED")).upper()
        dec_color = "#00e5ff" if "ADDITION" in decision or "SPEAK" in decision else "#57e389"
        if "CORRECT" in decision or "ALERT" in decision:
            dec_color = "#ff7800"

        badge = Gtk.Label()
        badge.set_markup(
            f"<span font_desc='monospace 8' weight='heavy' background='#1c2333' foreground='{dec_color}'> "
            f"[{html.escape(decision)}] "
            f"</span>"
        )
        badge.set_xalign(0.0)
        top_box.append(badge)

        ts_val = item.get("ts")
        time_str = ""
        if ts_val:
            try:
                time_str = datetime.datetime.fromtimestamp(ts_val).strftime("%H:%M:%S")
            except Exception:
                time_str = str(ts_val)
        lbl_ts = Gtk.Label(xalign=0.0)
        lbl_ts.set_hexpand(True)
        lbl_ts.set_markup(f"<span font_desc='monospace 8' alpha='55%'>{html.escape(time_str)}</span>")
        top_box.append(lbl_ts)

        conf = item.get("confidence")
        if conf is not None:
            lbl_conf = Gtk.Label(xalign=1.0)
            lbl_conf.set_markup(f"<span font_desc='monospace 8' foreground='#8da0b6'>Conf: <b>{conf:.2f}</b></span>")
            top_box.append(lbl_conf)

        card.append(top_box)

        # Summary / Thought description
        summary = item.get("summary") or item.get("description") or item.get("text") or item.get("remote_context_summary")
        if not summary or str(summary).strip().upper() == decision:
            if "NO_RESPONSE" in decision:
                summary = "Dialogue turn verified. Spoken follow-up or correction not required."
            elif "LOCAL_ANSWERED" in decision:
                summary = "Cognitive turn processed locally with high confidence."
            else:
                summary = f"Cognitive assessment completed: {decision}."

        if summary:
            lbl_sum = Gtk.Label(xalign=0.0, wrap=True, selectable=True)
            lbl_sum.set_markup(f"<span size='small' foreground='#e0e2e8'>{html.escape(str(summary))}</span>")
            card.append(lbl_sum)

        # Research queries if any
        queries = item.get("queries") or item.get("research_queries")
        if queries and isinstance(queries, list) and len(queries) > 0:
            q_str = ", ".join(f"\"{html.escape(str(q))}\"" for q in queries)
            lbl_q = Gtk.Label(xalign=0.0, wrap=True)
            lbl_q.set_markup(f"<span font_desc='monospace 8' foreground='#00e5ff'>🔍 Queries: {q_str}</span>")
            card.append(lbl_q)

        # Extracted facts
        facts = item.get("facts") or item.get("facts_to_remember")
        if facts and isinstance(facts, list) and len(facts) > 0:
            facts_lines = []
            for f in facts[:3]:
                f_txt = f.get("text") if isinstance(f, dict) else str(f)
                facts_lines.append(f"• {html.escape(f_txt)}")
            lbl_f = Gtk.Label(xalign=0.0, wrap=True)
            lbl_f.set_markup(f"<span size='small' foreground='#57e389'><b>Learned Facts:</b>\n" + "\n".join(facts_lines) + "</span>")
            card.append(lbl_f)

        return card

    def _create_dream_card(self, dream: Any) -> Gtk.Box:
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        card.add_css_class("hal-mind-card")
        card.add_css_class("hal-mind-dream")

        # Top line
        top_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        lbl_badge = Gtk.Label(xalign=0.0)
        lbl_badge.set_markup(
            "<span font_desc='monospace 8' weight='bold' background='#231c33' foreground='#a371f7'> [SLEEP SYNTHESIS] </span>"
        )
        top_box.append(lbl_badge)

        ts_str = ""
        if isinstance(dream, dict):
            ts = dream.get("timestamp") or dream.get("ts")
            if ts:
                ts_str = str(ts)[:19].replace("T", " ")
        lbl_ts = Gtk.Label(xalign=0.0)
        lbl_ts.set_hexpand(True)
        lbl_ts.set_markup(f"<span font_desc='monospace 8' alpha='55%'>{html.escape(ts_str)}</span>")
        top_box.append(lbl_ts)
        card.append(top_box)

        # Dream body
        if isinstance(dream, dict):
            topic = dream.get("topic") or dream.get("active_question") or dream.get("summary") or dream.get("dream") or str(dream)
            notes_count = dream.get("notes_added") or dream.get("curiosity_done")
            notes_str = f" <span size='small' alpha='60%'>(notes added: {notes_count})</span>" if notes_count is not None else ""
        else:
            topic = str(dream)
            notes_str = ""

        lbl_desc = Gtk.Label(xalign=0.0, wrap=True, selectable=True)
        lbl_desc.set_markup(f"<span size='small' foreground='#dfd4f8'>🌙 <i>{html.escape(topic)}</i>{notes_str}</span>")
        card.append(lbl_desc)

        return card
