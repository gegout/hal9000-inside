"""Home View for HAL 9000 Desktop Interface.

Restrained 2001: A Space Odyssey instrument panel:
- Central procedural HAL lens with dynamic speech amplitude glow.
- Status indicators: Local & Remote model connectivity, route, active backend.
- Mood and self-state: nominal / suspicious / concerned / defensive, CPU load, memory pressure, sleep reports.
- Cognitive telemetry: Activity state, curiosity queue counters, sleep notes written.
- Second-thought decision, model-estimated confidence/uncertainty, current question.
- Primary mode controls: Renewable PTT lease button, sleep toggle, mute toggle.
- Disconnected banner with "Start HAL" action when HAL process is offline.
"""

from __future__ import annotations

import html
import subprocess
import time
from typing import Any, Callable, Dict, Optional

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw, GLib, Gdk

from .lens import HalLensWidget
from ..ipc.protocol import MessageType


class HomeView(Gtk.Box):
    """Home view instrument panel."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.send_cmd = send_cmd
        self._ptt_lease_timer: Optional[int] = None
        self._ptt_holding = False

        self.set_margin_top(16)
        self.set_margin_bottom(16)
        self.set_margin_start(16)
        self.set_margin_end(16)

        # Scrolled container for responsive narrow layout
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_vexpand(True)
        scrolled.set_hexpand(True)
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(scrolled)

        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        scrolled.set_child(content_box)

        # 1. Disconnection / Offline Banner
        self.banner_revealer = Gtk.Revealer()
        self.banner_revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
        banner_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        banner_box.add_css_class("hal-offline-banner")
        
        banner_lbl = Gtk.Label(label="HAL 9000 Core is offline", xalign=0.0)
        banner_lbl.set_hexpand(True)
        banner_box.append(banner_lbl)

        start_btn = Gtk.Button(label="Start HAL")
        start_btn.add_css_class("suggested-action")
        start_btn.connect("clicked", self._on_start_hal_clicked)
        banner_box.append(start_btn)

        self.banner_revealer.set_child(banner_box)
        content_box.append(self.banner_revealer)

        # 2. Central Eye Lens
        lens_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        lens_container.set_halign(Gtk.Align.CENTER)
        
        self.lens = HalLensWidget(size=140)
        lens_container.append(self.lens)

        self.status_sublabel = Gtk.Label(label="OFFLINE")
        self.status_sublabel.add_css_class("hal-lens-status")
        lens_container.append(self.status_sublabel)

        content_box.append(lens_container)

        # 3. Model Connections Card
        conn_group = Adw.PreferencesGroup()
        conn_group.set_title("MODEL CONNECTIONS")

        self.row_local = Adw.ActionRow()
        self.row_local.set_title("Local Model")
        self.row_local.set_subtitle("SmolLM3-3B (intel-gpu)")
        self.lbl_local_badge = Gtk.Label(label="Ready")
        self.lbl_local_badge.add_css_class("hal-badge-nominal")
        self.row_local.add_suffix(self.lbl_local_badge)
        conn_group.add(self.row_local)

        self.row_remote = Adw.ActionRow()
        self.row_remote.set_title("Remote Model")
        self.row_remote.set_subtitle("OpenRouter / Gemini 2.5 Flash")
        self.lbl_remote_badge = Gtk.Label(label="Reachable")
        self.lbl_remote_badge.add_css_class("hal-badge-nominal")
        self.row_remote.add_suffix(self.lbl_remote_badge)
        conn_group.add(self.row_remote)

        content_box.append(conn_group)

        # 4. Cognitive & Interoceptive Telemetry Card
        telem_group = Adw.PreferencesGroup()
        telem_group.set_title("COGNITIVE TELEMETRY &amp; MOOD")

        self.row_mood = Adw.ActionRow()
        self.row_mood.set_title("Mood &amp; Interoception")
        self.row_mood.set_subtitle("Nominal • CPU: 0.12 • Pressure: 0.0%")
        telem_group.add(self.row_mood)

        self.row_curiosity = Adw.ActionRow()
        self.row_curiosity.set_title("Curiosity Queue")
        self.row_curiosity.set_subtitle("Questions: 0/20 answered • Sleep notes: 0")
        telem_group.add(self.row_curiosity)

        self.row_second_thought = Adw.ActionRow()
        self.row_second_thought.set_title("Second Thought")
        self.row_second_thought.set_subtitle("Intended action: standby • Confidence: 0.95 (Model est.)")
        telem_group.add(self.row_second_thought)

        self.row_question = Adw.ExpanderRow()
        self.row_question.set_title("Active Exploration Question")
        self.row_question.set_subtitle("None")
        self.lbl_question_full = Gtk.Label(label="No active research question.", wrap=True, xalign=0.0)
        self.lbl_question_full.set_margin_top(8)
        self.lbl_question_full.set_margin_bottom(8)
        self.lbl_question_full.set_margin_start(12)
        self.lbl_question_full.set_margin_end(12)
        self.row_question.add_row(self.lbl_question_full)
        telem_group.add(self.row_question)

        content_box.append(telem_group)

        # 5. Primary Mode Controls
        controls_group = Adw.PreferencesGroup()
        controls_group.set_title("OPERATIONAL CONTROLS")

        ctrl_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        ctrl_box.set_homogeneous(True)
        ctrl_box.set_margin_top(6)
        ctrl_box.set_margin_bottom(6)

        # PTT Press-and-Hold Button
        self.btn_ptt = Gtk.Button(label="🎙 Hold to Talk")
        self.btn_ptt.add_css_class("hal-ptt-btn")
        
        gesture_click = Gtk.GestureClick.new()
        gesture_click.connect("pressed", self._on_ptt_pressed)
        gesture_click.connect("released", self._on_ptt_released)
        self.btn_ptt.add_controller(gesture_click)
        ctrl_box.append(self.btn_ptt)

        # Sleep / Wake Button
        self.btn_sleep = Gtk.Button(label="🌙 Sleep")
        self.btn_sleep.connect("clicked", self._on_sleep_toggle)
        ctrl_box.append(self.btn_sleep)

        # Mute Output Toggle
        self.btn_mute = Gtk.ToggleButton(label="🔊 Mute Speech")
        self.btn_mute.connect("toggled", self._on_mute_toggle)
        ctrl_box.append(self.btn_mute)

        controls_group.add(ctrl_box)
        content_box.append(controls_group)

    def set_connected(self, connected: bool) -> None:
        """Update view connection state."""
        self.banner_revealer.set_reveal_child(not connected)
        if not connected:
            self.lens.set_state("disconnected")
            self.status_sublabel.set_text("OFFLINE")
            self.lbl_local_badge.set_text("Offline")
            self.lbl_local_badge.set_css_classes(["hal-badge-error"])
            self.lbl_remote_badge.set_text("Offline")
            self.lbl_remote_badge.set_css_classes(["hal-badge-error"])
        else:
            self.lens.set_state("idle")
            self.status_sublabel.set_text("IDLE • READY")

    def update_status(self, payload: Dict[str, Any]) -> None:
        """Update from STATUS IPC event or snapshot."""
        state = payload.get("state", "idle")
        self.lens.set_state(state)
        self.status_sublabel.set_text(state.upper())

        local_ready = payload.get("local_ready", True)
        local_model = payload.get("local_model", "smollm3-3b")
        engine = payload.get("engine", "intel-gpu")
        self.row_local.set_subtitle(f"{local_model} ({engine})")
        if local_ready:
            self.lbl_local_badge.set_text("Ready")
            self.lbl_local_badge.set_css_classes(["hal-badge-nominal"])
        else:
            self.lbl_local_badge.set_text("Unavailable")
            self.lbl_local_badge.set_css_classes(["hal-badge-error"])

        remote_reach = payload.get("remote_reachable", True)
        remote_model = payload.get("remote_model", "openrouter / gemini-2.5-flash")
        self.row_remote.set_subtitle(remote_model)
        if remote_reach:
            self.lbl_remote_badge.set_text("Reachable")
            self.lbl_remote_badge.set_css_classes(["hal-badge-nominal"])
        else:
            self.lbl_remote_badge.set_text("Offline")
            self.lbl_remote_badge.set_css_classes(["hal-badge-warning"])

        muted = payload.get("muted", False)
        if self.btn_mute.get_active() != muted:
            self.btn_mute.set_active(muted)

        is_sleeping = (state == "sleeping")
        self.btn_sleep.set_label("☀️ Wake" if is_sleeping else "🌙 Sleep")

    def update_mood(self, payload: Dict[str, Any]) -> None:
        """Update from MOOD IPC event."""
        mood = payload.get("mood", "nominal")
        cpu = payload.get("cpu_load", 0.0)
        mem = payload.get("mem_pressure", 0.0)
        mem_str = f"{mem:.1f}%" if mem is not None else "N/A"
        self.row_mood.set_subtitle(f"Mood: {mood.capitalize()} • CPU: {cpu:.2f} • PSI Mem: {mem_str}")

    def update_cognitive_activity(self, payload: Dict[str, Any]) -> None:
        """Update curiosity and second thought records."""
        q_cur = payload.get("curiosity_done", 0)
        q_tot = payload.get("curiosity_total", 0)
        notes = payload.get("notes_added", 0)
        self.row_curiosity.set_subtitle(f"Questions: {q_cur}/{q_tot} answered • Sleep notes: {notes}")

        st_act = payload.get("intended_action", "standby")
        st_conf = payload.get("confidence", 0.95)
        self.row_second_thought.set_subtitle(
            f"Action: {st_act} • Conf: {st_conf:.2f} (Model estimate)"
        )

        active_q = payload.get("active_question")
        if active_q:
            self.row_question.set_subtitle(active_q[:40] + ("..." if len(active_q) > 40 else ""))
            self.lbl_question_full.set_text(active_q)

    def _on_start_hal_clicked(self, btn: Gtk.Button) -> None:
        """Trigger HAL background process launch via supported wrapper."""
        btn.set_sensitive(False)
        try:
            subprocess.Popen(["hal9000-inside", "run"])
        except Exception:
            try:
                subprocess.Popen(["python3", "-m", "hal9000_inside.cli.main", "run"])
            except Exception as e:
                self.status_sublabel.set_text(f"Launch failed: {e}")
        GLib.timeout_add(3000, lambda: btn.set_sensitive(True) or False)

    def _on_ptt_pressed(self, gesture, n_press, x, y) -> None:
        """PTT button pressed; start renewable lease loop."""
        self._ptt_holding = True
        self.btn_ptt.add_css_class("hal-ptt-active")
        self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 1.2})
        
        # Renewable lease heartbeat every 500ms while held
        if self._ptt_lease_timer:
            GLib.source_remove(self._ptt_lease_timer)
        self._ptt_lease_timer = GLib.timeout_add(500, self._renew_ptt_tick)

    def _on_ptt_released(self, gesture, n_press, x, y) -> None:
        """PTT button released; terminate lease immediately."""
        self._ptt_holding = False
        self.btn_ptt.remove_css_class("hal-ptt-active")
        if self._ptt_lease_timer:
            GLib.source_remove(self._ptt_lease_timer)
            self._ptt_lease_timer = None
        self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 0.0})

    def _renew_ptt_tick(self) -> bool:
        if self._ptt_holding:
            self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 1.2})
            return GLib.SOURCE_CONTINUE
        return GLib.SOURCE_REMOVE

    def _on_sleep_toggle(self, btn: Gtk.Button) -> None:
        if btn.get_label().endswith("Wake"):
            self.send_cmd(MessageType.CMD_WAKE_UP, {})
        else:
            self.send_cmd(MessageType.CMD_ENTER_SLEEP, {})

    def _on_mute_toggle(self, btn: Gtk.ToggleButton) -> None:
        is_muted = btn.get_active()
        self.send_cmd(MessageType.CMD_SET_MUTE, {"muted": is_muted})
