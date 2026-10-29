"""Home View for HAL 9000 Desktop Interface with Ultra-Compact Sci-Fi HUD.

Streamlined flow:
- Central procedural HAL lens with HUD reticle and speech reactivity.
- Compact Status Tag with glowing cyan tech styling.
- Circular Floating Action Dock (Mute, Hold-to-Talk, Sleep).
- 2x2 Clean Metric Grid with icon + status indicator, removing verbose descriptions.
- Expandable diagnostic drawer for optional deep drill-down.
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
    """Ultra-compact sci-fi instrument panel Home view."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.send_cmd = send_cmd
        self._ptt_lease_timer: Optional[int] = None
        self._ptt_holding = False

        self.set_margin_top(8)
        self.set_margin_bottom(8)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # Scrolled container for narrow/responsive view
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_vexpand(True)
        scrolled.set_hexpand(True)
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.append(scrolled)

        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scrolled.set_child(content_box)

        # 1. Disconnection / Offline Banner
        self.banner_revealer = Gtk.Revealer()
        self.banner_revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
        banner_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        banner_box.add_css_class("hal-offline-banner")
        
        banner_icon = Gtk.Image.new_from_icon_name("network-server-symbolic")
        banner_box.append(banner_icon)

        banner_lbl = Gtk.Label(label="HAL OFFLINE", xalign=0.0)
        banner_lbl.set_hexpand(True)
        banner_box.append(banner_lbl)

        start_btn = Gtk.Button()
        start_btn.set_icon_name("media-playback-start-symbolic")
        start_btn.set_tooltip_text("Start HAL Daemon")
        start_btn.add_css_class("suggested-action")
        start_btn.connect("clicked", self._on_start_hal_clicked)
        banner_box.append(start_btn)

        self.banner_revealer.set_child(banner_box)
        content_box.append(self.banner_revealer)

        # 2. Central Eye Lens & Compact Status Tag
        lens_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        lens_container.set_halign(Gtk.Align.CENTER)
        lens_container.add_css_class("hal-lens-container")
        
        self.lens = HalLensWidget(size=110)
        lens_container.append(self.lens)

        self.status_sublabel = Gtk.Label(label="OFFLINE")
        self.status_sublabel.add_css_class("hal-lens-status")
        lens_container.append(self.status_sublabel)

        content_box.append(lens_container)

        # 3. Action HUD Dock (Clean Icon Controls: Mute, Hold-to-Talk, Sleep)
        dock_container = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        dock_container.set_halign(Gtk.Align.CENTER)

        action_dock = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        action_dock.add_css_class("hal-hud-dock")

        # Audio Mute Toggle Button (Left)
        self.btn_mute = Gtk.ToggleButton()
        self.btn_mute.set_icon_name("audio-volume-high-symbolic")
        self.btn_mute.set_tooltip_text("Mute speech")
        self.btn_mute.add_css_class("hal-hud-btn")
        self.btn_mute.connect("toggled", self._on_mute_toggle)
        action_dock.append(self.btn_mute)

        # Central PTT Button (Hold to Talk)
        self.btn_ptt = Gtk.Button()
        self.btn_ptt.set_icon_name("audio-input-microphone-symbolic")
        self.btn_ptt.set_tooltip_text("Press & hold to speak")
        self.btn_ptt.add_css_class("hal-hud-btn")
        self.btn_ptt.add_css_class("hal-hud-btn-ptt")
        
        gesture_click = Gtk.GestureClick.new()
        gesture_click.connect("pressed", self._on_ptt_pressed)
        gesture_click.connect("released", self._on_ptt_released)
        self.btn_ptt.add_controller(gesture_click)
        action_dock.append(self.btn_ptt)

        # Sleep / Wake Toggle Button (Right)
        self.btn_sleep = Gtk.Button()
        self.btn_sleep.set_icon_name("weather-clear-night-symbolic")
        self.btn_sleep.set_tooltip_text("Sleep / Wake")
        self.btn_sleep.add_css_class("hal-hud-btn")
        self.btn_sleep.connect("clicked", self._on_sleep_toggle)
        action_dock.append(self.btn_sleep)

        dock_container.append(action_dock)
        content_box.append(dock_container)

        # 4. Sci-Fi HUD Status Grid (Compact Minimalist 2x2 Grid)
        grid = Gtk.Grid()
        grid.set_column_spacing(8)
        grid.set_row_spacing(8)
        grid.set_column_homogeneous(True)

        # Tile 1: Local Model / GPU
        self.chip_local = self._create_hud_chip(
            icon_name="computer-symbolic",
            title="LOCAL",
            sub="SmolLM3",
            badge_text="READY",
            badge_css="hal-badge-nominal"
        )
        grid.attach(self.chip_local["box"], 0, 0, 1, 1)

        # Tile 2: Remote Neural Link
        self.chip_remote = self._create_hud_chip(
            icon_name="network-transmit-receive-symbolic",
            title="REMOTE",
            sub="OpenRouter",
            badge_text="ONLINE",
            badge_css="hal-badge-nominal"
        )
        grid.attach(self.chip_remote["box"], 1, 0, 1, 1)

        # Tile 3: Mood & Telemetry
        self.chip_mood = self._create_hud_chip(
            icon_name="speedometer-symbolic",
            title="SYSTEM",
            sub="CPU 0.1",
            badge_text="NOMINAL",
            badge_css="hal-badge-nominal"
        )
        grid.attach(self.chip_mood["box"], 0, 1, 1, 1)

        # Tile 4: Curiosity / Sleep Engine
        self.chip_curiosity = self._create_hud_chip(
            icon_name="applications-science-symbolic",
            title="CURIOSITY",
            sub="0 questions",
            badge_text="IDLE",
            badge_css="hal-badge-nominal"
        )
        grid.attach(self.chip_curiosity["box"], 1, 1, 1, 1)

        content_box.append(grid)

        # 5. Expandable Sci-Fi Telemetry Details (Keeps main interface ultra-clean)
        self.diag_expander = Gtk.Expander()
        self.diag_expander.set_label("DIAGNOSTICS")
        self.diag_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        self.diag_box.set_margin_top(4)
        self.diag_box.set_margin_bottom(4)
        self.diag_box.set_margin_start(6)
        self.diag_box.set_margin_end(6)

        self.lbl_second_thought = Gtk.Label(label="Action: standby • Conf: 0.95", xalign=0.0)
        self.lbl_second_thought.add_css_class("hal-hud-chip-sub")
        self.diag_box.append(self.lbl_second_thought)

        self.lbl_question = Gtk.Label(label="Exploration: None", xalign=0.0, wrap=True)
        self.lbl_question.add_css_class("hal-hud-chip-sub")
        self.diag_box.append(self.lbl_question)

        self.diag_expander.set_child(self.diag_box)
        content_box.append(self.diag_expander)

    def _create_hud_chip(self, icon_name: str, title: str, sub: str, badge_text: str, badge_css: str) -> Dict[str, Any]:
        """Create a compact HUD metric chip."""
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.add_css_class("hal-hud-chip")

        icon = Gtk.Image.new_from_icon_name(icon_name)
        icon.set_pixel_size(16)
        box.append(icon)

        text_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        text_vbox.set_hexpand(True)

        lbl_title = Gtk.Label(label=title, xalign=0.0)
        lbl_title.add_css_class("hal-hud-chip-label")
        text_vbox.append(lbl_title)

        lbl_sub = Gtk.Label(label=sub, xalign=0.0)
        lbl_sub.add_css_class("hal-hud-chip-sub")
        text_vbox.append(lbl_sub)
        box.append(text_vbox)

        lbl_badge = Gtk.Label(label=badge_text)
        lbl_badge.add_css_class(badge_css)
        box.append(lbl_badge)

        return {
            "box": box,
            "title": lbl_title,
            "sub": lbl_sub,
            "badge": lbl_badge,
            "icon": icon,
        }

    def set_connected(self, connected: bool) -> None:
        """Update view connection state."""
        self.banner_revealer.set_reveal_child(not connected)
        if not connected:
            self.lens.set_state("disconnected")
            self.status_sublabel.set_text("OFFLINE")
            self.chip_local["badge"].set_text("OFFLINE")
            self.chip_local["badge"].set_css_classes(["hal-badge-error"])
            self.chip_remote["badge"].set_text("OFFLINE")
            self.chip_remote["badge"].set_css_classes(["hal-badge-error"])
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
        self.chip_local["sub"].set_text(f"{local_model[:8]} ({engine[:5]})")
        if local_ready:
            self.chip_local["badge"].set_text("READY")
            self.chip_local["badge"].set_css_classes(["hal-badge-nominal"])
        else:
            self.chip_local["badge"].set_text("DOWN")
            self.chip_local["badge"].set_css_classes(["hal-badge-error"])

        remote_reach = payload.get("remote_reachable", True)
        self.chip_remote["sub"].set_text("OpenRouter")
        if remote_reach:
            self.chip_remote["badge"].set_text("ONLINE")
            self.chip_remote["badge"].set_css_classes(["hal-badge-nominal"])
        else:
            self.chip_remote["badge"].set_text("OFFLINE")
            self.chip_remote["badge"].set_css_classes(["hal-badge-warning"])

        muted = payload.get("muted", False)
        if self.btn_mute.get_active() != muted:
            self.btn_mute.set_active(muted)
        self.btn_mute.set_icon_name("audio-volume-muted-symbolic" if muted else "audio-volume-high-symbolic")

        is_sleeping = (state == "sleeping")
        self.btn_sleep.set_icon_name("night-light-symbolic" if is_sleeping else "weather-clear-night-symbolic")
        if is_sleeping:
            self.btn_sleep.add_css_class("hal-hud-btn-active")
        else:
            self.btn_sleep.remove_css_class("hal-hud-btn-active")

    def update_mood(self, payload: Dict[str, Any]) -> None:
        """Update from MOOD IPC event."""
        mood = payload.get("mood", "nominal")
        cpu = payload.get("cpu_load", 0.0)
        self.chip_mood["sub"].set_text(f"CPU {cpu:.2f}")
        self.chip_mood["badge"].set_text(mood[:7].upper())
        if mood == "nominal":
            self.chip_mood["badge"].set_css_classes(["hal-badge-nominal"])
        elif mood == "suspicious":
            self.chip_mood["badge"].set_css_classes(["hal-badge-warning"])
        else:
            self.chip_mood["badge"].set_css_classes(["hal-badge-error"])

    def update_cognitive_activity(self, payload: Dict[str, Any]) -> None:
        """Update curiosity and second thought records."""
        q_cur = payload.get("curiosity_done", 0)
        q_tot = payload.get("curiosity_total", 0)
        self.chip_curiosity["sub"].set_text(f"{q_cur}/{q_tot} q's")

        st_act = payload.get("intended_action", "standby")
        st_conf = payload.get("confidence", 0.95)
        self.lbl_second_thought.set_text(f"Action: {st_act} • Conf: {st_conf:.2f}")

        active_q = payload.get("active_question")
        if active_q:
            self.lbl_question.set_text(f"Q: {active_q[:60]}...")

    def _on_start_hal_clicked(self, btn: Gtk.Button) -> None:
        """Trigger HAL background process launch via supported wrapper."""
        btn.set_sensitive(False)
        try:
            subprocess.Popen(["hal9000-inside", "run"])
        except Exception:
            try:
                subprocess.Popen(["python3", "-m", "hal9000_inside.cli.main", "run"])
            except Exception as e:
                self.status_sublabel.set_text(f"ERR: {e}")
        GLib.timeout_add(3000, lambda: btn.set_sensitive(True) or False)

    def _on_ptt_pressed(self, gesture, n_press, x, y) -> None:
        """PTT button pressed; start renewable lease loop."""
        self._ptt_holding = True
        self.btn_ptt.add_css_class("hal-hud-btn-ptt-active")
        self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 1.2})
        
        # Renewable lease heartbeat every 500ms while held
        if self._ptt_lease_timer:
            GLib.source_remove(self._ptt_lease_timer)
        self._ptt_lease_timer = GLib.timeout_add(500, self._renew_ptt_tick)

    def _on_ptt_released(self, gesture, n_press, x, y) -> None:
        """PTT button released; terminate lease immediately."""
        self._ptt_holding = False
        self.btn_ptt.remove_css_class("hal-hud-btn-ptt-active")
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
        is_active = "hal-hud-btn-active" in btn.get_css_classes()
        if is_active:
            self.send_cmd(MessageType.CMD_WAKE_UP, {})
        else:
            self.send_cmd(MessageType.CMD_ENTER_SLEEP, {})

    def _on_mute_toggle(self, btn: Gtk.ToggleButton) -> None:
        is_muted = btn.get_active()
        btn.set_icon_name("audio-volume-muted-symbolic" if is_muted else "audio-volume-high-symbolic")
        if is_muted:
            btn.add_css_class("hal-hud-btn-active")
        else:
            btn.remove_css_class("hal-hud-btn-active")
        self.send_cmd(MessageType.CMD_SET_MUTE, {"muted": is_muted})
