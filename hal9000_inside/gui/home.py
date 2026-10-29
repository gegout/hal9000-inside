"""Home View for HAL 9000 Desktop Interface with 180x240 Sci-Fi Instrument HUD.

Streamlined flow:
- The iconic HAL 9000 red lens dominates the UI surface.
- Four pure-color status LEDs (Red, Orange, Yellow, Green) replacing all text labels.
- Minimalist floating circular action controls (Mute, Talk / PTT, Sleep).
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
    """180x240 instrument panel Home view where HAL's red lens takes most surface."""

    def __init__(self, send_cmd: Callable[[str, Dict[str, Any]], Any]):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.send_cmd = send_cmd
        self._connected = False
        self._starting_hal = False
        self._ptt_lease_timer: Optional[int] = None
        self._ptt_holding = False

        self.set_margin_top(2)
        self.set_margin_bottom(4)
        self.set_margin_start(4)
        self.set_margin_end(4)

        # 1. Disconnection / Offline Banner (revealed only if HAL unreachable)
        self.banner_revealer = Gtk.Revealer()
        self.banner_revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
        banner_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        banner_box.add_css_class("hal-offline-banner")
        
        banner_icon = Gtk.Image.new_from_icon_name("network-server-symbolic")
        banner_icon.set_pixel_size(12)
        banner_box.append(banner_icon)

        banner_lbl = Gtk.Label(label="OFFLINE", xalign=0.0)
        banner_lbl.set_hexpand(True)
        banner_box.append(banner_lbl)

        start_btn = Gtk.Button()
        start_btn.set_icon_name("media-playback-start-symbolic")
        start_btn.set_tooltip_text("Start HAL")
        start_btn.add_css_class("suggested-action")
        start_btn.connect("clicked", self._on_start_hal_clicked)
        banner_box.append(start_btn)

        self.banner_revealer.set_child(banner_box)
        self.append(self.banner_revealer)

        # 2. Central Dominant Eye Lens (clickable to toggle HAL run / shutdown)
        self.lens = HalLensWidget(size=140, on_click=self._on_lens_clicked)
        self.lens.set_vexpand(True)
        self.lens.set_hexpand(True)
        self.append(self.lens)

        # 3. Status LEDs Bar (pure color indicators without text: red, orange, yellow, green)
        led_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        led_bar.set_halign(Gtk.Align.CENTER)
        led_bar.set_margin_top(1)
        led_bar.set_margin_bottom(2)

        # LED 1: Red (Daemon / Hardware / Alert / Connection error)
        self.led_red = self._create_led("hal-led-red", "Alert / Disconnect")
        led_bar.append(self.led_red)

        # LED 2: Orange (Speech / Activity / PTT / Listening)
        self.led_orange = self._create_led("hal-led-orange", "Active / Transmitting")
        led_bar.append(self.led_orange)

        # LED 3: Yellow (Curiosity / Processing / Sleep / Thought)
        self.led_yellow = self._create_led("hal-led-yellow", "Processing / Reflecting")
        led_bar.append(self.led_yellow)

        # LED 4: Green (Nominal / Systems Online / Local Model Ready)
        self.led_green = self._create_led("hal-led-green", "Systems Ready / Online")
        led_bar.append(self.led_green)

        self.append(led_bar)

        # 4. Action HUD Dock (Clean Icon Controls: Mute, Hold-to-Talk, Sleep)
        dock_container = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        dock_container.set_halign(Gtk.Align.CENTER)

        action_dock = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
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
        self.btn_ptt.set_tooltip_text("Hold to speak")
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
        self.append(dock_container)

    def _create_led(self, active_css: str, tooltip: str) -> Gtk.Widget:
        """Create a pure color status LED indicator."""
        led = Gtk.Box()
        led.add_css_class("hal-led")
        led.add_css_class("hal-led-dim")
        led.set_tooltip_text(tooltip)
        # Store configured active css class
        led._active_class = active_css
        return led

    def _set_led_active(self, led: Gtk.Widget, active: bool) -> None:
        """Toggle LED on/off state."""
        if active:
            led.remove_css_class("hal-led-dim")
            led.add_css_class(led._active_class)
        else:
            led.remove_css_class(led._active_class)
            led.add_css_class("hal-led-dim")

    def set_connected(self, connected: bool) -> None:
        """Update view connection state."""
        self._connected = connected
        if connected:
            self._starting_hal = False
        self.banner_revealer.set_reveal_child(not connected)
        if not connected:
            self.lens.set_state("disconnected")
            self.lens.set_tooltip_text("HAL 9000 Disconnected — Click to Run HAL")
            self._set_led_active(self.led_red, True)
            self._set_led_active(self.led_green, False)
            self._set_led_active(self.led_orange, False)
            self._set_led_active(self.led_yellow, False)
        else:
            self.lens.set_state("idle")
            self.lens.set_tooltip_text("HAL 9000 Active (Listening/Speaking) — Click to Shut Down")
            self._set_led_active(self.led_red, False)
            self._set_led_active(self.led_green, True)

    def update_status(self, payload: Dict[str, Any]) -> None:
        """Update from STATUS IPC event or snapshot."""
        state = payload.get("state", "idle")
        self.lens.set_state(state)

        local_ready = payload.get("local_ready", True)
        self._set_led_active(self.led_green, local_ready)
        self._set_led_active(self.led_red, not local_ready)

        is_active = state in ("speaking", "listening")
        self._set_led_active(self.led_orange, is_active)

        is_processing = state in ("researching", "reflecting", "sleeping")
        self._set_led_active(self.led_yellow, is_processing)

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
        """Update mood state onto LEDs."""
        mood = payload.get("mood", "nominal")
        if mood == "nominal":
            self._set_led_active(self.led_green, True)
        elif mood == "suspicious":
            self._set_led_active(self.led_yellow, True)
        else:
            self._set_led_active(self.led_orange, True)

    def update_cognitive_activity(self, payload: Dict[str, Any]) -> None:
        """Update cognitive activity state onto LEDs."""
        active_q = payload.get("active_question")
        if active_q:
            self._set_led_active(self.led_yellow, True)

    def _on_start_hal_clicked(self, btn: Gtk.Button) -> None:
        """Trigger HAL background process launch via supported wrapper."""
        btn.set_sensitive(False)
        self._start_hal_process()
        GLib.timeout_add(3000, lambda: btn.set_sensitive(True) or False)

    def _start_hal_process(self) -> None:
        """Spawn the HAL voice assistant process if not already running or starting."""
        if self._starting_hal or self._connected:
            return
        self._starting_hal = True
        
        # Visually indicate startup by illuminating lens with listening/activating glow
        self.lens.set_state("listening")
        self._set_led_active(self.led_yellow, True)
        self._set_led_active(self.led_red, False)

        import os
        from pathlib import Path

        log_dir = Path.home() / ".local" / "share" / "hal9000-inside" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "gui_spawn.log"

        # Determine launcher candidates in priority order
        candidates = [
            ["/home/cgegout/.local/bin/hal9000-inside", "run"],
            ["hal9000-inside", "run"],
            ["/home/cgegout/projects/hal9000-inside/.venv/bin/python", "-m", "hal9000_inside.cli.main", "run"],
        ]

        spawned = False
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"\n--- [GUI Lens Click Launch at {time.strftime('%Y-%m-%d %H:%M:%S')}] ---\n")
            for cmd in candidates:
                exe = cmd[0]
                if exe.startswith("/") and not os.path.exists(exe):
                    continue
                try:
                    subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    spawned = True
                    lf.write(f"Spawned successfully via: {cmd}\n")
                    break
                except Exception as ex:
                    lf.write(f"Failed to spawn {cmd}: {ex}\n")

        # Reset starting flag after 6 seconds if connection hasn't completed
        def _reset_starting():
            if not self._connected:
                self._starting_hal = False
                self.lens.set_state("disconnected")
                self._set_led_active(self.led_red, True)
                self._set_led_active(self.led_yellow, False)
            return False
        GLib.timeout_add(6000, _reset_starting)

    def _on_lens_clicked(self) -> None:
        """Clicking central red lens toggles HAL lifecycle: run when disconnected, shutdown when running."""
        if not self._connected:
            # HAL is not running -> run HAL9000
            self._start_hal_process()
        else:
            # HAL is running -> gracefully shut it down
            self.send_cmd(MessageType.CMD_SHUTDOWN, {})
            # Set lens to shutting down/dormant
            self.lens.set_state("disconnected")
            self._connected = False

    def _on_ptt_pressed(self, gesture, n_press, x, y) -> None:
        """PTT button pressed; start renewable lease loop."""
        self._ptt_holding = True
        self.btn_ptt.add_css_class("hal-hud-btn-ptt-active")
        self._set_led_active(self.led_orange, True)
        self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 1.2})
        
        # Renewable lease heartbeat every 500ms while held
        if self._ptt_lease_timer:
            GLib.source_remove(self._ptt_lease_timer)
        self._ptt_lease_timer = GLib.timeout_add(500, self._renew_ptt_tick)

    def _on_ptt_released(self, gesture, n_press, x, y) -> None:
        """PTT button released; terminate lease immediately."""
        self._ptt_holding = False
        self.btn_ptt.remove_css_class("hal-hud-btn-ptt-active")
        self._set_led_active(self.led_orange, False)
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

