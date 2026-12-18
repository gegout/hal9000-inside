"""Home View for HAL 9000 Desktop Interface with 310x218 Pixel-Exact Layout.

Layout specification matching the reference image:
- Fixed non-resizable 310x218 instrument dimensions.
- Left column (3 buttons):
  1. Audio Mute Toggle (Top)
  2. Microphone / Push-to-Talk (Middle, Cyan ring)
  3. Sleep / Wake Toggle (Bottom, Red/Glow ring)
- Central Eye Lens: HAL's iconic red lens with cyan reticle ticks and cardinal crosshairs.
- Bottom telemetry bar:
  1. Microphone Signal / Audio Level Gauge LevelBar.
  2. Four circular pure-color status LEDs (Red, Orange, Yellow, Green).
- Right column (4 icon buttons):
  1. Close / Hide Panel (Top)
  2. Communications / Dialogue Tab Window (Chat icon)
  3. Mind / Cognitive Events Tab Window (Flask / Science icon)
  4. Settings / Configuration Tab Window (Gear icon)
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


class HomeView(Gtk.Fixed):
    """310x218 instrument panel Home view matching exact reference image layout."""

    def __init__(
        self,
        send_cmd: Callable[[str, Dict[str, Any]], Any],
        on_open_tab: Optional[Callable[[str], None]] = None,
        on_close_ui: Optional[Callable[[], None]] = None,
    ):
        super().__init__()
        self.send_cmd = send_cmd
        self.on_open_tab = on_open_tab
        self.on_close_ui = on_close_ui

        self._connected = False
        self._starting_hal = False
        self._ptt_lease_timer: Optional[int] = None
        self._ptt_holding = False
        self._waking_gauge_timer: Optional[int] = None
        self._waking_gauge_val = 0.2
        self._waking_gauge_dir = 0.05
        self._is_sleeping = False
        self._is_waking = False

        self.set_size_request(310, 218)

        # -------------------------------------------------------------
        # Central Dominant Eye Lens (clickable to toggle HAL run / shutdown)
        # Positioned at center (cx=155, cy=95) with diameter 150 -> x=80, y=20
        # -------------------------------------------------------------
        self.lens = HalLensWidget(size=150, on_click=self._on_lens_clicked)
        self.put(self.lens, 80, 20)

        # -------------------------------------------------------------
        # Left Action Column: Mute, Mic/PTT, Sleep/Wake
        # -------------------------------------------------------------
        # 1. Mute Toggle Button
        self.btn_mute = Gtk.ToggleButton()
        self.btn_mute.add_css_class("hal-col-btn")
        self.btn_mute.add_css_class("hal-btn-mute")
        self.btn_mute.set_size_request(38, 38)
        self.btn_mute.set_tooltip_text("Mute speech output")
        mute_img = Gtk.Image.new_from_icon_name("audio-volume-high-symbolic")
        mute_img.set_pixel_size(18)
        self.btn_mute.set_child(mute_img)
        self.btn_mute.connect("toggled", self._on_mute_toggle)
        self.put(self.btn_mute, 14, 16)

        # 2. Mic / Push-To-Talk Toggle Button (Cyan ring)
        self.btn_ptt = Gtk.Button()
        self.btn_ptt.add_css_class("hal-col-btn")
        self.btn_ptt.add_css_class("hal-btn-mic")
        self.btn_ptt.set_size_request(42, 42)
        self.btn_ptt.set_tooltip_text("Push-To-Talk Toggle / Hold to Speak")
        mic_img = Gtk.Image.new_from_icon_name("audio-input-microphone-symbolic")
        mic_img.set_pixel_size(20)
        self.btn_ptt.set_child(mic_img)

        gesture_click = Gtk.GestureClick.new()
        gesture_click.connect("pressed", self._on_ptt_pressed)
        gesture_click.connect("released", self._on_ptt_released)
        self.btn_ptt.add_controller(gesture_click)
        self.btn_ptt.connect("clicked", self._on_ptt_clicked)
        self.put(self.btn_ptt, 12, 74)

        # 3. Sleep / Wake Toggle Button (Red ring)
        self.btn_sleep = Gtk.Button()
        self.btn_sleep.add_css_class("hal-col-btn")
        self.btn_sleep.add_css_class("hal-btn-sleep")
        self.btn_sleep.set_size_request(38, 38)
        self.btn_sleep.set_tooltip_text("Sleep / Wake toggle")
        self._sleep_icon = Gtk.Image.new_from_icon_name("night-light-symbolic")
        self._sleep_icon.set_pixel_size(18)
        self.btn_sleep.set_child(self._sleep_icon)
        self.btn_sleep.connect("clicked", self._on_sleep_toggle)
        self.put(self.btn_sleep, 14, 141)

        # -------------------------------------------------------------
        # Right Navigation Column: Close, Comms, Mind, Settings
        # -------------------------------------------------------------
        # 1. Close Button (Top right X)
        self.btn_close = Gtk.Button()
        self.btn_close.add_css_class("hal-btn-close")
        self.btn_close.set_size_request(32, 32)
        self.btn_close.set_tooltip_text("Close / Hide panel (F9)")
        close_img = Gtk.Image.new_from_icon_name("window-close-symbolic")
        close_img.set_pixel_size(16)
        self.btn_close.set_child(close_img)
        self.btn_close.connect("clicked", self._on_close_clicked)
        self.put(self.btn_close, 264, 18)

        # 2. Communications / Dialogue Tab Button (Chat)
        self.btn_comms = Gtk.Button()
        self.btn_comms.add_css_class("hal-btn-nav")
        self.btn_comms.set_size_request(32, 32)
        self.btn_comms.set_tooltip_text("Open Comms / Dialogue tab")
        comms_img = Gtk.Image.new_from_icon_name("chat-symbolic")
        comms_img.set_pixel_size(18)
        self.btn_comms.set_child(comms_img)
        self.btn_comms.connect("clicked", lambda *_: self._open_tab("dialogue"))
        self.put(self.btn_comms, 264, 66)

        # 3. Mind / Cognition Tab Button (Flask / Science)
        self.btn_mind = Gtk.Button()
        self.btn_mind.add_css_class("hal-btn-nav")
        self.btn_mind.set_size_request(32, 32)
        self.btn_mind.set_tooltip_text("Open Mind / Cognition tab")
        mind_img = Gtk.Image.new_from_icon_name("applications-science-symbolic")
        mind_img.set_pixel_size(18)
        self.btn_mind.set_child(mind_img)
        self.btn_mind.connect("clicked", lambda *_: self._open_tab("mind"))
        self.put(self.btn_mind, 264, 110)

        # 4. Settings / Setup Tab Button (Gear)
        self.btn_settings = Gtk.Button()
        self.btn_settings.add_css_class("hal-btn-nav")
        self.btn_settings.set_size_request(32, 32)
        self.btn_settings.set_tooltip_text("Open Setup / Configuration tab")
        settings_img = Gtk.Image.new_from_icon_name("settings-symbolic")
        settings_img.set_pixel_size(18)
        self.btn_settings.set_child(settings_img)
        self.btn_settings.connect("clicked", lambda *_: self._open_tab("settings"))
        self.put(self.btn_settings, 264, 154)

        # -------------------------------------------------------------
        # Bottom Telemetry: Audio Level Gauge + 4 Status LEDs
        # -------------------------------------------------------------
        # Audio Signal Meter LevelBar (width=118, height=12) at x=96, y=179
        self.audio_gauge = Gtk.LevelBar()
        self.audio_gauge.set_min_value(0.0)
        self.audio_gauge.set_max_value(1.0)
        self.audio_gauge.set_value(0.0)
        self.audio_gauge.add_css_class("hal-audio-gauge")
        self.audio_gauge.set_size_request(118, 12)
        self.audio_gauge.set_tooltip_text("Microphone Signal / Noise Level")
        self.put(self.audio_gauge, 96, 179)

        # 4 Circular Status LEDs at y=199
        # LED 1: Red (Daemon / Hardware / Alert / Connection error) at x=102
        self.led_red = self._create_led("hal-led-red", "Alert / Disconnect")
        self.put(self.led_red, 102, 199)

        # LED 2: Orange (Speech / Activity / PTT / Listening) at x=134
        self.led_orange = self._create_led("hal-led-orange", "Active / Transmitting")
        self.put(self.led_orange, 134, 199)

        # LED 3: Yellow (Curiosity / Processing / Sleep / Thought) at x=165
        self.led_yellow = self._create_led("hal-led-yellow", "Processing / Reflecting")
        self.put(self.led_yellow, 165, 199)

        # LED 4: Green (Nominal / Systems Online / Local Model Ready) at x=197
        self.led_green = self._create_led("hal-led-green", "Systems Ready / Online")
        self.put(self.led_green, 197, 199)

    def _open_tab(self, tab_name: str) -> None:
        """Trigger opening of a specific resizable tab window."""
        if self.on_open_tab:
            self.on_open_tab(tab_name)

    def _on_close_clicked(self, *_) -> None:
        """Close/hide panel."""
        if self.on_close_ui:
            self.on_close_ui()

    def _create_led(self, active_css: str, tooltip: str) -> Gtk.Widget:
        """Create a pure color status LED indicator."""
        led = Gtk.Box()
        led.add_css_class("hal-led")
        led.add_css_class("hal-led-dim")
        led.set_size_request(12, 12)
        led.set_tooltip_text(tooltip)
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
            self._set_waking_gauge(False)
            self.lens.set_state("listening")
            self.lens.set_tooltip_text("HAL 9000 Listening [Awaiting Voice] — Click to Shut Down")
            self._set_led_active(self.led_red, False)
            self._set_led_active(self.led_green, True)
            self._set_led_active(self.led_orange, False)
            self._set_led_active(self.led_yellow, False)
        else:
            if not self._starting_hal:
                self._set_waking_gauge(False)
                self.lens.set_state("disconnected")
                self.lens.set_tooltip_text("HAL 9000 Disconnected — Click to Run HAL")
                self.audio_gauge.set_value(0.0)
                self.audio_gauge.remove_css_class("hal-audio-gauge-speaking")
                self._set_led_active(self.led_red, True)
                self._set_led_active(self.led_green, False)
                self._set_led_active(self.led_orange, False)
                self._set_led_active(self.led_yellow, False)

    def _set_waking_gauge(self, waking: bool) -> None:
        """Visually indicate in the central sound input gauge that HAL 9000 is waking/starting up."""
        if waking:
            if not self._is_waking:
                self._is_waking = True
                self.audio_gauge.remove_css_class("hal-audio-gauge-speaking")
                self.audio_gauge.add_css_class("hal-audio-gauge-waking")
                self.audio_gauge.set_tooltip_text("HAL 9000 Waking Up / Initializing...")
                if self._waking_gauge_timer is None:
                    self._waking_gauge_timer = GLib.timeout_add(60, self._animate_waking_gauge)
        else:
            if self._is_waking:
                self._is_waking = False
                self.audio_gauge.remove_css_class("hal-audio-gauge-waking")
                self.audio_gauge.set_tooltip_text("Microphone Signal / Noise Level")
                if self._waking_gauge_timer is not None:
                    GLib.source_remove(self._waking_gauge_timer)
                    self._waking_gauge_timer = None
                self.audio_gauge.set_value(0.0)

    def _animate_waking_gauge(self) -> bool:
        """Smoothly oscillate gauge level to indicate waking activity."""
        if not self._is_waking:
            return GLib.SOURCE_REMOVE
        self._waking_gauge_val += self._waking_gauge_dir
        if self._waking_gauge_val >= 0.95:
            self._waking_gauge_val = 0.95
            self._waking_gauge_dir = -0.05
        elif self._waking_gauge_val <= 0.15:
            self._waking_gauge_val = 0.15
            self._waking_gauge_dir = 0.05
        self.audio_gauge.set_value(self._waking_gauge_val)
        return GLib.SOURCE_CONTINUE

    def update_audio_meter(self, payload: Dict[str, Any]) -> None:
        """Deflect microphone voice signal level meter according to voice energy."""
        if self._is_waking:
            return  # Waking animation has priority while initializing

        signal = float(payload.get("signal", 0.0))
        noise = float(payload.get("noise_floor", 1.0))
        is_speaking = bool(payload.get("is_speaking", False))

        # Dynamic normalized audio level ratio (0.0 to 1.0)
        ratio = max(0.0, min(1.0, (signal - noise) / max(1.0, (noise * 2.5))))
        self.audio_gauge.set_value(ratio)

        if is_speaking or ratio > 0.40:
            if not self.audio_gauge.has_css_class("hal-audio-gauge-speaking"):
                self.audio_gauge.add_css_class("hal-audio-gauge-speaking")
        else:
            self.audio_gauge.remove_css_class("hal-audio-gauge-speaking")

    def update_status(self, payload: Dict[str, Any]) -> None:
        """Update LEDs and HUD controls from status event."""
        state = payload.get("state", "idle")
        if state == "waking":
            self._set_waking_gauge(True)
            self._set_led_active(self.led_yellow, True)
            self._set_led_active(self.led_green, False)
        else:
            self._set_waking_gauge(False)

        if self._connected:
            self.lens.set_state(state)
            if state == "speaking":
                self.lens.set_tooltip_text("HAL 9000 Speaking [Voice Active] — Click to Shut Down")
            elif state == "sleeping":
                self.lens.set_tooltip_text("HAL 9000 Asleep — Click to Wake / Shut Down")
            elif state == "waking":
                self.lens.set_tooltip_text("HAL 9000 Waking Up — Initializing Listeners...")
            elif state == "listening":
                self.lens.set_tooltip_text("HAL 9000 Listening [Awaiting Voice] — Click to Shut Down")

        if state == "speaking":
            self._set_led_active(self.led_orange, True)
            self._set_led_active(self.led_green, False)
        elif state == "listening":
            self._set_led_active(self.led_green, True)
            self._set_led_active(self.led_orange, False)
        elif state == "waking":
            self._set_led_active(self.led_yellow, True)
            self._set_led_active(self.led_green, False)
            self._set_led_active(self.led_orange, False)
        else:
            self._set_led_active(self.led_orange, False)

        is_processing = state in ("researching", "reflecting", "sleeping", "waking")
        self._set_led_active(self.led_yellow, is_processing)

        # Mute state
        muted = payload.get("muted", False)
        if self.btn_mute.get_active() != muted:
            self.btn_mute.set_active(muted)
        mute_icon_name = "audio-volume-muted-symbolic" if muted else "audio-volume-high-symbolic"
        m_img = Gtk.Image.new_from_icon_name(mute_icon_name)
        m_img.set_pixel_size(18)
        self.btn_mute.set_child(m_img)

        # Push-to-Talk active state synchronization
        ptt_active = payload.get("ptt_active", False)
        if ptt_active or self._ptt_holding:
            self.btn_ptt.add_css_class("hal-btn-mic-active")
            self._set_led_active(self.led_orange, True)
        else:
            self.btn_ptt.remove_css_class("hal-btn-mic-active")

        # Sleep state
        is_sleeping = (state == "sleeping")
        self._is_sleeping = is_sleeping
        if is_sleeping:
            self.btn_sleep.add_css_class("hal-btn-sleep-active")
            self._sleep_icon.set_from_icon_name("weather-clear-night-symbolic")
        else:
            self.btn_sleep.remove_css_class("hal-btn-sleep-active")
            self._sleep_icon.set_from_icon_name("night-light-symbolic")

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

    def _start_hal_process(self) -> None:
        """Spawn the HAL voice assistant process if not already running or starting."""
        if self._starting_hal or self._connected:
            return
        self._starting_hal = True
        
        # Visually indicate startup on lens and waking animation on central audio gauge
        self.lens.set_state("listening")
        self._set_waking_gauge(True)
        self._set_led_active(self.led_yellow, True)
        self._set_led_active(self.led_red, False)

        import os
        from pathlib import Path

        log_dir = Path.home() / ".local" / "share" / "hal9000-inside" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "gui_spawn.log"

        candidates = [
            ["/home/cgegout/.local/bin/hal9000-inside", "run"],
            ["hal9000-inside", "run"],
            ["/home/cgegout/projects/hal9000-inside/.venv/bin/python", "-m", "hal9000_inside.cli.main", "run"],
        ]

        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"\n--- [GUI Lens Click Launch at {time.strftime('%Y-%m-%d %H:%M:%S')}] ---\n")
            for cmd in candidates:
                exe = cmd[0]
                if exe.startswith("/") and not os.path.exists(exe):
                    continue
                try:
                    subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    lf.write(f"Spawned successfully via: {cmd}\n")
                    break
                except Exception as ex:
                    lf.write(f"Failed to spawn {cmd}: {ex}\n")

        def _reset_starting():
            if not self._connected:
                self._starting_hal = False
                self._set_waking_gauge(False)
                self.lens.set_state("disconnected")
                self._set_led_active(self.led_red, True)
                self._set_led_active(self.led_yellow, False)
            return False
        GLib.timeout_add(20000, _reset_starting)

    def _on_lens_clicked(self) -> None:
        """Clicking central red lens toggles HAL lifecycle: run when disconnected, shutdown when running."""
        if not self._connected:
            self._start_hal_process()
        else:
            self.send_cmd(MessageType.CMD_SHUTDOWN, {})
            self.lens.set_state("disconnected")
            self._connected = False

    def _on_ptt_clicked(self, btn: Gtk.Button) -> None:
        """Click to toggle PTT state."""
        self.send_cmd(MessageType.CMD_TOGGLE_PTT, {})

    def _on_ptt_pressed(self, gesture, n_press, x, y) -> None:
        """PTT button pressed; start renewable lease loop for hold-to-talk."""
        self._ptt_holding = True
        self.btn_ptt.add_css_class("hal-btn-mic-active")
        self._set_led_active(self.led_orange, True)
        self.send_cmd(MessageType.CMD_RENEW_PTT_LEASE, {"duration": 1.2})
        
        if self._ptt_lease_timer:
            GLib.source_remove(self._ptt_lease_timer)
        self._ptt_lease_timer = GLib.timeout_add(500, self._renew_ptt_tick)

    def _on_ptt_released(self, gesture, n_press, x, y) -> None:
        """PTT button released; terminate lease immediately."""
        self._ptt_holding = False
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
        """Toggle sleep / wake state."""
        # Check actual assistant state or active css class
        is_active = self._is_sleeping or ("hal-btn-sleep-active" in btn.get_css_classes())
        if is_active:
            btn.remove_css_class("hal-btn-sleep-active")
            self._sleep_icon.set_from_icon_name("night-light-symbolic")
            self._is_sleeping = False
            self._set_waking_gauge(True)
            self.send_cmd(MessageType.CMD_WAKE_UP, {})
        else:
            btn.add_css_class("hal-btn-sleep-active")
            self._sleep_icon.set_from_icon_name("weather-clear-night-symbolic")
            self._is_sleeping = True
            self._set_waking_gauge(False)
            self.send_cmd(MessageType.CMD_ENTER_SLEEP, {})

    def _on_mute_toggle(self, btn: Gtk.ToggleButton) -> None:
        is_muted = btn.get_active()
        mute_icon_name = "audio-volume-muted-symbolic" if is_muted else "audio-volume-high-symbolic"
        m_img = Gtk.Image.new_from_icon_name(mute_icon_name)
        m_img.set_pixel_size(18)
        btn.set_child(m_img)
        if is_muted:
            btn.add_css_class("hal-btn-mute-active")
        else:
            btn.remove_css_class("hal-btn-mute-active")
        self.send_cmd(MessageType.CMD_SET_MUTE, {"muted": is_muted})
