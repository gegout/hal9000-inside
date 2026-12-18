"""Custom GTK4 DrawingArea rendering HAL's procedural eye with sci-fi HUD accents.
Calibrated precisely for the 310 x 218 Space Odyssey HUD panel.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, Gdk, GLib
import cairo


class HalLensWidget(Gtk.DrawingArea):
    """Custom GTK4 DrawingArea rendering HAL's procedural eye with sci-fi HUD accents."""

    def __init__(self, size: int = 150, on_click: Optional[Callable[[], None]] = None):
        super().__init__()
        self._size = size
        self.set_content_width(size)
        self.set_content_height(size)
        self.set_draw_func(self._on_draw)

        # Dynamic state
        self._target_amplitude: float = 0.0
        self._current_amplitude: float = 0.0
        self._state: str = "disconnected"  # disconnected, idle, listening, speaking, researching, sleeping
        self._smoothed_intensity: float = 0.0
        self._animation_tick_id: Optional[int] = None
        self._pulse_phase: float = 0.0
        self._on_click = on_click

        # Interaction & cursor
        self.set_focusable(True)
        try:
            self.set_cursor_from_name("pointer")
        except Exception:
            pass

        # Click gesture controller for activating/shutting down HAL
        click_gesture = Gtk.GestureClick.new()
        click_gesture.connect("released", self._on_clicked)
        self.add_controller(click_gesture)

        # Start animation frame callback for smooth 60fps decay/interpolation
        self.add_tick_callback(self._on_tick)

    def set_on_click(self, callback: Callable[[], None]) -> None:
        """Register click handler for lens interaction."""
        self._on_click = callback

    def _on_clicked(self, gesture, n_press, x, y) -> None:
        """Handle user click strictly on the central red lens."""
        width = self.get_width()
        height = self.get_height()
        if width <= 0 or height <= 0:
            width = self._size
            height = self._size
        cx = width / 2.0
        cy = height / 2.0
        radius = min(width, height) / 2.0 - 10.0
        lens_radius = radius * 0.82 * 0.94

        dist = math.hypot(x - cx, y - cy)
        # Only activate if the click occurred strictly inside the red lens circle
        if dist <= lens_radius:
            if self._on_click:
                self._on_click()

    def set_amplitude(self, amp: float) -> None:
        """Update target amplitude from 25 Hz RMS envelope (0.0 to 1.0)."""
        self._target_amplitude = max(0.0, min(1.0, float(amp)))
        if self._target_amplitude > 0.01:
            self._state = "speaking"
        elif self._state == "speaking":
            self._state = "listening"

    def set_state(self, state: str) -> None:
        """Set lens behavioral mode."""
        self._state = state
        self.queue_draw()

    def _on_tick(self, widget, frame_clock) -> bool:
        """Smooth animation step for speech amplitude modulation and organic pulsing."""
        # Interpolate amplitude towards target (faster attack, smooth decay)
        if self._target_amplitude > self._current_amplitude:
            self._current_amplitude += (self._target_amplitude - self._current_amplitude) * 0.35
        else:
            self._current_amplitude += (self._target_amplitude - self._current_amplitude) * 0.12

        # Advance organic breathing pulse phase
        self._pulse_phase = (self._pulse_phase + 0.065) % (2.0 * math.pi)

        # Always animate if active or has non-zero amplitude
        if self._current_amplitude > 0.005 or self._state in ("listening", "researching", "speaking", "sleeping"):
            self.queue_draw()
        return GLib.SOURCE_CONTINUE

    def _on_draw(self, drawing_area, cr: cairo.Context, width: int, height: int) -> None:
        """Draw HAL 9000 lens using Cairo vector primitives and sci-fi reticle lines."""
        cx = width / 2.0
        cy = height / 2.0
        # Calibrated for tight HUD frame matching reference image
        radius = min(width, height) / 2.0 - 12.0

        if radius <= 5:
            return

        cr.save()

        # 0. Outer Sci-Fi Reticle Brackets / Crosshairs (Cyan accents from reference image)
        reticle_r = radius + 11.0
        cr.set_line_width(1.2)

        # Reticle color based on state (subtle cyan/teal by default matching the reference UI)
        if self._state == "disconnected":
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.22)
        elif self._state == "speaking":
            amp = self._current_amplitude
            cr.set_source_rgba(1.0, 0.15, 0.15, 0.70 + amp * 0.30)
        elif self._state == "listening":
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.55)
        elif self._state == "researching":
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.75)
        elif self._state == "sleeping":
            cr.set_source_rgba(0.6, 0.3, 0.9, 0.35)
        else:
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.32)

        # 4 Cardinal tick marks extending from reticle
        tick_inner = reticle_r - 2.0
        tick_outer = reticle_r + 7.0
        for angle in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
            x1 = cx + tick_inner * math.cos(angle)
            y1 = cy + tick_inner * math.sin(angle)
            x2 = cx + tick_outer * math.cos(angle)
            y2 = cy + tick_outer * math.sin(angle)
            cr.move_to(x1, y1)
            cr.line_to(x2, y2)
            cr.stroke()

        # Corner bracket arcs
        for base_angle in [math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4]:
            arc_span = 0.22
            cr.arc(cx, cy, reticle_r, base_angle - arc_span, base_angle + arc_span)
            cr.stroke()

        # 1. Outer machined metallic bezel (concentric rings)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.12, 0.14, 0.18)
        cr.fill()

        # Bezel rim shadow / bevel
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.06, 0.07, 0.09)
        cr.set_line_width(2.0)
        cr.stroke()

        # Inner metallic groove
        groove_radius = radius * 0.91
        cr.arc(cx, cy, groove_radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.20, 0.23, 0.29)
        cr.set_line_width(1.2)
        cr.stroke()

        # 2. Outer rim of lens aperture
        aperture_radius = radius * 0.83
        cr.arc(cx, cy, aperture_radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.04, 0.04, 0.05)
        cr.fill()

        # 3. Ruby lens base gradient
        lens_radius = aperture_radius * 0.94
        pattern = cairo.RadialGradient(
            cx, cy - (lens_radius * 0.08), lens_radius * 0.12,
            cx, cy, lens_radius
        )

        if self._state == "disconnected":
            pattern.add_color_stop_rgb(0.0, 0.28, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.7, 0.14, 0.02, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.04, 0.01, 0.01)
        elif self._state == "sleeping":
            pulse = 0.5 + 0.2 * math.sin(self._pulse_phase)
            pattern.add_color_stop_rgb(0.0, 0.45 * pulse, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.6, 0.22 * pulse, 0.02, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.05, 0.01, 0.01)
        elif self._state == "listening":
            # Distinctive greenish-red amber shade with subtle organic breathing pulse
            pulse = 0.85 + 0.15 * math.sin(self._pulse_phase * 1.5)
            pattern.add_color_stop_rgb(0.0, 0.45 * pulse, 0.65 * pulse, 0.08)
            pattern.add_color_stop_rgb(0.35, 0.35 * pulse, 0.50 * pulse, 0.05)
            pattern.add_color_stop_rgb(0.70, 0.28 * pulse, 0.18 * pulse, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.08, 0.04, 0.01)
        elif self._state == "speaking":
            # Intense pure incandescent ruby/crimson flare dynamically modulating with spoken voice power
            amp = self._current_amplitude
            flare_r = 1.0
            flare_g = min(0.30, 0.05 + amp * 0.25)
            flare_b = min(0.20, 0.02 + amp * 0.18)
            pattern.add_color_stop_rgb(0.0, flare_r, flare_g, flare_b)
            pattern.add_color_stop_rgb(0.30, 0.85 + amp * 0.15, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.70, 0.50 + amp * 0.30, 0.02, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.15, 0.01, 0.01)
        else:
            # Idle / active standby
            pattern.add_color_stop_rgb(0.0, 0.70, 0.10, 0.05)
            pattern.add_color_stop_rgb(0.45, 0.50, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.85, 0.22, 0.01, 0.01)
            pattern.add_color_stop_rgb(1.0, 0.06, 0.01, 0.01)

        cr.arc(cx, cy, lens_radius, 0, 2 * math.pi)
        cr.set_source(pattern)
        cr.fill()

        # 4. Central luminous pupil and halo
        if self._state != "disconnected":
            amp = self._current_amplitude
            pupil_base_r = lens_radius * 0.18
            
            if self._state == "speaking":
                pupil_r = pupil_base_r * (1.1 + amp * 1.6)
                halo_r = lens_radius * (0.50 + amp * 0.48)
            elif self._state == "listening":
                pulse = 0.85 + 0.15 * math.sin(self._pulse_phase * 1.5)
                pupil_r = pupil_base_r * 0.85 * pulse
                halo_r = lens_radius * 0.36 * pulse
            elif self._state == "researching":
                pulse = 0.7 + 0.3 * math.sin(self._pulse_phase * 2.0)
                pupil_r = pupil_base_r * 0.95 * pulse
                halo_r = lens_radius * 0.35 * pulse
            elif self._state == "sleeping":
                pupil_r = pupil_base_r * 0.45
                halo_r = lens_radius * 0.22
            else:
                pupil_r = pupil_base_r * 0.9
                halo_r = lens_radius * 0.32

            # Outer diffuse glow halo
            halo_pat = cairo.RadialGradient(cx, cy, pupil_r * 0.4, cx, cy, halo_r)
            if self._state == "listening":
                halo_pat.add_color_stop_rgba(0.0, 0.40, 0.85, 0.25, 0.60)
                halo_pat.add_color_stop_rgba(0.5, 0.35, 0.55, 0.10, 0.30)
                halo_pat.add_color_stop_rgba(1.0, 0.15, 0.25, 0.0, 0.0)
            elif self._state == "speaking":
                halo_pat.add_color_stop_rgba(0.0, 1.0, 0.25 + amp * 0.25, 0.10, 0.90 + amp * 0.10)
                halo_pat.add_color_stop_rgba(0.45, 0.95, 0.08, 0.04, 0.50 + amp * 0.40)
                halo_pat.add_color_stop_rgba(1.0, 0.65, 0.0, 0.0, 0.0)
            else:
                halo_pat.add_color_stop_rgba(0.0, 0.9, 0.30, 0.12, 0.60)
                halo_pat.add_color_stop_rgba(0.5, 0.7, 0.10, 0.05, 0.25)
                halo_pat.add_color_stop_rgba(1.0, 0.4, 0.0, 0.0, 0.0)

            cr.arc(cx, cy, halo_r, 0, 2 * math.pi)
            cr.set_source(halo_pat)
            cr.fill()

            # Intense luminous pupil highlight (Bright glowing center dot matching reference image)
            pupil_pat = cairo.RadialGradient(cx, cy, 0, cx, cy, pupil_r)
            if self._state == "researching":
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.95, 0.95)
                pupil_pat.add_color_stop_rgba(0.4, 0.8, 0.95, 1.0, 0.85)
                pupil_pat.add_color_stop_rgba(1.0, 0.1, 0.7, 0.9, 0.0)
            elif self._state == "listening":
                pupil_pat.add_color_stop_rgba(0.0, 0.75, 1.0, 0.70, 0.90)
                pupil_pat.add_color_stop_rgba(0.35, 0.60, 0.90, 0.35, 0.75)
                pupil_pat.add_color_stop_rgba(0.70, 0.50, 0.60, 0.15, 0.45)
                pupil_pat.add_color_stop_rgba(1.0, 0.30, 0.30, 0.05, 0.0)
            elif self._state == "speaking":
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.95, 1.0)
                pupil_pat.add_color_stop_rgba(0.30, 1.0, 0.90, 0.30, 0.95)
                pupil_pat.add_color_stop_rgba(0.70, 1.0, 0.40, 0.05, 0.80)
                pupil_pat.add_color_stop_rgba(1.0, 0.90, 0.15, 0.02, 0.0)
            else:
                # Iconic orange-yellow pinpoint star (as shown in reference image)
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 0.95, 0.85, 1.0)
                pupil_pat.add_color_stop_rgba(0.25, 1.0, 0.75, 0.20, 0.90)
                pupil_pat.add_color_stop_rgba(0.65, 0.95, 0.35, 0.05, 0.50)
                pupil_pat.add_color_stop_rgba(1.0, 0.6, 0.1, 0.0, 0.0)

            cr.arc(cx, cy, pupil_r, 0, 2 * math.pi)
            cr.set_source(pupil_pat)
            cr.fill()

        # 5. Top-left glass reflection crescent
        refl_radius = lens_radius * 0.75
        cr.save()
        cr.arc(cx, cy, lens_radius, 0, 2 * math.pi)
        cr.clip()
        
        refl_pat = cairo.LinearGradient(
            cx - lens_radius * 0.6, cy - lens_radius * 0.6,
            cx, cy
        )
        refl_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, 0.22)
        refl_pat.add_color_stop_rgba(0.5, 1.0, 1.0, 1.0, 0.06)
        refl_pat.add_color_stop_rgba(1.0, 1.0, 1.0, 1.0, 0.0)
        
        cr.arc(cx - lens_radius * 0.1, cy - lens_radius * 0.1, refl_radius, 0, 2 * math.pi)
        cr.set_source(refl_pat)
        cr.fill()
        cr.restore()

        cr.restore()
