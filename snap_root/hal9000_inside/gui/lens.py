"""Procedural 2001 HAL 9000 Eye Lens Widget with Sci-Fi HUD Accents for GTK4.

Features:
- Precise circular geometry with concentric machined rings.
- Outer dark metallic/anodized bezel with subtle radial sheen.
- Sci-fi reticle crosshair ticks and targeting brackets around perimeter.
- Ruby-red convex lens with deep peripheral shading and central warmth.
- Luminous central yellow/white highlight pupil whose intensity and radius modulate
  dynamically with speech amplitude (20-30 Hz RMS envelope).
- Distinct ambient glows for listening (warm amber pulse), researching (cyan-white tech pulse),
  and sleeping (deep dormant glow).
- Clean disconnected/idle rendering when HAL is inactive.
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

    def __init__(self, size: int = 140, on_click: Optional[Callable[[], None]] = None):
        super().__init__()
        self.set_content_width(size)
        self.set_content_height(size)
        self.set_hexpand(True)
        self.set_vexpand(True)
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
        """Handle user click on the central red lens."""
        if self._on_click:
            self._on_click()

    def set_amplitude(self, amp: float) -> None:
        """Update target amplitude from 25 Hz RMS envelope (0.0 to 1.0)."""
        self._target_amplitude = max(0.0, min(1.0, float(amp)))
        if self._target_amplitude > 0.01:
            self._state = "speaking"
        elif self._state == "speaking":
            self._state = "idle"

    def set_state(self, state: str) -> None:
        """Set cognitive/operational state: idle, listening, speaking, researching, sleeping, disconnected."""
        if state != self._state:
            self._state = state
            if state != "speaking":
                self._target_amplitude = 0.0
            self.queue_draw()

    def _on_tick(self, widget, frame_clock) -> bool:
        """Smoothly interpolate amplitude and animate subtle ambient states."""
        if self._target_amplitude > self._current_amplitude:
            self._current_amplitude += (self._target_amplitude - self._current_amplitude) * 0.4
        else:
            self._current_amplitude += (self._target_amplitude - self._current_amplitude) * 0.15

        self._pulse_phase = (self._pulse_phase + 0.05) % (2.0 * math.pi)

        # Trigger redraw if active
        if self._current_amplitude > 0.005 or self._state in ("listening", "researching", "speaking"):
            self.queue_draw()
        return GLib.SOURCE_CONTINUE

    def _on_draw(self, drawing_area, cr: cairo.Context, width: int, height: int) -> None:
        """Draw HAL 9000 lens using Cairo vector primitives and sci-fi reticle lines."""
        cx = width / 2.0
        cy = height / 2.0
        radius = min(width, height) / 2.0 - 6.0

        if radius <= 5:
            return

        cr.save()

        # 0. Outer Sci-Fi Reticle Brackets / Ticks
        reticle_r = radius + 3.0
        cr.set_line_width(1.0)
        
        # Determine reticle color based on state
        if self._state == "disconnected":
            cr.set_source_rgba(0.9, 0.1, 0.1, 0.15)
        elif self._state == "speaking":
            cr.set_source_rgba(0.9, 0.1, 0.15, 0.65)
        elif self._state == "listening":
            cr.set_source_rgba(1.0, 0.75, 0.1, 0.60)
        elif self._state == "researching":
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.75)
        else:
            cr.set_source_rgba(0.0, 0.9, 1.0, 0.28)

        # 4 Cardinal tick marks
        tick_len = 4.0
        for angle in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
            x1 = cx + (reticle_r - tick_len) * math.cos(angle)
            y1 = cy + (reticle_r - tick_len) * math.sin(angle)
            x2 = cx + (reticle_r + tick_len) * math.cos(angle)
            y2 = cy + (reticle_r + tick_len) * math.sin(angle)
            cr.move_to(x1, y1)
            cr.line_to(x2, y2)
            cr.stroke()

        # Corner bracket arcs
        for base_angle in [math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4]:
            arc_span = 0.20
            cr.arc(cx, cy, reticle_r, base_angle - arc_span, base_angle + arc_span)
            cr.stroke()

        # 1. Outer machined metallic bezel (concentric rings)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.10, 0.11, 0.14)
        cr.fill()

        # Bezel rim shadow / bevel
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.05, 0.06, 0.07)
        cr.set_line_width(1.5)
        cr.stroke()

        # Inner metallic groove
        groove_radius = radius * 0.90
        cr.arc(cx, cy, groove_radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.18, 0.21, 0.26)
        cr.set_line_width(1.0)
        cr.stroke()

        # 2. Outer rim of lens aperture
        aperture_radius = radius * 0.82
        cr.arc(cx, cy, aperture_radius, 0, 2 * math.pi)
        cr.set_source_rgb(0.03, 0.03, 0.04)
        cr.fill()

        # 3. Ruby lens base gradient
        lens_radius = aperture_radius * 0.94
        pattern = cairo.RadialGradient(
            cx, cy - (lens_radius * 0.1), lens_radius * 0.15,
            cx, cy, lens_radius
        )

        if self._state == "disconnected":
            pattern.add_color_stop_rgb(0.0, 0.30, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.7, 0.15, 0.02, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.04, 0.01, 0.01)
        elif self._state == "sleeping":
            pulse = 0.5 + 0.2 * math.sin(self._pulse_phase)
            pattern.add_color_stop_rgb(0.0, 0.50 * pulse, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.6, 0.25 * pulse, 0.02, 0.02)
            pattern.add_color_stop_rgb(1.0, 0.05, 0.01, 0.01)
        else:
            amp = self._current_amplitude
            r_center = min(1.0, 0.85 + amp * 0.15)
            g_center = min(0.4, 0.10 + amp * 0.30)
            b_center = min(0.3, 0.05 + amp * 0.15)
            
            pattern.add_color_stop_rgb(0.0, r_center, g_center, b_center)
            pattern.add_color_stop_rgb(0.45, 0.65, 0.04, 0.04)
            pattern.add_color_stop_rgb(0.85, 0.30, 0.01, 0.01)
            pattern.add_color_stop_rgb(1.0, 0.08, 0.01, 0.01)

        cr.arc(cx, cy, lens_radius, 0, 2 * math.pi)
        cr.set_source(pattern)
        cr.fill()

        # 4. Central luminous pupil and halo
        if self._state != "disconnected":
            amp = self._current_amplitude
            pupil_base_r = lens_radius * 0.18
            
            if self._state == "speaking":
                pupil_r = pupil_base_r * (1.0 + amp * 1.3)
                halo_r = lens_radius * (0.45 + amp * 0.40)
            elif self._state == "listening":
                pulse = 0.8 + 0.2 * math.sin(self._pulse_phase * 1.5)
                pupil_r = pupil_base_r * 1.1 * pulse
                halo_r = lens_radius * 0.42 * pulse
            elif self._state == "researching":
                pulse = 0.7 + 0.3 * math.sin(self._pulse_phase * 2.0)
                pupil_r = pupil_base_r * 0.95 * pulse
                halo_r = lens_radius * 0.35 * pulse
            elif self._state == "sleeping":
                pupil_r = pupil_base_r * 0.5
                halo_r = lens_radius * 0.25
            else:
                pupil_r = pupil_base_r
                halo_r = lens_radius * 0.35

            # Outer diffuse glow halo
            halo_pat = cairo.RadialGradient(cx, cy, pupil_r * 0.5, cx, cy, halo_r)
            halo_pat.add_color_stop_rgba(0.0, 1.0, 0.35, 0.15, 0.75 + amp * 0.25)
            halo_pat.add_color_stop_rgba(0.5, 0.9, 0.10, 0.05, 0.35 + amp * 0.30)
            halo_pat.add_color_stop_rgba(1.0, 0.5, 0.0, 0.0, 0.0)
            cr.arc(cx, cy, halo_r, 0, 2 * math.pi)
            cr.set_source(halo_pat)
            cr.fill()

            # Intense luminous pupil highlight
            pupil_pat = cairo.RadialGradient(cx, cy, 0, cx, cy, pupil_r)
            if self._state == "researching":
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.95, 0.95)
                pupil_pat.add_color_stop_rgba(0.4, 0.8, 0.95, 1.0, 0.85)
                pupil_pat.add_color_stop_rgba(1.0, 0.1, 0.7, 0.9, 0.0)
            elif self._state == "listening":
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.85, 0.98)
                pupil_pat.add_color_stop_rgba(0.35, 1.0, 0.85, 0.2, 0.90)
                pupil_pat.add_color_stop_rgba(0.75, 1.0, 0.45, 0.05, 0.60)
                pupil_pat.add_color_stop_rgba(1.0, 0.8, 0.2, 0.0, 0.0)
            else:
                pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.9, 0.98)
                pupil_pat.add_color_stop_rgba(0.35, 1.0, 0.85, 0.2, 0.90)
                pupil_pat.add_color_stop_rgba(0.75, 1.0, 0.35, 0.05, 0.60)
                pupil_pat.add_color_stop_rgba(1.0, 0.8, 0.1, 0.0, 0.0)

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
