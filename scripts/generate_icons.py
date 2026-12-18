#!/usr/bin/env python3
"""Render high-resolution HAL 9000 glowing red eye lens icon assets using Cairo."""

import math
import os
from pathlib import Path
import cairo

def render_hal_lens(size: int, output_path: str) -> None:
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    cr = cairo.Context(surface)
    
    # Scale to unit box (1.0 x 1.0) with center at (0.5, 0.5)
    cr.scale(size, size)
    cx, cy = 0.5, 0.5
    
    # Leave small padding for the circular icon
    radius = 0.46
    
    # 1. Subtle drop shadow behind the bezel
    shadow_pat = cairo.RadialGradient(cx, cy + 0.02, radius * 0.8, cx, cy + 0.02, 0.49)
    shadow_pat.add_color_stop_rgba(0.0, 0.0, 0.0, 0.0, 0.5)
    shadow_pat.add_color_stop_rgba(0.8, 0.0, 0.0, 0.0, 0.4)
    shadow_pat.add_color_stop_rgba(1.0, 0.0, 0.0, 0.0, 0.0)
    cr.arc(cx, cy + 0.02, 0.49, 0, 2 * math.pi)
    cr.set_source(shadow_pat)
    cr.fill()

    # 2. Outer machined metallic / brushed dark bezel
    bezel_pat = cairo.LinearGradient(cx - radius, cy - radius, cx + radius, cy + radius)
    bezel_pat.add_color_stop_rgb(0.0, 0.22, 0.24, 0.28)
    bezel_pat.add_color_stop_rgb(0.5, 0.12, 0.14, 0.17)
    bezel_pat.add_color_stop_rgb(1.0, 0.08, 0.09, 0.11)
    cr.arc(cx, cy, radius, 0, 2 * math.pi)
    cr.set_source(bezel_pat)
    cr.fill()

    # Bezel outer rim highlight / border
    cr.arc(cx, cy, radius, 0, 2 * math.pi)
    cr.set_source_rgba(0.35, 0.38, 0.44, 0.8)
    cr.set_line_width(0.012)
    cr.stroke()

    # Inner metallic groove
    groove_r = radius * 0.92
    cr.arc(cx, cy, groove_r, 0, 2 * math.pi)
    cr.set_source_rgb(0.04, 0.05, 0.06)
    cr.set_line_width(0.016)
    cr.stroke()

    # Concentric inner rim ring
    inner_ring_r = radius * 0.86
    cr.arc(cx, cy, inner_ring_r, 0, 2 * math.pi)
    cr.set_source_rgb(0.18, 0.20, 0.24)
    cr.set_line_width(0.008)
    cr.stroke()

    # 3. Outer rim of lens aperture (deep black well)
    aperture_r = radius * 0.82
    cr.arc(cx, cy, aperture_r, 0, 2 * math.pi)
    cr.set_source_rgb(0.02, 0.02, 0.03)
    cr.fill()

    # 4. Ruby lens base gradient
    lens_r = aperture_r * 0.94
    lens_pat = cairo.RadialGradient(
        cx, cy - (lens_r * 0.08), lens_r * 0.10,
        cx, cy, lens_r
    )
    # Deep, glowing incandescent ruby red
    lens_pat.add_color_stop_rgb(0.0, 0.78, 0.12, 0.04)
    lens_pat.add_color_stop_rgb(0.35, 0.58, 0.04, 0.03)
    lens_pat.add_color_stop_rgb(0.70, 0.28, 0.01, 0.01)
    lens_pat.add_color_stop_rgb(0.92, 0.10, 0.005, 0.005)
    lens_pat.add_color_stop_rgb(1.0, 0.04, 0.0, 0.0)

    cr.arc(cx, cy, lens_r, 0, 2 * math.pi)
    cr.set_source(lens_pat)
    cr.fill()

    # 5. Inner lens ring refraction
    cr.arc(cx, cy, lens_r * 0.72, 0, 2 * math.pi)
    cr.set_source_rgba(0.9, 0.15, 0.05, 0.15)
    cr.set_line_width(0.012)
    cr.stroke()

    # 6. Central luminous pupil and ambient flare halo
    halo_r = lens_r * 0.48
    pupil_r = lens_r * 0.19

    halo_pat = cairo.RadialGradient(cx, cy, pupil_r * 0.3, cx, cy, halo_r)
    halo_pat.add_color_stop_rgba(0.0, 1.0, 0.45, 0.10, 0.85)
    halo_pat.add_color_stop_rgba(0.35, 0.95, 0.20, 0.04, 0.55)
    halo_pat.add_color_stop_rgba(0.75, 0.80, 0.08, 0.02, 0.25)
    halo_pat.add_color_stop_rgba(1.0, 0.50, 0.02, 0.0, 0.0)

    cr.arc(cx, cy, halo_r, 0, 2 * math.pi)
    cr.set_source(halo_pat)
    cr.fill()

    # Pinpoint intense yellow-orange center pupil (HAL's eye core)
    pupil_pat = cairo.RadialGradient(cx, cy, 0, cx, cy, pupil_r)
    pupil_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 0.95, 1.0)
    pupil_pat.add_color_stop_rgba(0.25, 1.0, 0.85, 0.25, 0.98)
    pupil_pat.add_color_stop_rgba(0.55, 1.0, 0.48, 0.05, 0.85)
    pupil_pat.add_color_stop_rgba(0.85, 0.90, 0.22, 0.02, 0.40)
    pupil_pat.add_color_stop_rgba(1.0, 0.65, 0.10, 0.0, 0.0)

    cr.arc(cx, cy, pupil_r, 0, 2 * math.pi)
    cr.set_source(pupil_pat)
    cr.fill()

    # 7. Top-left curved optical glass reflection (specular glint)
    cr.save()
    cr.arc(cx, cy, lens_r, 0, 2 * math.pi)
    cr.clip()

    refl_r = lens_r * 0.80
    refl_pat = cairo.LinearGradient(
        cx - lens_r * 0.7, cy - lens_r * 0.7,
        cx, cy
    )
    refl_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, 0.32)
    refl_pat.add_color_stop_rgba(0.4, 1.0, 1.0, 1.0, 0.12)
    refl_pat.add_color_stop_rgba(1.0, 1.0, 1.0, 1.0, 0.0)

    cr.arc(cx - lens_r * 0.12, cy - lens_r * 0.12, refl_r, 0, 2 * math.pi)
    cr.set_source(refl_pat)
    cr.fill()
    cr.restore()

    # 8. Subtle bottom-right rim bounce reflection
    cr.save()
    cr.arc(cx, cy, lens_r, 0, 2 * math.pi)
    cr.clip()

    bounce_pat = cairo.RadialGradient(
        cx + lens_r * 0.5, cy + lens_r * 0.5, 0.01,
        cx + lens_r * 0.5, cy + lens_r * 0.5, lens_r * 0.6
    )
    bounce_pat.add_color_stop_rgba(0.0, 1.0, 0.3, 0.2, 0.18)
    bounce_pat.add_color_stop_rgba(1.0, 1.0, 0.1, 0.1, 0.0)
    cr.arc(cx, cy, lens_r, 0, 2 * math.pi)
    cr.set_source(bounce_pat)
    cr.fill()
    cr.restore()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    surface.write_to_png(output_path)

if __name__ == "__main__":
    sizes = [16, 24, 32, 48, 64, 128, 256, 512]
    
    # 1. Save to package assets
    pkg_assets = Path("hal9000_inside/gui/assets")
    pkg_assets.mkdir(parents=True, exist_ok=True)
    render_hal_lens(512, str(pkg_assets / "hal9000.png"))
    print(f"Generated {pkg_assets / 'hal9000.png'}")
    
    # 2. Save to snap_root assets if exists
    snap_assets = Path("snap_root/hal9000_inside/gui/assets")
    snap_assets.mkdir(parents=True, exist_ok=True)
    render_hal_lens(512, str(snap_assets / "hal9000.png"))
    
    # Also in snap_root/meta/gui/hal9000.png
    meta_gui = Path("snap_root/meta/gui")
    meta_gui.mkdir(parents=True, exist_ok=True)
    render_hal_lens(512, str(meta_gui / "hal9000.png"))

    # 3. Save to user hicolor icons for all standard desktop sizes
    hicolor_base = Path.home() / ".local/share/icons/hicolor"
    for s in sizes:
        icon_path = hicolor_base / f"{s}x{s}" / "apps" / "hal9000.png"
        render_hal_lens(s, str(icon_path))
        print(f"Generated {icon_path}")
