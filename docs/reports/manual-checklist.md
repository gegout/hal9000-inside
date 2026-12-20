# HAL 9000 Inside — Manual & Physical Hardware Verification Checklist

Items requiring a live human speaker, physical speaker→microphone acoustic loopback cable, or interactive GNOME Wayland desktop session are tracked here and **never** counted as passed unless explicitly executed by the operator.

| # | Verification Item | Status | Command / Procedure |
|---|---|---|---|
| 1 | Physical speaker→microphone loopback audible onset (5×5 min paired EN/FR sessions on target Intel laptop) | **NOT PERFORMED** | Connect calibrated loopback cable, set fixed volume/gain/power profile, and run paired sessions comparing `v0.8.6` (`cf92d1b`) vs `v0.9.0` and `v0.10.0`. |
| 2 | Live human EN/FR voice conversation quality & naturalness check | **NOT PERFORMED** | Run `hal9000-inside run` with live microphone and verify natural prosody, stop-speaking interruption, and Silent Chat audio locks. |
| 3 | GNOME Shell Wayland session reload & visual verification of top-bar indicator, Speaker toggle, and Stop Speaking button | **NOT PERFORMED** | Run `./scripts/install-gnome-extension.sh update`, log out/in on Wayland, and verify top-bar pill and menu states. |
| 4 | Blind human rating of Gate F open-ended reasoning answers (if remote judge disabled) | **NOT PERFORMED** | Run `.venv/bin/python scripts/rate_gate_f_blind.py` to rate anonymised randomised answer pairs. |
