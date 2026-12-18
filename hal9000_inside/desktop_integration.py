"""Desktop Integration & XDG Autostart Management for HAL 9000.

Manages `~/.config/autostart/hal9000-inside.desktop` cleanly when the user
toggles "Start HAL automatically at login" in Settings, and provides helpers
to inspect host GNOME Shell extension status without violating snap confinement.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

EXTENSION_UUID = "hal9000@canonical.com"
AUTOSTART_FILENAME = "hal9000-inside.desktop"


def get_autostart_path() -> Path:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "autostart" / AUTOSTART_FILENAME


def resolve_hal_exec_command(startup_mode: str = "active") -> str:
    """Resolve the best executable command for XDG autostart."""
    local_bin = Path.home() / ".local" / "bin" / "hal9000-inside"
    if local_bin.is_file():
        exe = str(local_bin)
    else:
        found = shutil.which("hal9000-inside")
        exe = found or "hal9000-inside"

    mode = (startup_mode or "active").strip().lower()
    if mode not in ("active", "sleeping", "disabled"):
        mode = "active"
    return f"{exe} run --startup-mode {mode}"


def sync_autostart_entry(enabled: bool, startup_mode: str = "active") -> Path:
    """Create or remove `~/.config/autostart/hal9000-inside.desktop` atomically."""
    path = get_autostart_path()
    if not enabled:
        try:
            if path.is_file():
                path.unlink()
        except Exception:
            pass
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    exec_cmd = resolve_hal_exec_command(startup_mode)
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.0\n"
        "Name=HAL 9000 Inside\n"
        "Comment=HAL 9000 voice assistant background service\n"
        f"Exec={exec_cmd}\n"
        "Icon=hal9000\n"
        "Terminal=false\n"
        "Categories=Utility;AudioVideo;\n"
        "X-GNOME-Autostart-enabled=true\n"
    )
    tmp = path.with_suffix(".desktop.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    os.chmod(path, 0o644)
    return path


def get_gnome_extension_status() -> Dict[str, Any]:
    """Query host `gnome-extensions info` if available (non-blocking, safe in snap)."""
    if os.environ.get("SNAP"):
        return {"installed": False, "enabled": False, "in_snap": True, "detail": "Managed on host outside snap"}
    exe = shutil.which("gnome-extensions")
    if not exe:
        return {"installed": False, "enabled": False, "in_snap": False, "detail": "gnome-extensions CLI not found"}
    try:
        res = subprocess.run([exe, "info", EXTENSION_UUID], capture_output=True, text=True, timeout=3.0)
        if res.returncode != 0:
            return {"installed": False, "enabled": False, "in_snap": False, "detail": "Not installed"}
        out = res.stdout
        is_enabled = "State: ENABLED" in out or "State: ACTIVE" in out or "Enabled: Yes" in out
        return {"installed": True, "enabled": is_enabled, "in_snap": False, "detail": "Active" if is_enabled else "Installed (disabled)"}
    except Exception as exc:
        return {"installed": False, "enabled": False, "in_snap": False, "detail": str(exc)}
