"""Settings View Placeholder for Run A.

Explicitly disabled during Run A per project scope.
Will be fully implemented with Adw.PreferencesPage in Run B.
"""

from __future__ import annotations

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw


class SettingsView(Gtk.Box):
    """Settings view disabled placeholder for Run A."""

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.set_vexpand(True)
        self.set_hexpand(True)

        status_page = Adw.StatusPage()
        status_page.set_icon_name("emblem-system-symbolic")
        status_page.set_title("Settings Gated for Run B")
        status_page.set_description(
            "System configuration, model endpoints, audio devices, and cognition controls "
            "will be enabled in Run B per delivery plan."
        )
        self.append(status_page)
