"""GUI smoke tests for HAL 9000 native GTK4/Adwaita desktop window."""

from __future__ import annotations

import pytest


def _has_gtk4() -> bool:
    try:
        import gi
        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
        from gi.repository import Gtk, Adw  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_gtk4(), reason="PyGObject/GTK4 not available in this Python environment")
def test_gtk_views_instantiation():
    from gi.repository import Adw
    Adw.init()
    from hal9000_inside.gui.dialogue import DialogueView
    from hal9000_inside.gui.dreams import DreamsView
    from hal9000_inside.gui.mind import MindView
    from hal9000_inside.gui.settings import SettingsView

    assert DialogueView() is not None
    assert MindView() is not None
    assert DreamsView() is not None
    assert SettingsView() is not None
