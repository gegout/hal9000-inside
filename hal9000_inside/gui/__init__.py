"""GUI package for HAL 9000 Inside."""

from .app import HalGuiApp, HalWindow, main
from .dialogue import DialogueView
from .mind import MindView
from .dreams import DreamsView
from .settings import SettingsView

__all__ = [
    "HalGuiApp",
    "HalWindow",
    "DialogueView",
    "MindView",
    "DreamsView",
    "SettingsView",
    "main",
]
