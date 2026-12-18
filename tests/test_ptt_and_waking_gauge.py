"""Comprehensive Unit & E2E Tests for PTT Toggle, Sleep/Wake, and Audio Gauge Waking Indicator."""

import pytest
import time
import os
from unittest.mock import MagicMock

from gi.repository import Gtk, GLib

from hal9000_inside.gui.home import HomeView
from hal9000_inside.ipc.protocol import MessageType


def test_ptt_button_click_sends_toggle_cmd():
    sent_cmds = []

    def fake_send(cmd_type, payload):
        sent_cmds.append((cmd_type, payload))

    view = HomeView(send_cmd=fake_send)
    view.btn_ptt.emit("clicked")

    assert len(sent_cmds) == 1
    assert sent_cmds[0][0] == MessageType.CMD_TOGGLE_PTT


def test_ptt_status_update_reflects_active_class():
    view = HomeView(send_cmd=lambda c, p: None)

    # Initial state
    assert not view.btn_ptt.has_css_class("hal-btn-mic-active")

    # Status update with ptt_active=True
    view.update_status({"state": "listening", "ptt_active": True})
    assert view.btn_ptt.has_css_class("hal-btn-mic-active")

    # Status update with ptt_active=False
    view.update_status({"state": "listening", "ptt_active": False})
    assert not view.btn_ptt.has_css_class("hal-btn-mic-active")


def test_sleep_wake_toggle_interaction():
    sent_cmds = []

    def fake_send(cmd_type, payload):
        sent_cmds.append((cmd_type, payload))

    view = HomeView(send_cmd=fake_send)
    view.set_connected(True)

    # Click to enter sleep
    view.btn_sleep.emit("clicked")
    assert sent_cmds[-1][0] == MessageType.CMD_ENTER_SLEEP
    assert view.btn_sleep.has_css_class("hal-btn-sleep-active")

    # Click to wake up
    view.btn_sleep.emit("clicked")
    assert sent_cmds[-1][0] == MessageType.CMD_WAKE_UP
    assert not view.btn_sleep.has_css_class("hal-btn-sleep-active")
    # Verify waking animation is active immediately upon waking trigger
    assert view.audio_gauge.has_css_class("hal-audio-gauge-waking")


def test_waking_gauge_status_update():
    view = HomeView(send_cmd=lambda c, p: None)
    view.set_connected(True)

    # State transitions to "waking"
    view.update_status({"state": "waking"})
    assert view.audio_gauge.has_css_class("hal-audio-gauge-waking")
    assert "Waking" in view.audio_gauge.get_tooltip_text()

    # Step the GLib timer to verify animation values oscillate
    res = view._animate_waking_gauge()
    assert res == GLib.SOURCE_CONTINUE
    assert view.audio_gauge.get_value() > 0.1

    # State transitions to "listening"
    view.update_status({"state": "listening"})
    assert not view.audio_gauge.has_css_class("hal-audio-gauge-waking")
    assert "Microphone Signal" in view.audio_gauge.get_tooltip_text()


def test_starting_hal_process_initiates_waking_gauge(monkeypatch):
    monkeypatch.setattr("subprocess.Popen", MagicMock())
    view = HomeView(send_cmd=lambda c, p: None)

    assert not view.audio_gauge.has_css_class("hal-audio-gauge-waking")

    # Start hal process
    view._start_hal_process()
    assert view._starting_hal is True
    assert view.audio_gauge.has_css_class("hal-audio-gauge-waking")

    # Connection established
    view.set_connected(True)
    assert view._starting_hal is False
    assert not view.audio_gauge.has_css_class("hal-audio-gauge-waking")
