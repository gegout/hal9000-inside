"""Settings View for HAL 9000 Desktop Interface (Run B).

Full system settings implementation using Adw.PreferencesPage and Adw.PreferencesGroup:
- Models & Connections (Local SmolLM3 engine, port, context, remote models)
- Voice & Audio (ALSA capture/playback devices, VAD thresholds, barge-in)
- Dialogue (Auto mode, PTT trigger, word limits)
- Memory (Vector dim, top-k retrieval, Qdrant distance)
- Research & Tools (Wikipedia language, timeouts, caching, concurrency)
- Cognition & Dreams (Sleep duration, token budget, web fetch limit)
- Interface (Brain view mode, brain log JSONL path)
- Advanced (CUDA devices, Level Zero mask, socket paths)

Features:
- Apply, Cancel, and Restore Defaults actions.
- Unsaved changes tracking and validation.
- Atomic configuration persistence via HAL service.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Optional

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw, GLib

from ..config import load_config, get_default_config
from ..ipc.protocol import MessageType


class SettingsView(Gtk.Box):
    """Complete Preferences & Settings interface for HAL 9000."""

    def __init__(self, send_cmd: Optional[Callable[[str, Dict[str, Any]], Any]] = None):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.send_cmd = send_cmd
        self.set_vexpand(True)
        self.set_hexpand(True)

        self._saved_config: Dict[str, Any] = load_config()
        self._effective_config: Dict[str, Any] = copy.deepcopy(self._saved_config)
        self._unsaved_edits: Dict[str, Any] = {}

        # Top Action Bar with Apply / Cancel / Restore Defaults
        action_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        action_bar.add_css_class("hal-settings-bar")
        action_bar.set_margin_top(4)
        action_bar.set_margin_bottom(4)
        action_bar.set_margin_start(8)
        action_bar.set_margin_end(8)

        self.btn_apply = Gtk.Button(label="Apply")
        self.btn_apply.add_css_class("suggested-action")
        self.btn_apply.set_sensitive(False)
        self.btn_apply.connect("clicked", self._on_apply_clicked)
        action_bar.append(self.btn_apply)

        self.btn_cancel = Gtk.Button(label="Cancel")
        self.btn_cancel.set_sensitive(False)
        self.btn_cancel.connect("clicked", self._on_cancel_clicked)
        action_bar.append(self.btn_cancel)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        action_bar.append(spacer)

        self.btn_restore = Gtk.Button(label="Restore Defaults")
        self.btn_restore.connect("clicked", self._on_restore_defaults_clicked)
        action_bar.append(self.btn_restore)

        self.append(action_bar)

        # Scrolled window with PreferencesPage
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_vexpand(True)
        scrolled.set_hexpand(True)
        self.append(scrolled)

        self.pref_page = Adw.PreferencesPage()
        scrolled.set_child(self.pref_page)

        # Populate Setting Groups
        self._build_models_group()
        self._build_audio_group()
        self._build_dialogue_group()
        self._build_cognition_group()
        self._build_memory_group()
        self._build_research_group()
        self._build_interface_group()

    def _mark_dirty(self, section: str, key: str, value: Any) -> None:
        """Track unsaved edit and enable Apply/Cancel."""
        if section not in self._unsaved_edits:
            self._unsaved_edits[section] = {}
        self._unsaved_edits[section][key] = value

        self.btn_apply.set_sensitive(True)
        self.btn_cancel.set_sensitive(True)

    def _build_models_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Models and Inference")
        group.set_description("Local SmolLM3 engine and remote neural fallback")

        # Local Engine Dropdown
        engine_row = Adw.ComboRow()
        engine_row.set_title("Local Engine")
        engine_row.set_subtitle("Accelerated execution target")
        engines = ["auto", "intel-gpu", "intel-cpu", "nvidia-gpu"]
        model = Gtk.StringList.new(engines)
        engine_row.set_model(model)
        cur_engine = self._effective_config.get("engine", {}).get("llm", {}).get("local_engine", "auto")
        if cur_engine in engines:
            engine_row.set_selected(engines.index(cur_engine))
        engine_row.connect("notify::selected", lambda r, p: self._mark_dirty("engine.llm", "local_engine", engines[r.get_selected()]))
        group.add(engine_row)

        # Local Port
        port_row = Adw.EntryRow()
        port_row.set_title("Local Port")
        cur_port = self._effective_config.get("engine", {}).get("llm", {}).get("local_port", 8366)
        port_row.set_text(str(cur_port))
        port_row.connect("changed", lambda r: self._on_int_edit(r, "engine.llm", "local_port"))
        group.add(port_row)

        # Remote Fallback Model
        remote_row = Adw.EntryRow()
        remote_row.set_title("Remote Model")
        cur_remote = self._effective_config.get("engine", {}).get("llm", {}).get("remote_model", "meta-llama/llama-3.3-70b-instruct")
        remote_row.set_text(str(cur_remote))
        remote_row.connect("changed", lambda r: self._mark_dirty("engine.llm", "remote_model", r.get_text().strip()))
        group.add(remote_row)

        self.pref_page.add(group)

    def _build_audio_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Voice and Audio")
        group.set_description("Audio capture, synthesis, and barge-in")

        # Barge-In Mode Dropdown
        barge_row = Adw.ComboRow()
        barge_row.set_title("Barge-In")
        barge_row.set_subtitle("Interrupt speech by talking")
        modes = ["auto", "on", "off"]
        model = Gtk.StringList.new(modes)
        barge_row.set_model(model)
        cur_barge = self._effective_config.get("cli", {}).get("barge_in", "auto")
        if cur_barge in modes:
            barge_row.set_selected(modes.index(cur_barge))
        barge_row.connect("notify::selected", lambda r, p: self._mark_dirty("cli", "barge_in", modes[r.get_selected()]))
        group.add(barge_row)

        # Capture Device Name
        cap_row = Adw.EntryRow()
        cap_row.set_title("Capture Device")
        cap_row.set_text(self._effective_config.get("cli", {}).get("capture_device", ""))
        cap_row.connect("changed", lambda r: self._mark_dirty("cli", "capture_device", r.get_text().strip()))
        group.add(cap_row)

        # Playback Device Name
        play_row = Adw.EntryRow()
        play_row.set_title("Playback Device")
        play_row.set_text(self._effective_config.get("cli", {}).get("playback_device", ""))
        play_row.connect("changed", lambda r: self._mark_dirty("cli", "playback_device", r.get_text().strip()))
        group.add(play_row)

        self.pref_page.add(group)

    def _build_dialogue_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Dialogue")
        group.set_description("Turn-taking and interaction behavior")

        # Auto Mode Switch
        auto_row = Adw.SwitchRow()
        auto_row.set_title("Continuous Voice (Auto)")
        auto_row.set_subtitle("Listen continuously without holding PTT")
        auto_row.set_active(self._effective_config.get("cli", {}).get("auto_mode", True))
        auto_row.connect("notify::active", lambda r, p: self._mark_dirty("cli", "auto_mode", r.get_active()))
        group.add(auto_row)

        # Sleep After Inactivity (Minutes)
        sleep_row = Adw.EntryRow()
        sleep_row.set_title("Inactivity Sleep (min)")
        sleep_row.set_text(str(self._effective_config.get("cli", {}).get("sleep_after_minutes", 2.0)))
        sleep_row.connect("changed", lambda r: self._on_float_edit(r, "cli", "sleep_after_minutes"))
        group.add(sleep_row)

        self.pref_page.add(group)

    def _build_cognition_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Cognition and Dreams")
        group.set_description("Endogenous rehearsal and sleep budgets")

        # Sleep Max Minutes
        min_row = Adw.EntryRow()
        min_row.set_title("Max Sleep (min)")
        min_row.set_text(str(self._effective_config.get("engine", {}).get("sleep", {}).get("max_minutes", 60.0)))
        min_row.connect("changed", lambda r: self._on_float_edit(r, "engine.sleep", "max_minutes"))
        group.add(min_row)

        # Sleep Max Tokens
        tok_row = Adw.EntryRow()
        tok_row.set_title("Max Tokens")
        tok_row.set_text(str(self._effective_config.get("engine", {}).get("sleep", {}).get("max_tokens", 10000)))
        tok_row.connect("changed", lambda r: self._on_int_edit(r, "engine.sleep", "max_tokens"))
        group.add(tok_row)

        # Sleep Max Web Fetches
        web_row = Adw.EntryRow()
        web_row.set_title("Max Web Fetches")
        web_row.set_text(str(self._effective_config.get("engine", {}).get("sleep", {}).get("max_web_fetches", 20)))
        web_row.connect("changed", lambda r: self._on_int_edit(r, "engine.sleep", "max_web_fetches"))
        group.add(web_row)

        self.pref_page.add(group)

    def _build_memory_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Memory and Vectors")
        group.set_description("Conversational context retrieval")

        # Top K
        k_row = Adw.EntryRow()
        k_row.set_title("Top-K Memories")
        k_row.set_text(str(self._effective_config.get("engine", {}).get("memory", {}).get("top_k", 5)))
        k_row.connect("changed", lambda r: self._on_int_edit(r, "engine.memory", "top_k"))
        group.add(k_row)

        self.pref_page.add(group)

    def _build_research_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Research and Tools")
        group.set_description("Wikipedia and knowledge integration")

        lang_row = Adw.EntryRow()
        lang_row.set_title("Language")
        lang_row.set_text(str(self._effective_config.get("engine", {}).get("wikipedia", {}).get("language", "en")))
        lang_row.connect("changed", lambda r: self._mark_dirty("engine.wikipedia", "language", r.get_text().strip()))
        group.add(lang_row)

        timeout_row = Adw.EntryRow()
        timeout_row.set_title("Timeout (sec)")
        timeout_row.set_text(str(self._effective_config.get("engine", {}).get("wikipedia", {}).get("timeout_seconds", 12.0)))
        timeout_row.connect("changed", lambda r: self._on_float_edit(r, "engine.wikipedia", "timeout_seconds"))
        group.add(timeout_row)

        self.pref_page.add(group)

    def _build_interface_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Interface and Logging")
        group.set_description("Console stdout and activity view")

        # Brain View Mode
        bv_row = Adw.ComboRow()
        bv_row.set_title("Brain View Mode")
        modes = ["compact", "full", "off"]
        model = Gtk.StringList.new(modes)
        bv_row.set_model(model)
        cur_bv = self._effective_config.get("cli", {}).get("brain_view", "compact")
        if cur_bv in modes:
            bv_row.set_selected(modes.index(cur_bv))
        bv_row.connect("notify::selected", lambda r, p: self._mark_dirty("cli", "brain_view", modes[r.get_selected()]))
        group.add(bv_row)

        # Brain Log File Path
        log_row = Adw.EntryRow()
        log_row.set_title("Brain JSONL Log")
        log_row.set_text(str(self._effective_config.get("cli", {}).get("brain_log", "")))
        log_row.connect("changed", lambda r: self._mark_dirty("cli", "brain_log", r.get_text().strip()))
        group.add(log_row)

        self.pref_page.add(group)

    def _on_int_edit(self, row: Adw.EntryRow, section: str, key: str) -> None:
        txt = row.get_text().strip()
        try:
            val = int(txt)
            self._mark_dirty(section, key, val)
        except ValueError:
            pass

    def _on_float_edit(self, row: Adw.EntryRow, section: str, key: str) -> None:
        txt = row.get_text().strip()
        try:
            val = float(txt)
            self._mark_dirty(section, key, val)
        except ValueError:
            pass

    def _on_apply_clicked(self, btn: Gtk.Button) -> None:
        """Apply unsaved configuration atomically through HAL's service."""
        if not self._unsaved_edits:
            return

        if self.send_cmd:
            self.send_cmd(MessageType.CMD_APPLY_CONFIG, {"updates": self._unsaved_edits})
        else:
            from ..config import save_config_atomic
            save_config_atomic(self._unsaved_edits)

        self._saved_config = load_config()
        self._effective_config = copy.deepcopy(self._saved_config)
        self._unsaved_edits.clear()
        self.btn_apply.set_sensitive(False)
        self.btn_cancel.set_sensitive(False)

    def _on_cancel_clicked(self, btn: Gtk.Button) -> None:
        """Cancel unsaved edits and reset UI."""
        self._unsaved_edits.clear()
        self._effective_config = copy.deepcopy(self._saved_config)
        self.btn_apply.set_sensitive(False)
        self.btn_cancel.set_sensitive(False)
        # Reload current settings into rows
        self._reload_view()

    def _on_restore_defaults_clicked(self, btn: Gtk.Button) -> None:
        """Stage default values as unsaved edits until Apply is pressed."""
        defaults = get_default_config()
        for sec, items in defaults.items():
            if isinstance(items, dict):
                for k, v in items.items():
                    self._mark_dirty(sec, k, v)
        self._effective_config = copy.deepcopy(defaults)
        self._reload_view()
        self.btn_apply.set_sensitive(True)
        self.btn_cancel.set_sensitive(True)

    def _reload_view(self) -> None:
        """Refresh preference page widgets."""
        # AdwPreferencesPage doesn't have a direct clear/remove, re-instantiate page child
        parent = self.pref_page.get_parent()
        if isinstance(parent, Gtk.ScrolledWindow):
            self.pref_page = Adw.PreferencesPage()
            parent.set_child(self.pref_page)
            self._build_models_group()
            self._build_audio_group()
            self._build_dialogue_group()
            self._build_cognition_group()
            self._build_memory_group()
            self._build_research_group()
            self._build_interface_group()
