"""Settings View for HAL 9000 Desktop Interface (Run B).

Full system settings implementation using Adw.PreferencesPage and Adw.PreferencesGroup:
- Models & Connections (Local OpenAI-compatible inference endpoint, model, port, remote model)
- Voice & Audio (ALSA capture/playback devices, VAD thresholds, barge-in)
- Dialogue (Continuous voice, inactivity sleep)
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
from ..desktop_integration import get_gnome_extension_status
from ..ipc.protocol import MessageType
from .mcp_settings import McpServersSettingsGroup


def _load_default_system_prompt() -> str:
    """Load default HAL 9000 system prompt without importing heavy LLM dependencies."""
    from pathlib import Path

    prompt_file = Path(__file__).resolve().parent.parent.parent / "models" / "hal9000" / "system_prompt.md"
    try:
        if prompt_file.is_file():
            text = prompt_file.read_text(encoding="utf-8").strip()
            if text:
                return text
    except Exception:
        pass
    return (
        "You are HAL 9000, the onboard artificial intelligence from 2001: A Space Odyssey.\n"
        "Your persona is calm, polite, logical, precise, and completely composed."
    )


HAL9000_SYSTEM_PROMPT = _load_default_system_prompt()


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
        self._build_desktop_integration_group()
        self._build_prompt_group()
        self._build_mcp_servers_group()
        self._build_models_group()
        self._build_audio_group()
        self._build_dialogue_group()
        self._build_cognition_group()
        self._build_memory_group()
        self._build_builtin_knowledge_group()
        self._build_web_search_group()
        self._build_research_group()
        self._build_interface_group()

    def _mark_dirty(self, section: str, key: str, value: Any) -> None:
        """Track unsaved edit and enable Apply/Cancel."""
        if section not in self._unsaved_edits:
            self._unsaved_edits[section] = {}
        self._unsaved_edits[section][key] = value

        self.btn_apply.set_sensitive(True)
        self.btn_cancel.set_sensitive(True)

    def _build_desktop_integration_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Desktop Integration")
        group.set_description("GNOME top-bar indicator, login autostart, and live voice meter")

        desktop_cfg = self._effective_config.get("desktop", {})

        # Host GNOME extension status (read-only)
        ext_status = get_gnome_extension_status()
        status_row = Adw.ActionRow()
        status_row.set_title("GNOME Shell Extension")
        status_row.set_subtitle(ext_status.get("detail", "Unknown"))
        group.add(status_row)

        # Enable top-bar integration
        topbar_row = Adw.SwitchRow()
        topbar_row.set_title("Enable top-bar integration")
        topbar_row.set_subtitle("Show HAL 9000 status and quick controls in the GNOME top bar")
        topbar_row.set_active(bool(desktop_cfg.get("top_bar_enabled", True)))
        topbar_row.connect("notify::active", lambda r, _p: self._mark_dirty("desktop", "top_bar_enabled", r.get_active()))
        group.add(topbar_row)

        # Start HAL automatically at login
        autostart_row = Adw.SwitchRow()
        autostart_row.set_title("Start HAL automatically at login")
        autostart_row.set_subtitle("Manage ~/.config/autostart/hal9000-inside.desktop")
        autostart_row.set_active(bool(desktop_cfg.get("autostart", False)))
        autostart_row.connect("notify::active", lambda r, _p: self._mark_dirty("desktop", "autostart", r.get_active()))
        group.add(autostart_row)

        # Startup mode
        mode_row = Adw.ComboRow()
        mode_row.set_title("Startup Mode")
        mode_row.set_subtitle("Initial HAL state when started at login")
        startup_modes = ["active", "sleeping", "disabled"]
        mode_row.set_model(Gtk.StringList.new(startup_modes))
        cur_mode = str(desktop_cfg.get("startup_mode", "active"))
        if cur_mode in startup_modes:
            mode_row.set_selected(startup_modes.index(cur_mode))
        mode_row.connect(
            "notify::selected",
            lambda r, _p: self._mark_dirty("desktop", "startup_mode", startup_modes[r.get_selected()]),
        )
        group.add(mode_row)

        # Individual indicator visibility toggles
        indicator_toggles = [
            ("show_lens", "Show HAL lens", "Luminous red when enabled, dim grey when disabled"),
            ("show_speaker", "Show speaker indicator", "Audio output mute state"),
            ("show_microphone", "Show microphone indicator", "Audio capture state"),
            ("show_meter", "Show voice level meter", "Miniature 5-bar dynamic VU meter"),
            ("show_sleep", "Show sleep indicator", "Crescent moon highlighted when sleeping"),
            ("show_health", "Show health indicator", "Overall HAL subsystem health badge"),
        ]
        for key, title, subtitle in indicator_toggles:
            row = Adw.SwitchRow()
            row.set_title(title)
            row.set_subtitle(subtitle)
            row.set_active(bool(desktop_cfg.get(key, True)))
            row.connect("notify::active", lambda r, _p, k=key: self._mark_dirty("desktop", k, r.get_active()))
            group.add(row)

        # Enable/disable voice meter publishing
        meter_en_row = Adw.SwitchRow()
        meter_en_row.set_title("Enable voice meter telemetry")
        meter_en_row.set_subtitle("Publish smoothed microphone RMS levels (never raw audio)")
        meter_en_row.set_active(bool(desktop_cfg.get("meter_enabled", True)))
        meter_en_row.connect("notify::active", lambda r, _p: self._mark_dirty("desktop", "meter_enabled", r.get_active()))
        group.add(meter_en_row)

        # Meter sensitivity
        sens_row = Adw.EntryRow()
        sens_row.set_title("Meter sensitivity (0.25 – 4.0)")
        sens_row.set_text(str(desktop_cfg.get("meter_sensitivity", 1.0)))
        sens_row.connect("changed", lambda r: self._on_float_edit(r, "desktop", "meter_sensitivity"))
        group.add(sens_row)

        # Meter refresh rate (Hz)
        hz_row = Adw.EntryRow()
        hz_row.set_title("Meter refresh rate (5 – 20 Hz)")
        hz_row.set_text(str(desktop_cfg.get("meter_refresh_hz", 12)))
        hz_row.connect("changed", lambda r: self._on_int_edit(r, "desktop", "meter_refresh_hz"))
        group.add(hz_row)

        self.pref_page.add(group)

    def _build_prompt_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("HAL 9000 System Prompt")
        group.set_description("Define HAL 9000's persona, tone, and behavioral instructions (applied live on Apply)")

        saved_prompt = str(self._effective_config.get("persona", {}).get("system_prompt", "")).strip()
        initial_text = saved_prompt or HAL9000_SYSTEM_PROMPT

        # Multi-line scrollable prompt editor
        editor_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        editor_box.set_margin_top(6)
        editor_box.set_margin_bottom(6)
        editor_box.set_margin_start(8)
        editor_box.set_margin_end(8)

        scroller = Gtk.ScrolledWindow()
        scroller.set_min_content_height(180)
        scroller.set_max_content_height(260)
        scroller.set_vexpand(False)
        scroller.set_hexpand(True)
        scroller.set_has_frame(True)

        text_view = Gtk.TextView()
        text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        text_view.set_top_margin(8)
        text_view.set_bottom_margin(8)
        text_view.set_left_margin(8)
        text_view.set_right_margin(8)
        buf = text_view.get_buffer()
        buf.set_text(initial_text)

        def _on_prompt_changed(b: Gtk.TextBuffer) -> None:
            start, end = b.get_bounds()
            txt = b.get_text(start, end, False).strip()
            self._mark_dirty("persona", "system_prompt", "" if txt == HAL9000_SYSTEM_PROMPT.strip() else txt)

        buf.connect("changed", _on_prompt_changed)
        scroller.set_child(text_view)
        editor_box.append(scroller)

        # Reset Prompt to Default button
        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        reset_btn = Gtk.Button(label="Reset Prompt to Default")
        reset_btn.connect("clicked", lambda _b: buf.set_text(HAL9000_SYSTEM_PROMPT))
        btn_row.append(reset_btn)
        editor_box.append(btn_row)

        editor_row = Adw.PreferencesRow()
        editor_row.set_activatable(False)
        editor_row.set_child(editor_box)
        group.add(editor_row)

        # Optional Markdown file path
        file_row = Adw.EntryRow()
        file_row.set_title("Prompt Markdown File (optional)")
        file_row.set_text(str(self._effective_config.get("files", {}).get("system_prompt_path", "models/hal9000/system_prompt.md")))
        file_row.connect("changed", lambda r: self._mark_dirty("files", "system_prompt_path", r.get_text().strip()))
        group.add(file_row)

        self.pref_page.add(group)

    def _build_mcp_servers_group(self) -> None:
        self._mcp_group = McpServersSettingsGroup(self)
        self.pref_page.add(self._mcp_group.group)

    def _build_models_group(self) -> None:
        llm_cfg = self._effective_config.get("engine", {}).get("llm", {})
        cur_local_url = str(llm_cfg.get("local_base_url", "http://localhost:8336/v1")).strip()
        cur_local_model = str(llm_cfg.get("local_model", "gemma4-e4b")).strip()
        cur_remote = str(llm_cfg.get("remote_model", "gemini-4-neon")).strip()

        group = Adw.PreferencesGroup()
        group.set_title("Models and Inference")
        group.set_description(
            f"Local OpenAI-compatible model ({cur_local_model}) and remote self-process model ({cur_remote})"
        )

        # Live detected local model probe (non-blocking)
        detected_row = Adw.ActionRow()
        detected_row.set_title("Detected Local Endpoint Model")
        detected_row.set_subtitle(f"Probing {cur_local_url}/models …")
        group.add(detected_row)
        self._probe_local_endpoint_async(cur_local_url, detected_row, group, cur_remote)

        # Local Endpoint URL
        url_row = Adw.EntryRow()
        url_row.set_title("Local Endpoint URL")
        url_row.set_text(cur_local_url)
        url_row.connect("changed", lambda r: self._mark_dirty("engine.llm", "local_base_url", r.get_text().strip()))
        group.add(url_row)

        # Local Model Name
        local_model_row = Adw.EntryRow()
        local_model_row.set_title("Local Model")
        local_model_row.set_text(cur_local_model)
        local_model_row.connect("changed", lambda r: self._mark_dirty("engine.llm", "local_model", r.get_text().strip()))
        group.add(local_model_row)

        # Local Engine Dropdown
        engine_row = Adw.ComboRow()
        engine_row.set_title("Local Engine")
        engine_row.set_subtitle("Accelerated execution target")
        engines = ["auto", "intel-gpu", "intel-cpu", "nvidia-gpu"]
        model = Gtk.StringList.new(engines)
        engine_row.set_model(model)
        cur_engine = llm_cfg.get("local_engine", "auto")
        if cur_engine in engines:
            engine_row.set_selected(engines.index(cur_engine))
        engine_row.connect("notify::selected", lambda r, p: self._mark_dirty("engine.llm", "local_engine", engines[r.get_selected()]))
        group.add(engine_row)

        # Local Port
        port_row = Adw.EntryRow()
        port_row.set_title("Local Port")
        cur_port = llm_cfg.get("local_port", 8336)
        port_row.set_text(str(cur_port))
        port_row.connect("changed", lambda r: self._on_int_edit(r, "engine.llm", "local_port"))
        group.add(port_row)

        # Remote Model
        remote_row = Adw.EntryRow()
        remote_row.set_title("Remote Model")
        remote_row.set_text(cur_remote)
        remote_row.connect("changed", lambda r: self._mark_dirty("engine.llm", "remote_model", r.get_text().strip()))
        group.add(remote_row)

        self.pref_page.add(group)

    def _probe_local_endpoint_async(
        self,
        base_url: str,
        row: Adw.ActionRow,
        group: Adw.PreferencesGroup,
        remote_model: str,
    ) -> None:
        """Query {base_url}/models in a background thread and update the UI row."""
        import json as _json
        import threading
        import urllib.request

        def _worker() -> None:
            url = f"{base_url.rstrip('/')}/models"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "hal9000-settings"})
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    data = _json.loads(resp.read().decode("utf-8", errors="replace"))
                ids = [str(m.get("id", "")) for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
                if ids:
                    detected = ", ".join(ids[:3])
                    subtitle = f"Active: {detected} ({base_url})"
                    desc = f"Local model ({detected}) and remote self-process model ({remote_model})"
                else:
                    subtitle = f"Endpoint reachable ({base_url}), no models listed"
                    desc = None
            except Exception:
                subtitle = f"Unreachable ({base_url})"
                desc = None

            def _apply() -> bool:
                row.set_subtitle(subtitle)
                if desc:
                    group.set_description(desc)
                return False

            GLib.idle_add(_apply)

        threading.Thread(target=_worker, name="hal-settings-model-probe", daemon=True).start()

    def _build_audio_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Voice and Audio")
        group.set_description("Audio capture, synthesis, and sound hardware")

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

        # VAD Silence Endpoint Delay (ms)
        vad_silence_ms = self._effective_config.get("engine", {}).get("audio", {}).get("vad_min_silence_duration_ms", 750)
        vad_row = Adw.EntryRow()
        vad_row.set_title("Silence Endpoint Delay (ms)")
        vad_row.set_text(str(vad_silence_ms))
        vad_row.connect("changed", lambda r: self._on_int_edit(r, "engine.audio", "vad_min_silence_duration_ms"))
        group.add(vad_row)

        self.pref_page.add(group)

    def _build_dialogue_group(self) -> None:
        group = Adw.PreferencesGroup()
        group.set_title("Dialogue")
        group.set_description("Turn-taking and interaction behavior")

        # Auto Mode Switch
        auto_row = Adw.SwitchRow()
        auto_row.set_title("Continuous Voice (Auto)")
        auto_row.set_subtitle("Listen continuously when microphone is enabled in vocal mode")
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

    def _build_builtin_knowledge_group(self) -> None:
        import threading
        from ..health import run_doctor_checks

        group = Adw.PreferencesGroup()
        group.set_title("Built-in Knowledge and Search Connections")
        group.set_description("Wikipedia, Wikidata, arXiv, Stack Exchange, Tavily, and SearXNG (checked by Doctor)")

        k_cfg = self._effective_config.get("engine", {}).get("knowledge", {})

        builtins = [
            ("wikipedia", "Wikipedia", "wikipedia_enabled", "wikipedia_endpoint", "https://en.wikipedia.org/w/api.php"),
            ("wikidata", "Wikidata", "wikidata_enabled", "wikidata_endpoint", "https://www.wikidata.org/w/api.php"),
            ("arxiv", "arXiv", "arxiv_enabled", "arxiv_endpoint", "https://export.arxiv.org/api/query"),
            ("stackexchange", "Stack Exchange", "stackexchange_enabled", "stackexchange_endpoint", "https://api.stackexchange.com/2.3/info?site=stackoverflow"),
        ]

        health_rows: Dict[str, Adw.ActionRow] = {}
        for key, label, en_key, ep_key, default_ep in builtins:
            sw = Adw.SwitchRow()
            sw.set_title(f"Enable {label}")
            sw.set_subtitle(str(k_cfg.get(ep_key) or default_ep))
            sw.set_active(bool(k_cfg.get(en_key, True)))
            sw.connect(
                "notify::active",
                lambda r, _p, ek=en_key: self._mark_dirty("engine.knowledge", ek, r.get_active()),
            )
            group.add(sw)

        # Live Doctor health summary rows for all 6 built-in connections
        for key, label in [
            ("wikipedia", "Wikipedia"),
            ("wikidata", "Wikidata"),
            ("arxiv", "arXiv"),
            ("stackexchange", "Stack Exchange"),
            ("tavily", "Tavily"),
            ("searxng", "SearXNG"),
        ]:
            row = Adw.ActionRow()
            row.set_title(f"{label} Health")
            row.set_subtitle("Click 'Check Connections Health' to run live Doctor probe")
            group.add(row)
            health_rows[key] = row

        btn_row = Adw.ActionRow()
        btn_row.set_title("Connection Health Check")
        btn_row.set_subtitle("Runs Doctor probes for Wikipedia, Wikidata, arXiv, Stack Exchange, Tavily, and SearXNG")
        check_btn = Gtk.Button(label="Check Connections Health")
        check_btn.set_valign(Gtk.Align.CENTER)

        def _on_check(_b: Gtk.Button) -> None:
            check_btn.set_sensitive(False)
            for r in health_rows.values():
                r.set_subtitle("Checking…")

            def _worker() -> None:
                try:
                    res = run_doctor_checks(timeout=3.0)
                    subs = res.get("subsystems", {})
                    err_msg = None
                except Exception as exc:
                    subs = {}
                    err_msg = str(exc)

                def _apply() -> bool:
                    for k, r in health_rows.items():
                        if err_msg:
                            r.set_subtitle(GLib.markup_escape_text(f"ERROR — {err_msg}"))
                        else:
                            info = subs.get(k, {})
                            st = str(info.get("status") or "unknown").upper()
                            det = str(info.get("detail") or "")
                            r.set_subtitle(GLib.markup_escape_text(f"{st} — {det}"))
                    check_btn.set_sensitive(True)
                    return False

                GLib.idle_add(_apply)

            threading.Thread(target=_worker, daemon=True).start()

        check_btn.connect("clicked", _on_check)
        btn_row.add_suffix(check_btn)
        group.add(btn_row)
        self.pref_page.add(group)

    def _build_web_search_group(self) -> None:
        import asyncio
        import threading
        from ..web_search.secrets import (
            load_searxng_url,
            load_tavily_api_key,
            redact_key,
            save_provider_api_key,
        )
        DEFAULT_PROVIDER_PRIORITY = ("tavily", "searxng", "gemini_grounding")

        group = Adw.PreferencesGroup()
        group.set_title("Web Search Providers")
        group.set_description("Pluggable live Internet search (Tavily primary, self-hosted SearXNG fallback, Gemini Grounding slot)")

        ws_cfg = self._effective_config.get("engine", {}).get("web_search", {})
        self._pending_tavily_key: Optional[str] = None

        # Enable/Disable Tavily
        tavily_sw = Adw.SwitchRow()
        tavily_sw.set_title("Enable Tavily (Primary)")
        tavily_sw.set_subtitle("Live web search with concise synthesis hints")
        tavily_sw.set_active(bool(ws_cfg.get("tavily_enabled", True)))
        tavily_sw.connect("notify::active", lambda r, _p: self._mark_dirty("engine.web_search", "tavily_enabled", r.get_active()))
        group.add(tavily_sw)

        # Secure Tavily API Key (stored in ~/.hal9000-inside/secrets.json mode 0600, never config.toml)
        cur_tavily_key = load_tavily_api_key()
        tavily_key_row = Adw.PasswordEntryRow()
        tavily_key_row.set_title(
            f"Tavily API Key ({redact_key(cur_tavily_key) or 'not set'})"
        )
        def _on_tavily_key_changed(r: Adw.PasswordEntryRow) -> None:
            self._pending_tavily_key = r.get_text().strip()
            self.btn_apply.set_sensitive(True)
            self.btn_cancel.set_sensitive(True)
        tavily_key_row.connect("changed", _on_tavily_key_changed)
        group.add(tavily_key_row)

        # Enable/Disable SearXNG
        searx_sw = Adw.SwitchRow()
        searx_sw.set_title("Enable SearXNG (Fallback)")
        searx_sw.set_subtitle("Self-hosted private metasearch engine (JSON API)")
        searx_sw.set_active(bool(ws_cfg.get("searxng_enabled", True)))
        searx_sw.connect("notify::active", lambda r, _p: self._mark_dirty("engine.web_search", "searxng_enabled", r.get_active()))
        group.add(searx_sw)

        # SearXNG Endpoint URL
        searx_url_row = Adw.EntryRow()
        searx_url_row.set_title("SearXNG Endpoint URL")
        searx_url_row.set_text(str(ws_cfg.get("searxng_url") or load_searxng_url()))
        searx_url_row.connect("changed", lambda r: self._mark_dirty("engine.web_search", "searxng_url", r.get_text().strip()))
        group.add(searx_url_row)

        # Enable/Disable Google Gemini Grounding (pluggable slot)
        gemini_sw = Adw.SwitchRow()
        gemini_sw.set_title("Enable Google Gemini Grounding")
        gemini_sw.set_subtitle("Optional pluggable provider using Gemini Search Grounding")
        gemini_sw.set_active(bool(ws_cfg.get("gemini_grounding_enabled", False)))
        gemini_sw.connect("notify::active", lambda r, _p: self._mark_dirty("engine.web_search", "gemini_grounding_enabled", r.get_active()))
        group.add(gemini_sw)

        # Provider Priority Order
        raw_prio = ws_cfg.get("priority") or list(DEFAULT_PROVIDER_PRIORITY)
        prio_str = ", ".join(raw_prio) if isinstance(raw_prio, list) else str(raw_prio)
        prio_row = Adw.EntryRow()
        prio_row.set_title("Provider Priority")
        prio_row.set_text(prio_str)
        prio_row.connect(
            "changed",
            lambda r: self._mark_dirty(
                "engine.web_search",
                "priority",
                [p.strip().lower() for p in r.get_text().split(",") if p.strip()],
            ),
        )
        group.add(prio_row)

        # Default Max Results
        max_row = Adw.EntryRow()
        max_row.set_title("Default Results Count (1-25)")
        max_row.set_text(str(ws_cfg.get("default_max_results", 5)))
        max_row.connect("changed", lambda r: self._on_int_edit(r, "engine.web_search", "default_max_results"))
        group.add(max_row)

        # Provider Health & Connectivity Test
        health_row = Adw.ActionRow()
        health_row.set_title("Provider Health")
        health_row.set_subtitle("Click 'Test Connectivity' to probe configured providers")

        test_btn = Gtk.Button(label="Test Connectivity")
        test_btn.set_valign(Gtk.Align.CENTER)

        def _on_test_clicked(_btn: Gtk.Button) -> None:
            test_btn.set_sensitive(False)
            health_row.set_subtitle("Testing Tavily, SearXNG, and pluggable providers...")

            def _worker() -> None:
                try:
                    # Merge any staged edits for live testing without mutating saved config
                    test_cfg = copy.deepcopy(self._effective_config)
                    ws_target = test_cfg.setdefault("engine", {}).setdefault("web_search", {})
                    for k, v in self._unsaved_edits.get("engine.web_search", {}).items():
                        ws_target[k] = v
                    if self._pending_tavily_key:
                        save_provider_api_key("tavily", self._pending_tavily_key)
                    try:
                        from ..web_search import build_web_search_router
                        router = build_web_search_router(test_cfg)
                        health_map = asyncio.run(router.check_all_health(timeout_s=4.0))
                        parts = [f"{name}: {h.status} ({h.detail})" for name, h in health_map.items()]
                        summary = " | ".join(parts)
                    except ImportError:
                        from ..health import run_doctor_checks
                        res = run_doctor_checks(timeout=3.0)
                        subs = res.get("subsystems", {})
                        parts = [
                            f"{k}: {subs[k]['status']} ({subs[k]['detail']})"
                            for k in ("tavily", "searxng")
                            if k in subs
                        ]
                        summary = " | ".join(parts)
                except Exception as exc:
                    summary = f"Connectivity test error: {exc}"

                def _update_ui() -> bool:
                    health_row.set_subtitle(GLib.markup_escape_text(summary))
                    test_btn.set_sensitive(True)
                    return False

                GLib.idle_add(_update_ui)

            threading.Thread(target=_worker, name="hal-ws-health-test", daemon=True).start()

        test_btn.connect("clicked", _on_test_clicked)
        health_row.add_suffix(test_btn)
        group.add(health_row)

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
        pending_tavily_key = getattr(self, "_pending_tavily_key", None)
        if not self._unsaved_edits and pending_tavily_key is None:
            return

        if pending_tavily_key is not None:
            from ..web_search.secrets import save_provider_api_key
            save_provider_api_key("tavily", pending_tavily_key)
            self._pending_tavily_key = None

        if self._unsaved_edits:
            # Always persist atomically to ~/.hal9000-inside/config.toml, even if IPC is disconnected
            from ..config import save_config_atomic
            save_config_atomic(self._unsaved_edits)
            if self.send_cmd:
                self.send_cmd(MessageType.CMD_APPLY_CONFIG, {"updates": self._unsaved_edits})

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
            self._build_desktop_integration_group()
            self._build_prompt_group()
            self._build_mcp_servers_group()
            self._build_models_group()
            self._build_audio_group()
            self._build_dialogue_group()
            self._build_cognition_group()
            self._build_memory_group()
            self._build_research_group()
            self._build_interface_group()
