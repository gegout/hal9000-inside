"""GTK4/libadwaita MCP Servers Settings Section, Editor Dialog, and Tool Inspector.

Zero third-party dependency at import time (safe under system /usr/bin/python3).
Performs live MCP handshake testing via the project's .venv/bin/python or
hal9000-inside CLI subprocess so GNOME/GTK never blocks.
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk

from ..mcp.registry import (
    McpConnectionStatus,
    McpPermissionPolicy,
    McpServerConfig,
    McpServerRegistry,
    McpTransport,
    mask_secret,
)

STATUS_LABELS = {
    McpConnectionStatus.CONNECTED.value: "Connected",
    McpConnectionStatus.CONNECTING.value: "Connecting…",
    McpConnectionStatus.DISABLED.value: "Disabled",
    McpConnectionStatus.DEGRADED.value: "Degraded",
    McpConnectionStatus.FAILED.value: "Failed",
}


class McpServersSettingsGroup:
    """Builds and manages the 'MCP Servers' PreferencesGroup inside SettingsView."""

    def __init__(
        self,
        parent_widget: Gtk.Widget,
        registry: Optional[McpServerRegistry] = None,
        on_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        self.parent_widget = parent_widget
        self.registry = registry or McpServerRegistry()
        self.on_changed = on_changed
        self.group = Adw.PreferencesGroup()
        self.group.set_title("MCP Servers")
        self.group.set_description("Manage local stdio and remote HTTP/SSE Model Context Protocol tool servers")
        self._rows: List[Gtk.Widget] = []
        self._build_header_actions()
        self.refresh()

    def _build_header_actions(self) -> None:
        btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)

        add_btn = Gtk.Button(label="+ Add MCP Server")
        add_btn.add_css_class("suggested-action")
        add_btn.connect("clicked", lambda _b: self._open_editor(None))
        btn_box.append(add_btn)

        imp_btn = Gtk.Button(label="Import JSON")
        imp_btn.connect("clicked", lambda _b: self._open_import_dialog())
        btn_box.append(imp_btn)

        exp_btn = Gtk.Button(label="Export JSON")
        exp_btn.connect("clicked", lambda _b: self._open_export_dialog())
        btn_box.append(exp_btn)

        self.group.set_header_suffix(btn_box)

    def refresh(self) -> None:
        for row in self._rows:
            self.group.remove(row)
        self._rows.clear()

        servers = self.registry.list_servers()
        if not servers:
            empty = Adw.ActionRow()
            empty.set_title("No MCP servers configured")
            empty.set_subtitle("Click '+ Add MCP Server' or 'Import JSON' to connect external tools")
            self.group.add(empty)
            self._rows.append(empty)
            return

        for srv in servers:
            rt = self.registry.get_runtime(srv.id)
            status_txt = STATUS_LABELS.get(rt.status, rt.status.capitalize())
            tool_cnt = len(rt.tools)
            lat_txt = f" · {rt.latency_ms:.0f} ms" if rt.latency_ms > 0 else ""
            sub = f"{srv.description or srv.url or srv.command}  [{srv.transport}] · {status_txt} · {tool_cnt} tool(s){lat_txt}"

            row = Adw.ActionRow()
            row.set_title(srv.name)
            row.set_subtitle(sub)
            row.set_activatable(True)
            row.connect("activated", lambda _r, s=srv: self._open_inspector(s))

            # Enabled toggle
            sw = Gtk.Switch()
            sw.set_valign(Gtk.Align.CENTER)
            sw.set_active(srv.enabled)
            sw.connect("state-set", self._on_toggle_server, srv)
            row.add_suffix(sw)

            # Inspect, Edit, Remove buttons
            insp_btn = Gtk.Button(label="Inspect")
            insp_btn.set_valign(Gtk.Align.CENTER)
            insp_btn.connect("clicked", lambda _b, s=srv: self._open_inspector(s))
            row.add_suffix(insp_btn)

            edit_btn = Gtk.Button(label="Edit")
            edit_btn.set_valign(Gtk.Align.CENTER)
            edit_btn.connect("clicked", lambda _b, s=srv: self._open_editor(s))
            row.add_suffix(edit_btn)

            rm_btn = Gtk.Button(label="Remove")
            rm_btn.set_valign(Gtk.Align.CENTER)
            rm_btn.add_css_class("destructive-action")
            rm_btn.connect("clicked", lambda _b, sid=srv.id: self._remove_server(sid))
            row.add_suffix(rm_btn)

            self.group.add(row)
            self._rows.append(row)

    def _on_toggle_server(self, _sw: Gtk.Switch, state: bool, srv: McpServerConfig) -> bool:
        srv.enabled = bool(state)
        self.registry.upsert_server(srv)
        self.refresh()
        if self.on_changed:
            self.on_changed()
        return False

    def _remove_server(self, server_id: str) -> None:
        self.registry.remove_server(server_id)
        self.refresh()
        if self.on_changed:
            self.on_changed()

    def _run_handshake_probe_async(self, cfg: McpServerConfig, on_done: Callable[[Dict[str, Any]], None]) -> None:
        """Run a genuine MCP handshake & discovery via .venv/bin/python in background."""
        repo_root = Path(__file__).resolve().parent.parent.parent
        venv_py = repo_root / ".venv" / "bin" / "python"
        py_bin = str(venv_py) if venv_py.is_file() else "python3"
        payload_json = json.dumps(cfg.to_dict(include_secrets=True))

        def _worker() -> None:
            code = (
                "import asyncio, json, sys; "
                "from dataclasses import asdict; "
                "from hal9000_inside.mcp.registry import McpServerConfig, test_mcp_server_connection; "
                "cfg = McpServerConfig.from_dict(json.loads(sys.stdin.read())); "
                "rt = asyncio.run(test_mcp_server_connection(cfg)); "
                "print(json.dumps(asdict(rt)))"
            )
            try:
                res = subprocess.run(
                    [py_bin, "-c", code],
                    input=payload_json,
                    capture_output=True,
                    text=True,
                    timeout=cfg.connect_timeout_s + 5.0,
                )
                data = json.loads(res.stdout.strip()) if res.stdout.strip().startswith("{") else {
                    "status": "failed",
                    "last_error": (res.stderr or "Probe failed")[:200],
                }
            except Exception as exc:
                data = {"status": "failed", "last_error": str(exc)[:200]}
            GLib.idle_add(lambda: (on_done(data), False)[1])

        threading.Thread(target=_worker, name="hal-mcp-test-conn", daemon=True).start()

    # -------------------------------------------------------------------------
    # Server Editor Dialog
    # -------------------------------------------------------------------------

    def _open_editor(self, existing: Optional[McpServerConfig]) -> None:
        win = Gtk.Window(title="Edit MCP Server" if existing else "Add MCP Server")
        win.set_default_size(560, 660)
        root_win = self.parent_widget.get_root()
        if isinstance(root_win, Gtk.Window):
            win.set_transient_for(root_win)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        scroller = Gtk.ScrolledWindow()
        scroller.set_vexpand(True)
        page = Adw.PreferencesPage()
        scroller.set_child(page)
        outer.append(scroller)

        grp = Adw.PreferencesGroup()
        grp.set_title("Server Configuration")
        page.add(grp)

        name_row = Adw.EntryRow(title="Name")
        name_row.set_text(existing.name if existing else "")
        grp.add(name_row)

        desc_row = Adw.EntryRow(title="Description")
        desc_row.set_text(existing.description if existing else "")
        grp.add(desc_row)

        transports = [McpTransport.STREAMABLE_HTTP.value, McpTransport.STDIO.value, McpTransport.SSE.value]
        tr_row = Adw.ComboRow(title="Transport")
        tr_row.set_model(Gtk.StringList.new(transports))
        if existing and existing.transport in transports:
            tr_row.set_selected(transports.index(existing.transport))
        grp.add(tr_row)

        url_row = Adw.EntryRow(title="Remote URL (HTTP / SSE)")
        url_row.set_text(existing.url if existing else "")
        grp.add(url_row)

        cmd_row = Adw.EntryRow(title="Executable (stdio, no shell)")
        cmd_row.set_text(existing.command if existing else "")
        grp.add(cmd_row)

        args_row = Adw.EntryRow(title="Arguments (JSON array, e.g. [\"-m\", \"my_mcp\"])")
        args_row.set_text(json.dumps(existing.args) if existing else "[]")
        grp.add(args_row)

        env_row = Adw.EntryRow(title="Environment Variables (JSON object)")
        env_row.set_text(json.dumps(existing.env) if existing else "{}")
        grp.add(env_row)

        token_row = Adw.PasswordEntryRow(title="Bearer Token (masked)")
        if existing and existing.bearer_token:
            token_row.set_text(mask_secret(existing.bearer_token))
        grp.add(token_row)

        policies = [
            McpPermissionPolicy.READ_ONLY.value,
            McpPermissionPolicy.ASK.value,
            McpPermissionPolicy.AUTHORIZED.value,
            McpPermissionPolicy.DISABLED.value,
        ]
        pol_row = Adw.ComboRow(title="Permission Policy")
        pol_row.set_model(Gtk.StringList.new(policies))
        if existing and existing.policy in policies:
            pol_row.set_selected(policies.index(existing.policy))
        grp.add(pol_row)

        auto_row = Adw.SwitchRow(title="Connect automatically at startup")
        auto_row.set_active(existing.auto_connect if existing else True)
        grp.add(auto_row)

        timeout_row = Adw.EntryRow(title="Execution Timeout (seconds)")
        timeout_row.set_text(str(existing.exec_timeout_s if existing else 15.0))
        grp.add(timeout_row)

        status_lbl = Gtk.Label(label="")
        status_lbl.set_wrap(True)
        status_lbl.set_margin_start(16)
        status_lbl.set_margin_end(16)
        status_lbl.set_margin_top(6)
        outer.append(status_lbl)

        def _build_cfg() -> Optional[McpServerConfig]:
            try:
                parsed_args = json.loads(args_row.get_text().strip() or "[]")
                parsed_env = json.loads(env_row.get_text().strip() or "{}")
                if not isinstance(parsed_args, list) or not isinstance(parsed_env, dict):
                    raise ValueError("Args must be a JSON list and Env must be a JSON object.")
                t_val = float(timeout_row.get_text().strip() or "15.0")
            except Exception as exc:
                status_lbl.set_text(f"Validation error: {exc}")
                return None

            return McpServerConfig.from_dict({
                "id": existing.id if existing else name_row.get_text().strip(),
                "name": name_row.get_text().strip(),
                "description": desc_row.get_text().strip(),
                "enabled": existing.enabled if existing else True,
                "transport": transports[tr_row.get_selected()],
                "url": url_row.get_text().strip(),
                "command": cmd_row.get_text().strip(),
                "args": parsed_args,
                "env": parsed_env,
                "bearer_token": token_row.get_text().strip(),
                "exec_timeout_s": t_val,
                "auto_connect": auto_row.get_active(),
                "policy": policies[pol_row.get_selected()],
            })

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.set_margin_top(10)
        bar.set_margin_bottom(12)
        bar.set_margin_start(16)
        bar.set_margin_end(16)

        test_btn = Gtk.Button(label="Test Connection")
        def _on_test(_b: Gtk.Button) -> None:
            cfg = _build_cfg()
            if cfg is None:
                return
            status_lbl.set_text("Testing MCP handshake & discovering capabilities…")
            def _done(data: Dict[str, Any]) -> None:
                if data.get("status") == "connected":
                    n_tools = len(data.get("tools", []))
                    status_lbl.set_text(
                        f"Connected ({data.get('latency_ms', 0)} ms) · {data.get('server_version', 'MCP')} · {n_tools} tool(s) discovered"
                    )
                else:
                    status_lbl.set_text(f"Failed: {data.get('last_error', 'Unknown error')}")
            self._run_handshake_probe_async(cfg, _done)
        test_btn.connect("clicked", _on_test)
        bar.append(test_btn)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        bar.append(spacer)

        cancel_btn = Gtk.Button(label="Cancel")
        cancel_btn.connect("clicked", lambda _b: win.close())
        bar.append(cancel_btn)

        save_btn = Gtk.Button(label="Save")
        save_btn.add_css_class("suggested-action")
        def _on_save(_b: Gtk.Button) -> None:
            cfg = _build_cfg()
            if cfg is None:
                return
            ok, msg = self.registry.upsert_server(cfg)
            if not ok:
                status_lbl.set_text(f"Error: {msg}")
                return
            self.refresh()
            if self.on_changed:
                self.on_changed()
            win.close()
        save_btn.connect("clicked", _on_save)
        bar.append(save_btn)

        outer.append(bar)
        win.set_child(outer)
        win.present()

    # -------------------------------------------------------------------------
    # Server & Tool Inspector Dialog
    # -------------------------------------------------------------------------

    def _open_inspector(self, srv: McpServerConfig) -> None:
        win = Gtk.Window(title=f"MCP Inspector — {srv.name}")
        win.set_default_size(640, 680)
        root_win = self.parent_widget.get_root()
        if isinstance(root_win, Gtk.Window):
            win.set_transient_for(root_win)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        outer.set_margin_top(12)
        outer.set_margin_bottom(12)
        outer.set_margin_start(14)
        outer.set_margin_end(14)

        rt = self.registry.get_runtime(srv.id)
        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        info_lbl = Gtk.Label(
            label=f"{srv.name} ({srv.transport}) · {STATUS_LABELS.get(rt.status, rt.status)} · {rt.server_version or 'Version unknown'}"
        )
        info_lbl.set_xalign(0.0)
        info_lbl.set_hexpand(True)
        hdr.append(info_lbl)

        refresh_btn = Gtk.Button(label="Refresh Capabilities")
        hdr.append(refresh_btn)
        outer.append(hdr)

        search_entry = Gtk.SearchEntry()
        search_entry.set_placeholder_text("Filter tools by name or description…")
        outer.append(search_entry)

        scroller = Gtk.ScrolledWindow()
        scroller.set_vexpand(True)
        page = Adw.PreferencesPage()
        scroller.set_child(page)
        outer.append(scroller)

        tools_grp = Adw.PreferencesGroup(title="Discovered Tools")
        page.add(tools_grp)
        tool_rows: List[Gtk.Widget] = []

        exec_grp = Adw.PreferencesGroup(title="Recent Executions")
        page.add(exec_grp)
        for ex in self.registry.get_recent_executions(srv.id, limit=10):
            er = Adw.ActionRow(
                title=f"{ex['tool']} ({ex['status']} · {ex['duration_ms']} ms)",
                subtitle=ex.get("error") or ex.get("summary") or "Completed",
            )
            exec_grp.add(er)

        def _populate_tools(filter_q: str = "") -> None:
            for r in tool_rows:
                tools_grp.remove(r)
            tool_rows.clear()
            q = filter_q.strip().lower()
            cur_rt = self.registry.get_runtime(srv.id)
            for t in cur_rt.tools:
                tname = str(t.get("name", ""))
                tdesc = str(t.get("description", ""))
                if q and q not in tname.lower() and q not in tdesc.lower():
                    continue
                row = Adw.ActionRow(title=tname, subtitle=tdesc or "No description")
                sw = Gtk.Switch()
                sw.set_valign(Gtk.Align.CENTER)
                sw.set_active(srv.tool_enabled.get(tname, True))
                def _on_t(_s, state, tn=tname):
                    srv.tool_enabled[tn] = bool(state)
                    self.registry.upsert_server(srv)
                    return False
                sw.connect("state-set", _on_t)
                row.add_suffix(sw)
                tools_grp.add(row)
                tool_rows.append(row)
            if not tool_rows:
                empty = Adw.ActionRow(title="No tools discovered yet", subtitle="Click 'Refresh Capabilities' to run an MCP handshake")
                tools_grp.add(empty)
                tool_rows.append(empty)

        search_entry.connect("search-changed", lambda e: _populate_tools(e.get_text()))
        _populate_tools()

        def _on_refresh(_b: Gtk.Button) -> None:
            info_lbl.set_text(f"Probing {srv.name}…")
            def _done(data: Dict[str, Any]) -> None:
                cur_rt = self.registry.get_runtime(srv.id)
                cur_rt.status = data.get("status", "failed")
                cur_rt.server_version = data.get("server_version", "")
                cur_rt.tools = data.get("tools", [])
                cur_rt.resources = data.get("resources", [])
                cur_rt.prompts = data.get("prompts", [])
                cur_rt.latency_ms = float(data.get("latency_ms", 0.0))
                cur_rt.last_error = data.get("last_error", "")
                info_lbl.set_text(
                    f"{srv.name} ({srv.transport}) · {STATUS_LABELS.get(cur_rt.status, cur_rt.status)} · {cur_rt.server_version or 'MCP'} · {len(cur_rt.tools)} tool(s)"
                )
                _populate_tools(search_entry.get_text())
                self.refresh()
            self._run_handshake_probe_async(srv, _done)

        refresh_btn.connect("clicked", _on_refresh)
        win.set_child(outer)
        win.present()

    # -------------------------------------------------------------------------
    # Import / Export mcpServers JSON Dialogs
    # -------------------------------------------------------------------------

    def _open_import_dialog(self) -> None:
        win = Gtk.Window(title="Import mcpServers JSON")
        win.set_default_size(520, 420)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(12); box.set_margin_bottom(12); box.set_margin_start(12); box.set_margin_end(12)

        tv = Gtk.TextView()
        tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        tv.get_buffer().set_text('{\n  "mcpServers": {\n    \n  }\n}')
        sc = Gtk.ScrolledWindow(vexpand=True)
        sc.set_child(tv)
        box.append(sc)

        msg_lbl = Gtk.Label(label="")
        box.append(msg_lbl)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        imp_btn = Gtk.Button(label="Validate & Import")
        imp_btn.add_css_class("suggested-action")
        def _do(_b):
            buf = tv.get_buffer()
            s, e = buf.get_bounds()
            ok, msg, _ = self.registry.import_mcp_servers_json(buf.get_text(s, e, False), apply=True)
            msg_lbl.set_text(msg)
            if ok:
                self.refresh()
                win.close()
        imp_btn.connect("clicked", _do)
        btn_row.append(imp_btn)
        box.append(btn_row)
        win.set_child(box)
        win.present()

    def _open_export_dialog(self) -> None:
        win = Gtk.Window(title="Export mcpServers JSON (credentials redacted)")
        win.set_default_size(520, 420)
        tv = Gtk.TextView(editable=False)
        tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        tv.get_buffer().set_text(self.registry.export_mcp_servers_json(include_secrets=False))
        sc = Gtk.ScrolledWindow(vexpand=True)
        sc.set_child(tv)
        win.set_child(sc)
        win.present()
