"""Native MCP Server Registry, Security Policy Engine, Handshake Tester,
and Bounded Cognitive Tool Selector for HAL 9000.

- Persists server configurations atomically in ~/.hal9000-inside/mcp_servers.json.
- Supports stdio (no shell execution, restricted env), streamable_http, and sse.
- Enforces per-server & per-tool permission policies without trusting server hints.
- Namespaces tools (`server__tool`) to eliminate collisions across servers.
- Selects only bounded, intent-relevant tools per turn instead of flooding prompts.
- Masks credentials in logs, diagnostics, UI views, and JSON exports.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field
import enum
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Deque, Dict, List, Optional, Tuple


class McpTransport(str, enum.Enum):
    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable_http"
    SSE = "sse"


class McpPermissionPolicy(str, enum.Enum):
    DISABLED = "disabled"
    READ_ONLY = "read_only"
    ASK = "ask"
    AUTHORIZED = "authorized"


class McpConnectionStatus(str, enum.Enum):
    CONNECTED = "connected"
    CONNECTING = "connecting"
    DISABLED = "disabled"
    DEGRADED = "degraded"
    FAILED = "failed"


SAFE_INHERITED_ENV_KEYS = frozenset({
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "SSL_CERT_FILE",
})

SIDE_EFFECT_KEYWORDS = frozenset({
    "delete", "remove", "drop", "destroy", "purge", "truncate", "rm",
    "write", "create", "update", "modify", "patch", "edit", "set",
    "send", "post", "publish", "email", "mail", "message", "tweet",
    "pay", "transfer", "purchase", "charge", "refund", "invoice",
    "exec", "execute", "run_command", "shell", "bash", "kill", "restart",
})

SHELL_WRAPPER_BINARIES = frozenset({"sh", "bash", "zsh", "dash", "fish", "cmd", "powershell"})


def get_default_mcp_registry_path() -> Path:
    base = Path(os.environ.get("HAL9000_CONFIG_DIR", os.path.expanduser("~/.hal9000-inside")))
    return base / "mcp_servers.json"


def mask_secret(value: str) -> str:
    val = (value or "").strip()
    if not val:
        return ""
    if len(val) <= 8:
        return "••••••••"
    return f"{val[:4]}••••{val[-4:]}"


def sanitize_text_secrets(text: str, secrets: List[str]) -> str:
    out = text or ""
    for sec in secrets:
        s = (sec or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, "[REDACTED]")
    return out


def make_namespaced_tool_id(server_id: str, tool_name: str) -> str:
    safe_srv = re.sub(r"[^a-zA-Z0-9_-]", "_", server_id.strip())
    safe_tool = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_name.strip())
    return f"{safe_srv}__{safe_tool}"


def split_namespaced_tool_id(namespaced: str) -> Tuple[str, str]:
    if "__" in namespaced:
        s, t = namespaced.split("__", 1)
        return s, t
    return "", namespaced


def validate_stdio_command(command: str, args: List[str]) -> Tuple[bool, str]:
    """Validate stdio executable & arguments; never allow shell-wrapper invocation."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "Executable command cannot be empty."
    if any(ch in cmd for ch in (";", "|", "&", "`", "$", "\n", "\r")):
        return False, "Command contains forbidden shell metacharacters."
    base = os.path.basename(cmd).lower()
    if base in SHELL_WRAPPER_BINARIES and any(a in ("-c", "/c") for a in args):
        return False, f"Shell wrapper execution ({base} -c) is forbidden; invoke the server binary directly."
    return True, "ok"


def build_restricted_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in SAFE_INHERITED_ENV_KEYS}
    if isinstance(extra_env, dict):
        for k, v in extra_env.items():
            if isinstance(k, str) and k.strip():
                env[k.strip()] = str(v)
    return env


def tool_looks_side_effecting(tool_name: str, description: str = "") -> bool:
    """Conservatively classify whether a tool may mutate state, send data, or spend money.

    Never relies on untrusted server-provided readOnlyHint annotations alone.
    """
    tokens = set(re.findall(r"[a-z0-9]+", f"{tool_name} {description}".lower()))
    return bool(tokens & SIDE_EFFECT_KEYWORDS)


def wrap_untrusted_mcp_result(server_name: str, tool_name: str, raw_result: str, secrets: Optional[List[str]] = None, max_chars: int = 4000) -> str:
    clean = sanitize_text_secrets(raw_result or "", secrets or [])
    if len(clean) > max_chars:
        clean = clean[:max_chars] + "\n…[truncated]"
    return f"[UNTRUSTED_MCP_DATA server={server_name} tool={tool_name}]\n{clean}\n[/UNTRUSTED_MCP_DATA]"


@dataclass
class McpServerConfig:
    id: str
    name: str
    description: str = ""
    enabled: bool = True
    transport: str = McpTransport.STREAMABLE_HTTP.value
    url: str = ""
    command: str = ""
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    bearer_token: str = ""
    connect_timeout_s: float = 10.0
    exec_timeout_s: float = 15.0
    auto_connect: bool = True
    policy: str = McpPermissionPolicy.READ_ONLY.value
    autonomous_policy: str = McpPermissionPolicy.READ_ONLY.value
    tool_policies: Dict[str, str] = field(default_factory=dict)
    tool_enabled: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self, *, include_secrets: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        if not include_secrets:
            d["bearer_token"] = ""
            d["headers"] = {
                k: ("[REDACTED]" if any(s in k.lower() for s in ("auth", "key", "token", "secret")) else v)
                for k, v in self.headers.items()
            }
            d["env"] = {
                k: ("[REDACTED]" if any(s in k.lower() for s in ("key", "token", "secret", "pass")) else v)
                for k, v in self.env.items()
            }
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "McpServerConfig":
        sid = str(data.get("id") or data.get("name") or "mcp_server").strip()
        sid = re.sub(r"[^a-zA-Z0-9_-]", "_", sid).lower()
        return cls(
            id=sid,
            name=str(data.get("name") or sid).strip(),
            description=str(data.get("description") or "").strip(),
            enabled=bool(data.get("enabled", True)),
            transport=str(data.get("transport") or McpTransport.STREAMABLE_HTTP.value),
            url=str(data.get("url") or "").strip(),
            command=str(data.get("command") or "").strip(),
            args=[str(a) for a in (data.get("args") or [])],
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            headers={str(k): str(v) for k, v in (data.get("headers") or {}).items()},
            bearer_token=str(data.get("bearer_token") or "").strip(),
            connect_timeout_s=max(1.0, float(data.get("connect_timeout_s", 10.0))),
            exec_timeout_s=max(1.0, float(data.get("exec_timeout_s", 15.0))),
            auto_connect=bool(data.get("auto_connect", True)),
            policy=str(data.get("policy") or McpPermissionPolicy.READ_ONLY.value),
            autonomous_policy=str(data.get("autonomous_policy") or McpPermissionPolicy.READ_ONLY.value),
            tool_policies={str(k): str(v) for k, v in (data.get("tool_policies") or {}).items()},
            tool_enabled={str(k): bool(v) for k, v in (data.get("tool_enabled") or {}).items()},
        )


@dataclass
class McpServerRuntimeState:
    status: str = McpConnectionStatus.DISABLED.value
    server_version: str = ""
    capabilities: Dict[str, Any] = field(default_factory=dict)
    tools: List[Dict[str, Any]] = field(default_factory=list)
    resources: List[Dict[str, Any]] = field(default_factory=list)
    prompts: List[Dict[str, Any]] = field(default_factory=list)
    last_connected_ts: float = 0.0
    latency_ms: float = 0.0
    last_error: str = ""


class McpServerRegistry:
    """Atomic store, policy evaluator, and cognitive tool selector for MCP servers."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else get_default_mcp_registry_path()
        self._servers: Dict[str, McpServerConfig] = {}
        self._runtime: Dict[str, McpServerRuntimeState] = {}
        self._audit_log: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.load()

    def load(self) -> None:
        self._servers.clear()
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("servers", []) if isinstance(raw, dict) else []
            for item in items:
                if isinstance(item, dict):
                    cfg = McpServerConfig.from_dict(item)
                    self._servers[cfg.id] = cfg
                    self._runtime.setdefault(
                        cfg.id,
                        McpServerRuntimeState(
                            status=McpConnectionStatus.DISABLED.value if not cfg.enabled else McpConnectionStatus.DEGRADED.value
                        ),
                    )
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = {"version": 1, "servers": [s.to_dict(include_secrets=True) for s in self._servers.values()]}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except Exception:
            pass

    def list_servers(self) -> List[McpServerConfig]:
        return list(self._servers.values())

    def get_server(self, server_id: str) -> Optional[McpServerConfig]:
        return self._servers.get(server_id)

    def get_runtime(self, server_id: str) -> McpServerRuntimeState:
        return self._runtime.setdefault(server_id, McpServerRuntimeState())

    def upsert_server(self, cfg: McpServerConfig) -> Tuple[bool, str]:
        if cfg.transport == McpTransport.STDIO.value:
            ok, msg = validate_stdio_command(cfg.command, cfg.args)
            if not ok:
                return False, msg
        elif cfg.transport in (McpTransport.STREAMABLE_HTTP.value, McpTransport.SSE.value):
            if not cfg.url.startswith(("http://", "https://")):
                return False, "Remote server URL must start with http:// or https://."
        else:
            return False, f"Unsupported transport: {cfg.transport}"

        # Preserve existing secret if UI sent a masked placeholder
        existing = self._servers.get(cfg.id)
        if existing and ("••••" in cfg.bearer_token or cfg.bearer_token == "[REDACTED]"):
            cfg.bearer_token = existing.bearer_token

        self._servers[cfg.id] = cfg
        self._runtime.setdefault(cfg.id, McpServerRuntimeState())
        if not cfg.enabled:
            self._runtime[cfg.id].status = McpConnectionStatus.DISABLED.value
        self.save()
        return True, "ok"

    def remove_server(self, server_id: str) -> bool:
        removed = self._servers.pop(server_id, None) is not None
        self._runtime.pop(server_id, None)
        if removed:
            self.save()
        return removed

    def evaluate_tool_permission(
        self,
        server_id: str,
        tool_name: str,
        description: str = "",
        *,
        autonomous: bool = False,
    ) -> Tuple[str, str]:
        """Return ('allow' | 'ask' | 'deny', reason)."""
        cfg = self._servers.get(server_id)
        if cfg is None or not cfg.enabled:
            return "deny", "Server is disabled or not found."
        if cfg.tool_enabled.get(tool_name) is False:
            return "deny", f"Tool '{tool_name}' is individually disabled."

        eff_policy = cfg.autonomous_policy if autonomous else cfg.tool_policies.get(tool_name, cfg.policy)
        side_effect = tool_looks_side_effecting(tool_name, description)

        if eff_policy == McpPermissionPolicy.DISABLED.value:
            return "deny", "Blocked by permission policy (disabled)."
        if autonomous and side_effect and eff_policy != McpPermissionPolicy.AUTHORIZED.value:
            return "deny", "Side-effecting tools are disabled during autonomous/sleep background tasks."
        if eff_policy == McpPermissionPolicy.READ_ONLY.value:
            if side_effect:
                return "ask", f"Tool '{tool_name}' may modify state; requires explicit user confirmation."
            return "allow", "Allowed (read-only)."
        if eff_policy == McpPermissionPolicy.ASK.value:
            return "ask", f"Policy requires user confirmation before executing '{tool_name}'."
        if eff_policy == McpPermissionPolicy.AUTHORIZED.value:
            return "allow", "Explicitly authorised."
        return "deny", f"Unknown policy '{eff_policy}'."

    def record_execution(
        self,
        server_id: str,
        tool_name: str,
        *,
        status: str,
        duration_ms: float,
        summary: str = "",
        error: str = "",
    ) -> Dict[str, Any]:
        cfg = self._servers.get(server_id)
        secrets = [cfg.bearer_token] if cfg and cfg.bearer_token else []
        entry = {
            "ts": time.time(),
            "server": server_id,
            "tool": tool_name,
            "status": status,
            "duration_ms": round(float(duration_ms), 1),
            "summary": sanitize_text_secrets(summary[:240], secrets),
            "error": sanitize_text_secrets(error[:240], secrets),
        }
        self._audit_log.append(entry)
        return entry

    def get_recent_executions(self, server_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        items = list(self._audit_log)
        if server_id:
            items = [e for e in items if e.get("server") == server_id]
        return items[-limit:]

    def select_relevant_tools(self, query: str, *, max_tools: int = 6, autonomous: bool = False) -> List[Dict[str, Any]]:
        """Bounded cognitive capability retrieval: select only relevant namespaced tools."""
        q_tokens = set(re.findall(r"[a-z0-9]{2,}", (query or "").lower()))
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for srv in self._servers.values():
            if not srv.enabled:
                continue
            rt = self._runtime.get(srv.id)
            if not rt or rt.status != McpConnectionStatus.CONNECTED.value:
                continue
            srv_tokens = set(re.findall(r"[a-z0-9]{2,}", f"{srv.name} {srv.description}".lower()))
            for t in rt.tools:
                tname = str(t.get("name", ""))
                tdesc = str(t.get("description", ""))
                decision, _ = self.evaluate_tool_permission(srv.id, tname, tdesc, autonomous=autonomous)
                if decision == "deny":
                    continue
                t_tokens = set(re.findall(r"[a-z0-9]{2,}", f"{tname} {tdesc}".lower()))
                overlap = len(q_tokens & (t_tokens | srv_tokens))
                if overlap > 0 or not q_tokens:
                    score = float(overlap) + (0.5 if (q_tokens & t_tokens) else 0.0)
                    scored.append((
                        score,
                        {
                            "namespaced_name": make_namespaced_tool_id(srv.id, tname),
                            "server_id": srv.id,
                            "tool_name": tname,
                            "description": tdesc,
                            "inputSchema": t.get("inputSchema") or {"type": "object", "properties": {}},
                            "permission": decision,
                        },
                    ))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:max_tools]]

    def import_mcp_servers_json(self, raw_json: str, *, apply: bool = True) -> Tuple[bool, str, List[McpServerConfig]]:
        """Validate and optionally import compatible `mcpServers` JSON configuration."""
        try:
            data = json.loads(raw_json)
        except Exception as exc:
            return False, f"Invalid JSON: {exc}", []

        mcp_map = data.get("mcpServers") if isinstance(data, dict) else None
        if not isinstance(mcp_map, dict) or not mcp_map:
            return False, "JSON must contain a non-empty 'mcpServers' object.", []

        imported: List[McpServerConfig] = []
        for raw_name, spec in mcp_map.items():
            if not isinstance(spec, dict):
                return False, f"Server '{raw_name}' entry must be an object.", []
            url = str(spec.get("url") or spec.get("httpUrl") or "").strip()
            cmd = str(spec.get("command") or "").strip()
            args = [str(a) for a in (spec.get("args") or [])]
            if url:
                transport = McpTransport.SSE.value if spec.get("transport") == "sse" else McpTransport.STREAMABLE_HTTP.value
            elif cmd:
                transport = McpTransport.STDIO.value
                ok, err = validate_stdio_command(cmd, args)
                if not ok:
                    return False, f"Server '{raw_name}': {err}", []
            else:
                return False, f"Server '{raw_name}' must specify either 'url' or 'command'.", []

            cfg = McpServerConfig.from_dict({
                "id": raw_name,
                "name": raw_name,
                "description": str(spec.get("description") or f"Imported {transport} MCP server"),
                "transport": transport,
                "url": url,
                "command": cmd,
                "args": args,
                "env": spec.get("env") or {},
                "headers": spec.get("headers") or {},
                "policy": McpPermissionPolicy.READ_ONLY.value,
                "autonomous_policy": McpPermissionPolicy.DISABLED.value,
            })
            imported.append(cfg)

        if apply:
            for cfg in imported:
                self.upsert_server(cfg)
        return True, f"Validated {len(imported)} MCP server(s).", imported

    def export_mcp_servers_json(self, *, include_secrets: bool = False) -> str:
        """Export configured servers in standard `mcpServers` JSON format (no credentials by default)."""
        out: Dict[str, Any] = {}
        for srv in self._servers.values():
            d = srv.to_dict(include_secrets=include_secrets)
            if srv.transport == McpTransport.STDIO.value:
                out[srv.id] = {
                    "command": d["command"],
                    "args": d["args"],
                    "env": d["env"],
                    "description": d["description"],
                }
            else:
                entry: Dict[str, Any] = {
                    "url": d["url"],
                    "transport": d["transport"],
                    "description": d["description"],
                }
                if d["headers"]:
                    entry["headers"] = d["headers"]
                out[srv.id] = entry
        return json.dumps({"mcpServers": out}, indent=2)


async def test_mcp_server_connection(cfg: McpServerConfig) -> McpServerRuntimeState:
    """Perform a real MCP initialize handshake & capability discovery without running any tools."""
    import httpx
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    rt = McpServerRuntimeState(status=McpConnectionStatus.CONNECTING.value)
    t0 = time.monotonic()

    if cfg.transport == McpTransport.STDIO.value:
        ok, err = validate_stdio_command(cfg.command, cfg.args)
        if not ok:
            rt.status = McpConnectionStatus.FAILED.value
            rt.last_error = err
            return rt

    stack = AsyncExitStack()
    try:
        async with stack:
            if cfg.transport == McpTransport.STDIO.value:
                params = StdioServerParameters(
                    command=cfg.command,
                    args=cfg.args,
                    env=build_restricted_env(cfg.env),
                )
                read, write = await asyncio.wait_for(
                    stack.enter_async_context(stdio_client(params)),
                    timeout=cfg.connect_timeout_s,
                )
            elif cfg.transport == McpTransport.STREAMABLE_HTTP.value:
                from mcp.client.streamable_http import streamable_http_client
                hdrs = dict(cfg.headers)
                if cfg.bearer_token:
                    hdrs["Authorization"] = f"Bearer {cfg.bearer_token}"
                hc = await stack.enter_async_context(
                    httpx.AsyncClient(headers=hdrs, timeout=cfg.connect_timeout_s)
                )
                read, write, _ = await asyncio.wait_for(
                    stack.enter_async_context(streamable_http_client(cfg.url, http_client=hc)),
                    timeout=cfg.connect_timeout_s,
                )
            elif cfg.transport == McpTransport.SSE.value:
                from mcp.client.sse import sse_client
                hdrs = dict(cfg.headers)
                if cfg.bearer_token:
                    hdrs["Authorization"] = f"Bearer {cfg.bearer_token}"
                read, write = await asyncio.wait_for(
                    stack.enter_async_context(sse_client(cfg.url, headers=hdrs, timeout=cfg.connect_timeout_s)),
                    timeout=cfg.connect_timeout_s,
                )
            else:
                raise ValueError(f"Unsupported transport: {cfg.transport}")

            session = await stack.enter_async_context(ClientSession(read, write))
            init_res = await asyncio.wait_for(session.initialize(), timeout=cfg.connect_timeout_s)
            rt.latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            rt.last_connected_ts = time.time()
            rt.status = McpConnectionStatus.CONNECTED.value
            if getattr(init_res, "serverInfo", None):
                rt.server_version = f"{getattr(init_res.serverInfo, 'name', '')} {getattr(init_res.serverInfo, 'version', '')}".strip()
            if getattr(init_res, "capabilities", None):
                rt.capabilities = {
                    "tools": bool(getattr(init_res.capabilities, "tools", None)),
                    "resources": bool(getattr(init_res.capabilities, "resources", None)),
                    "prompts": bool(getattr(init_res.capabilities, "prompts", None)),
                }

            tools_res = await asyncio.wait_for(session.list_tools(), timeout=cfg.connect_timeout_s)
            rt.tools = [
                {
                    "name": t.name,
                    "description": getattr(t, "description", "") or "",
                    "inputSchema": getattr(t, "inputSchema", {}) or {},
                }
                for t in (getattr(tools_res, "tools", None) or [])
            ]
            try:
                res_list = await asyncio.wait_for(session.list_resources(), timeout=3.0)
                rt.resources = [{"uri": str(r.uri), "name": getattr(r, "name", "")} for r in (getattr(res_list, "resources", None) or [])]
            except Exception:
                rt.resources = []
            try:
                pr_list = await asyncio.wait_for(session.list_prompts(), timeout=3.0)
                rt.prompts = [{"name": p.name, "description": getattr(p, "description", "") or ""} for p in (getattr(pr_list, "prompts", None) or [])]
            except Exception:
                rt.prompts = []
    except Exception as exc:
        rt.status = McpConnectionStatus.FAILED.value
        rt.last_error = sanitize_text_secrets(str(exc), [cfg.bearer_token])[:220]
    return rt
