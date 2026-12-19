# HAL 9000 Inside — MCP Server Integration & Management

HAL 9000 includes native Model Context Protocol (MCP) client capabilities powered by the official Python `mcp` SDK (zero Node.js runtime dependency) and a dedicated **Settings → MCP Servers** management interface.

## Supported Transports

| Transport | Usage | Snap Confinement Notes |
|---|---|---|
| `streamable_http` | Remote MCP endpoints over HTTPS/HTTP (e.g. Cognition MCP on Tailscale) | Works directly inside strict snap via `network` plug |
| `sse` | Legacy SSE remote MCP endpoints | Works directly inside strict snap via `network` plug |
| `stdio` | Local MCP executables spawned directly (never via shell) | Strict snaps cannot execute arbitrary host binaries; run external HTTP MCP endpoints or host-installed HAL for local host tools |

## Security & Permission Policies

- **Default restricted permissions:** Newly added or imported servers default to `read_only`.
- **Per-server & per-tool policies:** `disabled`, `read_only`, `ask`, `authorized`.
- **Side-effect classification:** Destructive, mutating, financial, and external-communication tools require explicit confirmation unless explicitly authorised — server-provided `readOnlyHint` annotations are never trusted as security guarantees.
- **Autonomous / Sleep safety:** Side-effecting tools are denied during autonomous background tasks by default.
- **Credential protection:** Tokens and secret headers are masked in UI, diagnostics, and logs, stored in `~/.hal9000-inside/mcp_servers.json` (`0600`), and redacted by default on JSON export.
- **No shell execution:** `stdio` servers are launched directly with validated executable/arguments and a restricted environment allowlist (`PATH`, `HOME`, `LANG`, `XDG_*`).
- **Untrusted data wrapping:** Tool responses are secret-redacted, length-bounded, and wrapped in `[UNTRUSTED_MCP_DATA ...]` markers.

## Configuration & Import/Export

Open **Settings → MCP Servers** to:
- Click **`+ Add MCP Server`** to configure a server and run **Test Connection** (real MCP `initialize` handshake & capability discovery without executing any tools).
- Click **Inspect** on any server to view negotiated version/capabilities, search & toggle individual tools, and inspect recent executions.
- Click **Import JSON** / **Export JSON** to exchange standard `mcpServers` JSON configurations (credentials stripped on export).
