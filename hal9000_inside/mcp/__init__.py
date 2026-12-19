"""MCP package init (lazy exports so registry.py stays stdlib-only for GTK GUI)."""

from .registry import (
    McpConnectionStatus,
    McpPermissionPolicy,
    McpServerConfig,
    McpServerRegistry,
    McpTransport,
)

__all__ = [
    "mcp_server",
    "run_stdio",
    "PuppeteerBrowser",
    "MCPClientManager",
    "McpConnectionStatus",
    "McpPermissionPolicy",
    "McpServerConfig",
    "McpServerRegistry",
    "McpTransport",
]


def __getattr__(name: str):
    if name in ("mcp_server", "run_stdio"):
        from . import server
        return getattr(server, name)
    if name == "PuppeteerBrowser":
        from .puppeteer_browser import PuppeteerBrowser
        return PuppeteerBrowser
    if name == "MCPClientManager":
        from .client_manager import MCPClientManager
        return MCPClientManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
