"""MCP Client Manager for HAL 9000.

Connects to configured MCP servers (from ~/.gemini/config/mcp_config.json,
environment variables, or custom paths), or defaults to an embedded
free-search-mcp stdio subprocess server.

Discovers actual tool schemas dynamically, formats tools for OpenAI function calling,
and provides robust tool execution with timeouts, output bounding, restart, and clean shutdown.
"""

import asyncio
from contextlib import AsyncExitStack
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
try:
    from mcp.client.streamable_http import streamable_http_client as _streamable_http_client
    _STREAMABLE_HTTP_USES_CLIENT = True
except Exception:  # pragma: no cover
    try:
        from mcp.client.streamable_http import streamablehttp_client as _streamable_http_client  # type: ignore[no-redef]
        _STREAMABLE_HTTP_USES_CLIENT = False
    except Exception:
        _streamable_http_client = None  # type: ignore[assignment]
        _STREAMABLE_HTTP_USES_CLIENT = False

logger = logging.getLogger(__name__)

DEFAULT_MCP_CONFIG_PATHS = [
    os.path.expanduser("~/.gemini/config/mcp_config.json"),
    os.path.expanduser("~/.config/hal9000/mcp_config.json"),
]

DEFAULT_TOOL_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESULT_CHARS = 4000


class MCPClientManager:
    """Manages connections to MCP servers (including managed free-search-mcp) and exposes tools."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        enable_search_mcp: bool = True,
        call_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    ):
        self.config_path = config_path or self._find_config_path()
        self.enable_search_mcp = enable_search_mcp
        self.call_timeout = call_timeout
        self.max_result_chars = max_result_chars

        self._exit_stack = AsyncExitStack()
        self._server_params: Dict[str, Any] = {}
        self._sessions: Dict[str, ClientSession] = {}
        # tool_name -> (server_name, tool_def)
        self._tools_map: Dict[str, Tuple[str, Any]] = {}
        # (server_name, prompt_name) -> prompt_def
        self._prompts_map: Dict[Tuple[str, str], Any] = {}
        self._secret_tokens: List[str] = []
        self._initialized = False

    def _find_config_path(self) -> Optional[str]:
        for p in DEFAULT_MCP_CONFIG_PATHS:
            if os.path.isfile(p):
                return p
        return None

    def _build_search_mcp_params(self) -> StdioServerParameters:
        """Construct StdioServerParameters for local free-search-mcp subprocess.
        
        Configured to run without Chromium:
        - Default engines: DuckDuckGo and Bing.
        - Mojeek disabled (requires JS browser challenge).
        - Fetch strategy: http only (no Playwright browser).
        - Cache directory configured to user cache or snap user data.
        """
        env = dict(os.environ)
        # Search engine waterfall: Bing -> DuckDuckGo -> Mojeek (all browserless HTTP)
        env["SEARCH_MCP_DEFAULT_ENGINES"] = json.dumps(["bing", "duckduckgo", "mojeek"])
        env["SEARCH_MCP_RESCUE_ENGINES"] = json.dumps(["duckduckgo", "mojeek"])
        env["SEARCH_MCP_RESERVE_ENGINES"] = json.dumps([])
        env["SEARCH_MCP_FRESH_ENGINES"] = json.dumps([])
        env["SEARCH_MCP_FETCH_STRATEGY"] = "http"
        # Silence third-party search and parser loggers to prevent terminal clutter
        env["SEARCH_MCP_LOG_LEVEL"] = "ERROR"
        env["PYTHONWARNINGS"] = "ignore"

        cache_base = os.environ.get("SNAP_USER_DATA", os.path.expanduser("~"))
        env["SEARCH_MCP_CACHE_DIR"] = os.path.join(cache_base, ".cache", "search-mcp")

        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "search_mcp"],
            env=env,
        )

    def load_server_configs(self) -> Dict[str, Dict[str, Any]]:
        """Load configured MCP servers from JSON file."""
        if not self.config_path or not os.path.isfile(self.config_path):
            logger.debug(f"No MCP config file found at {self.config_path}")
            return {}

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("mcpServers", {})
        except Exception as e:
            logger.warning(f"Error parsing MCP config file {self.config_path}: {e}")
            return {}

    @staticmethod
    def _lookup_env_var(var_name: str) -> Optional[str]:
        """Look up an env var from process environment, falling back to `~/.bashrc` for GUI-launched sessions."""
        val = os.environ.get(var_name, "").strip()
        if val:
            return val
        import re as _re
        bashrc = os.path.expanduser("~/.bashrc")
        if os.path.isfile(bashrc):
            try:
                pattern = _re.compile(
                    rf"^\s*(?:export\s+)?{_re.escape(var_name)}\s*=\s*(.+?)\s*$"
                )
                with open(bashrc, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lstrip().startswith("#"):
                            continue
                        m = pattern.match(line)
                        if m:
                            raw = m.group(1).strip()
                            if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
                                raw = raw[1:-1]
                            if raw and not raw.startswith("$"):
                                return raw.strip()
            except Exception:
                pass
        return None

    @staticmethod
    def _resolve_http_headers(srv_conf: Dict[str, Any]) -> Tuple[Dict[str, str], Optional[str]]:
        """Resolve HTTP MCP headers and bearer token from config + environment without logging secrets.

        Returns `(headers, missing_env_var_name)`.
        """
        import re as _re
        headers: Dict[str, str] = {}
        raw_headers = srv_conf.get("headers")
        if isinstance(raw_headers, dict):
            for hk, hv in raw_headers.items():
                val_str = str(hv)
                missing_var: Optional[str] = None

                def _sub_env(m: Any) -> str:
                    nonlocal missing_var
                    var_name = m.group(1)
                    env_v = MCPClientManager._lookup_env_var(var_name)
                    if not env_v:
                        missing_var = var_name
                        return ""
                    return env_v

                resolved = _re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _sub_env, val_str)
                if missing_var:
                    return {}, missing_var
                headers[str(hk)] = resolved

        token_env = srv_conf.get("bearer_token_env_var")
        if token_env:
            tok = MCPClientManager._lookup_env_var(str(token_env))
            if not tok:
                return {}, str(token_env)
            headers["Authorization"] = f"Bearer {tok}"

        return headers, None

    def get_secret_tokens(self) -> List[str]:
        """Return loaded auth tokens so callers can register them for log/brain redaction."""
        return list(self._secret_tokens)

    def _register_session_tools_and_prompts(self, srv_name: str, tool_list: Any, prompt_list: Any = None) -> None:
        for tool in getattr(tool_list, "tools", []) or []:
            tool_key = tool.name
            if tool_key in self._tools_map and self._tools_map[tool_key][0] != srv_name:
                tool_key = f"{srv_name}_{tool.name}"
            self._tools_map[tool_key] = (srv_name, tool)
            logger.info(f"Discovered MCP tool: {tool_key} from [{srv_name}]")
        for pr in getattr(prompt_list, "prompts", []) or []:
            self._prompts_map[(srv_name, pr.name)] = pr
            logger.info(f"Discovered MCP prompt: {pr.name} from [{srv_name}]")

    async def _connect_http_server(
        self,
        srv_name: str,
        url: str,
        headers: Dict[str, str],
        connect_timeout: float = 8.0,
    ):
        """Connect to a Streamable HTTP MCP server (e.g. Cognition on Tailscale)."""
        if _streamable_http_client is None:
            raise RuntimeError("mcp.client.streamable_http is not available in this Python environment.")
        self._server_params[srv_name] = {"transport": "streamable_http", "url": url, "headers": dict(headers)}
        for hk, hv in headers.items():
            if hk.lower() in ("authorization", "x-api-key") and hv:
                tok = hv.split()[-1] if " " in hv else hv
                if len(tok) > 8 and tok not in self._secret_tokens:
                    self._secret_tokens.append(tok)

        srv_stack = AsyncExitStack()
        try:
            if _STREAMABLE_HTTP_USES_CLIENT:
                http_client = await srv_stack.enter_async_context(
                    httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(connect_timeout, read=300.0))
                )
                stream_cm = _streamable_http_client(url, http_client=http_client)
            else:
                stream_cm = _streamable_http_client(url, headers=headers)
            # Enter anyio context managers directly in the current task (never wrap enter_async_context in wait_for!)
            streams = await srv_stack.enter_async_context(stream_cm)
            read_stream, write_stream = streams[0], streams[1]
            session = await srv_stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
            tool_list = await asyncio.wait_for(session.list_tools(), timeout=connect_timeout)
            prompt_list = None
            try:
                prompt_list = await asyncio.wait_for(session.list_prompts(), timeout=connect_timeout)
            except Exception:
                pass
        except Exception:
            try:
                await srv_stack.aclose()
            except Exception:
                pass
            raise

        self._exit_stack.push_async_callback(srv_stack.pop_all().aclose)
        self._sessions[srv_name] = session
        self._register_session_tools_and_prompts(srv_name, tool_list, prompt_list)

    async def get_prompt_text(self, srv_name: str, prompt_name: str, arguments: Optional[Dict[str, str]] = None) -> Optional[str]:
        """Fetch an MCP prompt's rendered text from a connected server (e.g. Cognition skills)."""
        session = self._sessions.get(srv_name)
        if not session:
            return None
        try:
            res = await asyncio.wait_for(
                session.get_prompt(prompt_name, arguments=arguments or {}),
                timeout=self.call_timeout,
            )
            parts = []
            for msg in getattr(res, "messages", []) or []:
                content = getattr(msg, "content", None)
                if hasattr(content, "text"):
                    parts.append(content.text)
                elif content is not None:
                    parts.append(str(content))
            return "\n".join(parts).strip() or None
        except Exception as exc:
            logger.debug(f"Could not fetch MCP prompt '{prompt_name}' from [{srv_name}]: {exc}")
            return None

    async def _connect_server(self, srv_name: str, params: StdioServerParameters, connect_timeout: float = 5.0):
        """Connect to a single stdio MCP server given its StdioServerParameters with a bounded startup timeout."""
        self._server_params[srv_name] = params
        srv_stack = AsyncExitStack()
        try:
            read_stream, write_stream = await srv_stack.enter_async_context(stdio_client(params))
            session = await srv_stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
            tool_list = await asyncio.wait_for(session.list_tools(), timeout=connect_timeout)
        except Exception:
            try:
                await srv_stack.aclose()
            except Exception:
                pass
            raise

        self._exit_stack.push_async_callback(srv_stack.pop_all().aclose)
        self._sessions[srv_name] = session
        self._register_session_tools_and_prompts(srv_name, tool_list)

    async def connect_all(self):
        """Connect to all defined MCP servers (stdio and streamable HTTP) and discover their tools."""
        server_configs = self.load_server_configs()

        # Connect user-configured servers from JSON
        for srv_name, srv_conf in server_configs.items():
            # 1. Streamable HTTP MCP server (url / httpUrl)
            http_url = srv_conf.get("url") or srv_conf.get("httpUrl")
            if http_url:
                headers, missing_var = self._resolve_http_headers(srv_conf)
                if missing_var:
                    logger.warning(
                        f"Skipping HTTP MCP server [{srv_name}]: required environment variable '{missing_var}' is not set."
                    )
                    continue
                try:
                    await self._connect_http_server(srv_name, str(http_url), headers)
                except Exception as e:
                    logger.warning(f"Failed to connect to HTTP MCP server [{srv_name}]: {e}")
                continue

            # 2. Stdio MCP server
            command = srv_conf.get("command")
            if not command:
                continue

            args = srv_conf.get("args", [])
            # Avoid recursive self-spawning if hal9000-inside itself is registered in global MCP config
            cmd_str = " ".join([str(command), *(str(a) for a in args)]).lower()
            if srv_name == "hal9000" or ("hal9000-inside" in cmd_str and "mcp" in cmd_str):
                logger.debug(f"Skipping recursive self MCP server [{srv_name}]")
                continue

            env = dict(os.environ)
            if "env" in srv_conf and isinstance(srv_conf["env"], dict):
                env.update(srv_conf["env"])
            cwd = srv_conf.get("cwd")

            params = StdioServerParameters(command=command, args=args, env=env, cwd=cwd)
            try:
                await self._connect_server(srv_name, params)
            except Exception as e:
                logger.warning(f"Failed to connect to MCP server [{srv_name}]: {e}")

        # If search-mcp is enabled and not already provided by config, start managed search-mcp
        has_search_tool = any(
            t in self._tools_map for t in ("search", "fetch", "research", "cache_search")
        )
        if self.enable_search_mcp and not has_search_tool:
            try:
                search_params = self._build_search_mcp_params()
                await self._connect_server("search-mcp", search_params)
                logger.info("Started managed free-search-mcp stdio subprocess.")
            except Exception as e:
                logger.warning(f"Failed to start managed free-search-mcp: {e}")

        self._initialized = True

    async def restart_server(self, srv_name: str):
        """Restart a failed or timed-out MCP server session."""
        if srv_name not in self._server_params:
            raise ValueError(f"No stored parameters for MCP server '{srv_name}'")

        params = self._server_params[srv_name]
        logger.info(f"Restarting MCP server [{srv_name}]...")

        # Remove old session from active map
        self._sessions.pop(srv_name, None)
        # Re-connect
        if isinstance(params, dict) and params.get("transport") == "streamable_http":
            await self._connect_http_server(srv_name, params["url"], params.get("headers", {}))
        else:
            await self._connect_server(srv_name, params)
        logger.info(f"MCP server [{srv_name}] successfully restarted.")

    def get_openai_tools(self) -> List[Dict[str, Any]]:
        """Format discovered MCP tools as OpenAI-compatible function definitions."""
        openai_tools = []
        for name, (_, tool) in self._tools_map.items():
            parameters = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description or f"Tool {name}",
                    "parameters": parameters,
                }
            })
        return openai_tools

    async def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        timeout: Optional[float] = None,
        max_chars: Optional[int] = None,
    ) -> str:
        """Call an MCP tool with timeout, bounded response size, and automatic restart on crash.

        Pass ``max_chars=0`` when the caller parses structured JSON and summarizes it itself.
        """
        if name not in self._tools_map:
            raise KeyError(f"MCP tool '{name}' not found.")

        srv_name, original_tool = self._tools_map[name]
        session = self._sessions.get(srv_name)
        if not session:
            # Try restarting server
            await self.restart_server(srv_name)
            session = self._sessions.get(srv_name)
            if not session:
                raise RuntimeError(f"Session for MCP server '{srv_name}' is not active.")

        real_tool_name = original_tool.name
        call_timeout = timeout or self.call_timeout

        try:
            result = await asyncio.wait_for(
                session.call_tool(real_tool_name, arguments=arguments),
                timeout=call_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"MCP tool '{name}' timed out after {call_timeout}s on [{srv_name}]. Restarting server...")
            try:
                await self.restart_server(srv_name)
            except Exception as re:
                logger.debug(f"Restart after timeout failed: {re}")
            raise TimeoutError(f"Tool '{name}' execution timed out after {call_timeout}s.")
        except Exception as e:
            logger.warning(f"MCP tool '{name}' failed with error: {e}. Attempting server restart...")
            try:
                await self.restart_server(srv_name)
            except Exception as re:
                logger.debug(f"Restart after error failed: {re}")
            raise

        texts = []
        for content in result.content:
            if hasattr(content, "text"):
                texts.append(content.text)
            else:
                texts.append(str(content))
        combined = "\n".join(texts)

        # Enforce bounded result size (max_chars=0 disables truncation for structured JSON parsers)
        char_limit = self.max_result_chars if max_chars is None else max_chars
        if char_limit > 0 and len(combined) > char_limit:
            combined = combined[:char_limit] + f"\n... [Result truncated to {char_limit} characters]"
        return combined

    async def close(self):
        """Close all MCP sessions and shut down subprocesses cleanly."""
        try:
            await self._exit_stack.aclose()
        except Exception as e:
            logger.debug(f"Error closing MCP sessions: {e}")
        self._sessions.clear()
        self._tools_map.clear()
        self._server_params.clear()
        self._initialized = False
