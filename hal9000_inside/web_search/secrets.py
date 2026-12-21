"""Secure credential lookup and persistence for Web Search providers.

API keys are never logged, never echoed in full, and never written to plain config.toml.
Lookup order for Tavily:
  1. Process environment variable (`TAVILY_API_KEY`)
  2. Owner-only secrets store (`~/.hal9000-inside/secrets.json`, mode 0600)
  3. Shell startup file (`~/.bashrc`, for GUI-launched sessions)
  4. Tavily CLI config (`~/.tavily/config.json`)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Optional

SECRETS_PATH = Path(os.path.expanduser("~/.hal9000-inside/secrets.json"))
TAVILY_CLI_CONFIG_PATH = Path(os.path.expanduser("~/.tavily/config.json"))

_ENV_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<val>.+?)\s*$"
)


def _lookup_bashrc_var(var_name: str, bashrc_path: Optional[Path] = None) -> str:
    path = bashrc_path or Path(os.path.expanduser("~/.bashrc"))
    if not path.is_file():
        return ""
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            m = _ENV_ASSIGN_RE.match(line)
            if not m or m.group("key") != var_name:
                continue
            val = m.group("val").strip()
            # Strip trailing inline comment when unquoted
            if not (val.startswith('"') or val.startswith("'")):
                val = val.split("#", 1)[0].strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            return val.strip()
    except Exception:
        return ""
    return ""


def load_secrets_file(path: Optional[Path] = None) -> Dict[str, str]:
    target = path or SECRETS_PATH
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v).strip() for k, v in data.items() if isinstance(v, str) and v.strip()}
    except Exception:
        return {}
    return {}


def save_provider_api_key(provider_name: str, api_key: str, path: Optional[Path] = None) -> None:
    """Persist or clear a provider API key in owner-only secrets.json (mode 0600)."""
    target = path or SECRETS_PATH
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    secrets = load_secrets_file(target)
    key_name = f"{provider_name.strip().lower()}_api_key"
    clean = (api_key or "").strip()
    if clean:
        secrets[key_name] = clean
    else:
        secrets.pop(key_name, None)

    tmp = target.with_suffix(".json.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(secrets, f, indent=2)
            f.write("\n")
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(target))


def load_tavily_api_key(
    *,
    secrets_path: Optional[Path] = None,
    bashrc_path: Optional[Path] = None,
    tavily_cli_path: Optional[Path] = None,
) -> str:
    """Resolve Tavily API key without ever logging it."""
    env_val = os.environ.get("TAVILY_API_KEY", "").strip()
    if env_val:
        return env_val

    secrets = load_secrets_file(secrets_path)
    if secrets.get("tavily_api_key"):
        return secrets["tavily_api_key"]

    bashrc_val = _lookup_bashrc_var("TAVILY_API_KEY", bashrc_path=bashrc_path)
    if bashrc_val:
        return bashrc_val

    cli_path = tavily_cli_path or TAVILY_CLI_CONFIG_PATH
    if cli_path.is_file():
        try:
            data = json.loads(cli_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for field_name in ("api_key", "apiKey", "tavily_api_key"):
                    val = str(data.get(field_name) or "").strip()
                    if val:
                        return val
        except Exception:
            pass
    return ""


def load_searxng_url(configured_url: Optional[str] = None, *, bashrc_path: Optional[Path] = None) -> str:
    """Resolve SearXNG base URL from env, config, bashrc, or localhost:8080 default."""
    env_val = os.environ.get("SEARXNG_URL", "").strip()
    if env_val:
        return env_val.rstrip("/")
    if configured_url and configured_url.strip():
        return configured_url.strip().rstrip("/")
    bashrc_val = _lookup_bashrc_var("SEARXNG_URL", bashrc_path=bashrc_path)
    if bashrc_val:
        return bashrc_val.rstrip("/")
    return "http://localhost:8080"


def redact_key(api_key: str) -> str:
    clean = (api_key or "").strip()
    if not clean:
        return ""
    if len(clean) <= 10:
        return "***"
    return f"{clean[:6]}...{clean[-4:]}"
