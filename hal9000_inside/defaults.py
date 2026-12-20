"""Single typed source of truth for HAL 9000 Inside defaults, paths, and model capabilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Typed Default Constants
# ---------------------------------------------------------------------------

DEFAULT_LOCAL_BASE_URL: str = "http://localhost:8336/v1"
DEFAULT_LOCAL_MODEL: str = "gemma4-e4b"
DEFAULT_REMOTE_MODEL: str = "gemini-4-neon"
DEFAULT_REMOTE_FALLBACK_MODEL: str = "gemini-2.5-flash"

DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_PIPER_SAMPLE_RATE: int = 22050
DEFAULT_VAD_SILENCE_MS: int = 320
DEFAULT_VAD_MIN_SPEECH_MS: int = 150
DEFAULT_RETRIEVAL_DEADLINE_MS: float = 250.0
DEFAULT_TOP_K: int = 5
DEFAULT_CONTEXT_SUMMARY_MAX_TOKENS: int = 64
DEFAULT_REMOTE_MIN_CADENCE_SECONDS: float = 30.0

DEFAULT_VOCAL_LOCAL_ONLY_MAX_TOKENS: int = 96
DEFAULT_VOCAL_STREAM_MAX_TOKENS: int = 112
DEFAULT_SILENT_CHAT_MAX_TOKENS: int = 1024
DEFAULT_USER_NAME: str = ""


# ---------------------------------------------------------------------------
# Path Resolution (Snap-aware, XDG-aware, never cwd/developer-hardcoded)
# ---------------------------------------------------------------------------


def resolve_data_dir(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(os.path.expanduser(explicit)).resolve()
    snap_common = os.environ.get("SNAP_USER_COMMON")
    if snap_common:
        return Path(snap_common)
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "hal9000-inside"
    return Path.home() / ".local" / "share" / "hal9000-inside"


def resolve_config_dir(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(os.path.expanduser(explicit)).resolve()
    snap_common = os.environ.get("SNAP_USER_COMMON")
    if snap_common:
        return Path(snap_common) / "config"
    return Path.home() / ".hal9000-inside"


def resolve_cache_dir(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(os.path.expanduser(explicit)).resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "hal9000"
    return Path.home() / ".cache" / "hal9000"


def resolve_packaged_asset(relative_path: str) -> Path:
    """Resolve bundled asset (voice, system_prompt.md) via SNAP, package dir, or repo root."""
    snap = os.environ.get("SNAP")
    if snap:
        candidate = Path(snap) / relative_path
        if candidate.exists():
            return candidate
    pkg_root = Path(__file__).resolve().parent
    for base in (pkg_root / "assets", pkg_root.parent):
        candidate = base / relative_path
        if candidate.exists():
            return candidate
    return pkg_root.parent / relative_path


# ---------------------------------------------------------------------------
# Model Family Capability Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCapabilities:
    family: str
    supports_no_think_tag: bool
    supports_cache_prompt: bool
    disable_thinking_kwargs: Dict[str, Any]
    is_gemini: bool = False


def get_model_capabilities(model_id: str, *, is_local: bool = False, base_url: str = "") -> ModelCapabilities:
    """Return backend/family capabilities without hardcoding one model globally."""
    m = (model_id or "").lower()
    url = (base_url or "").lower()
    is_gemini = ("generativelanguage.googleapis.com" in url) or ("gemini" in m and not is_local)

    if is_gemini:
        return ModelCapabilities(
            family="gemini",
            supports_no_think_tag=False,
            supports_cache_prompt=False,
            disable_thinking_kwargs={},
            is_gemini=True,
        )
    if "smollm3" in m:
        return ModelCapabilities(
            family="smollm3",
            supports_no_think_tag=True,
            supports_cache_prompt=is_local,
            disable_thinking_kwargs={
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_format": "deepseek",
                "reasoning_budget": 0,
            },
        )
    if "gemma4" in m or "gemma-4" in m:
        return ModelCapabilities(
            family="gemma4",
            supports_no_think_tag=True,
            supports_cache_prompt=is_local,
            disable_thinking_kwargs={
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_format": "deepseek",
                "reasoning_budget": 0,
                "reasoning": {"effort": "none"},
            },
        )
    return ModelCapabilities(
        family="openai_compatible",
        supports_no_think_tag=is_local,
        supports_cache_prompt=is_local,
        disable_thinking_kwargs=(
            {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_budget": 0}
            if is_local
            else {}
        ),
    )
