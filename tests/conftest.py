"""Global pytest isolation and marker gating for HAL 9000 Inside.

Runs before test collection so no test module import can touch real user
configuration, credentials, shell profiles, SQLite DBs, or Qdrant stores.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Pre-collection environment isolation (executes as soon as conftest loads)
# ---------------------------------------------------------------------------

_REAL_HOME = os.environ.get("HAL_REAL_HOME_BEFORE_PYTEST") or os.path.expanduser("~")
_ISO_ROOT = Path(tempfile.mkdtemp(prefix="hal9000_pytest_iso_"))
(_ISO_ROOT / ".config").mkdir(parents=True, exist_ok=True)
(_ISO_ROOT / ".local" / "share").mkdir(parents=True, exist_ok=True)
(_ISO_ROOT / ".cache").mkdir(parents=True, exist_ok=True)
(_ISO_ROOT / "run").mkdir(parents=True, exist_ok=True)
(_ISO_ROOT / "snap").mkdir(parents=True, exist_ok=True)

os.environ["HOME"] = str(_ISO_ROOT)
os.environ["XDG_CONFIG_HOME"] = str(_ISO_ROOT / ".config")
os.environ["XDG_DATA_HOME"] = str(_ISO_ROOT / ".local" / "share")
os.environ["XDG_CACHE_HOME"] = str(_ISO_ROOT / ".cache")
os.environ["XDG_RUNTIME_DIR"] = str(_ISO_ROOT / "run")
os.environ["SNAP_USER_COMMON"] = str(_ISO_ROOT / "snap")
os.environ["SNAP_USER_DATA"] = str(_ISO_ROOT / "snap")

# Clear inherited provider secrets & path overrides so tests never leak or depend on host secrets
_SECRET_VARS = (
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_BASE_URL",
    "GEMINI_API_URL",
    "HAL_SMOLLM3_MODEL_PATH",
    "HAL_RUNTIMES_DIR",
)
for _var in _SECRET_VARS:
    os.environ.pop(_var, None)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "requires_models: requires local model weights/runtimes")
    config.addinivalue_line("markers", "requires_network: requires outbound network access")
    config.addinivalue_line("markers", "requires_secrets: requires authorised provider API secrets")
    config.addinivalue_line("markers", "requires_gtk: requires GTK4 / PyGObject / Libadwaita")
    config.addinivalue_line("markers", "requires_snap: requires Snap confinement runtime")


def _has_gtk() -> bool:
    try:
        import gi  # type: ignore[import-not-found]
        gi.require_version("Gtk", "4.0")
        return True
    except Exception:
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    allow_network = os.environ.get("HAL_TEST_ALLOW_NETWORK") == "1"
    allow_secrets = os.environ.get("HAL_TEST_ALLOW_SECRETS") == "1"
    allow_models = os.environ.get("HAL_TEST_ALLOW_MODELS") == "1"
    allow_snap = os.environ.get("HAL_TEST_ALLOW_SNAP") == "1"
    has_gtk = _has_gtk()

    for item in items:
        if "requires_network" in item.keywords and not allow_network:
            item.add_marker(pytest.mark.skip(reason="requires_network: set HAL_TEST_ALLOW_NETWORK=1 to run"))
        if "requires_secrets" in item.keywords and not allow_secrets:
            item.add_marker(pytest.mark.skip(reason="requires_secrets: set HAL_TEST_ALLOW_SECRETS=1 to run"))
        if "requires_models" in item.keywords and not allow_models:
            item.add_marker(pytest.mark.skip(reason="requires_models: set HAL_TEST_ALLOW_MODELS=1 to run"))
        if "requires_gtk" in item.keywords and not has_gtk:
            item.add_marker(pytest.mark.skip(reason="requires_gtk: PyGObject/GTK4 not available in this Python"))
        if "requires_snap" in item.keywords and not allow_snap:
            item.add_marker(pytest.mark.skip(reason="requires_snap: set HAL_TEST_ALLOW_SNAP=1 to run"))


@pytest.fixture(autouse=True)
def _enforce_isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Guarantee every test runs inside an isolated temp HOME with cleared secrets."""
    iso = tmp_path / "home"
    (iso / ".config").mkdir(parents=True, exist_ok=True)
    (iso / ".local" / "share").mkdir(parents=True, exist_ok=True)
    (iso / ".cache").mkdir(parents=True, exist_ok=True)
    (iso / "run").mkdir(parents=True, exist_ok=True)
    (iso / "snap").mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(iso))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(iso / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(iso / ".local" / "share"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(iso / ".cache"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(iso / "run"))
    monkeypatch.setenv("SNAP_USER_COMMON", str(iso / "snap"))
    monkeypatch.setenv("SNAP_USER_DATA", str(iso / "snap"))
    for var in _SECRET_VARS:
        monkeypatch.delenv(var, raising=False)
    assert str(Path.home()).startswith(str(tmp_path))
