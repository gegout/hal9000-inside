"""Tests for HAL 9000 Run B Configuration & Settings."""

import os
import tempfile
import pytest

from hal9000_inside.config import load_config, get_default_config, save_config_atomic
from hal9000_inside.ipc.protocol import MessageType, IpcMessage


def test_default_config_schema_complete():
    defaults = get_default_config()
    assert "cli" in defaults
    assert "environment" in defaults
    assert "files" in defaults
    assert "engine" in defaults

    assert defaults["cli"]["auto_mode"] is True
    assert defaults["cli"]["brain_view"] in ("compact", "full", "off")
    assert defaults["engine"]["llm"]["local_port"] == 8366
    assert defaults["engine"]["llm"]["local_model"] == "smollm3-3b"


def test_atomic_config_save_and_reload(tmp_path):
    cfg_file = str(tmp_path / "config.toml")
    initial_cfg = load_config(cfg_file)
    assert initial_cfg["cli"]["auto_mode"] is True
    assert initial_cfg["cli"]["brain_view"] == "compact"

    updates = {
        "cli": {
            "brain_view": "full",
            "push_to_talk": True,
        },
        "engine": {
            "llm": {
                "local_port": 8399,
            }
        }
    }
    saved = save_config_atomic(updates, config_path=cfg_file)
    assert saved["cli"]["brain_view"] == "full"
    assert saved["cli"]["push_to_talk"] is True
    assert saved["engine"]["llm"]["local_port"] == 8399

    # Re-reading from disk
    reloaded = load_config(cfg_file)
    assert reloaded["cli"]["brain_view"] == "full"
    assert reloaded["cli"]["push_to_talk"] is True
    assert reloaded["engine"]["llm"]["local_port"] == 8399


def test_ipc_config_protocol_types():
    assert MessageType.CMD_GET_CONFIG == "CMD_GET_CONFIG"
    assert MessageType.CMD_APPLY_CONFIG == "CMD_APPLY_CONFIG"
    assert MessageType.CMD_RESTORE_DEFAULT_CONFIG == "CMD_RESTORE_DEFAULT_CONFIG"
    assert MessageType.CMD_SHUTDOWN == "CMD_SHUTDOWN"

    msg = IpcMessage(MessageType.CMD_SHUTDOWN, payload={})
    data = msg.serialize()
    parsed = IpcMessage.parse_line(data)
    assert parsed is not None
    assert parsed.type == MessageType.CMD_SHUTDOWN

    msg = IpcMessage(MessageType.CMD_APPLY_CONFIG, payload={"updates": {"cli": {"barge_in": "on"}}})
    data = msg.serialize()
    parsed = IpcMessage.parse_line(data)
    assert parsed is not None
    assert parsed.type == MessageType.CMD_APPLY_CONFIG
    assert parsed.payload["updates"]["cli"]["barge_in"] == "on"
