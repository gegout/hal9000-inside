"""IPC Protocol definitions for HAL 9000 Inside.

Supports communication between HAL core service (server) and GUI / CLI clients (client)
over Unix domain sockets with NDJSON (Newline-Delimited JSON) streaming.
"""

from __future__ import annotations

import enum
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

PROTOCOL_VERSION = "1.0"


class MessageType(str, enum.Enum):
    # Core lifecycle & handshake
    HANDSHAKE = "HANDSHAKE"
    SNAPSHOT = "SNAPSHOT"
    HEARTBEAT = "HEARTBEAT"
    ACK = "ACK"
    ERROR = "ERROR"

    # Commands (Client -> Server)
    CMD_GET_SNAPSHOT = "CMD_GET_SNAPSHOT"
    CMD_SET_MUTE = "CMD_SET_MUTE"
    CMD_STOP_SPEAKING = "CMD_STOP_SPEAKING"
    CMD_SET_ENABLED = "CMD_SET_ENABLED"
    CMD_SET_MIC_ENABLED = "CMD_SET_MIC_ENABLED"
    CMD_ENTER_SLEEP = "CMD_ENTER_SLEEP"
    CMD_WAKE_UP = "CMD_WAKE_UP"
    CMD_OPEN_SETTINGS = "CMD_OPEN_SETTINGS"
    CMD_RUN_DOCTOR = "CMD_RUN_DOCTOR"
    CMD_ENTER_SILENT_CHAT = "CMD_ENTER_SILENT_CHAT"
    CMD_EXIT_SILENT_CHAT = "CMD_EXIT_SILENT_CHAT"
    CMD_SEND_CHAT_MESSAGE = "CMD_SEND_CHAT_MESSAGE"
    CMD_CANCEL_CHAT_GENERATION = "CMD_CANCEL_CHAT_GENERATION"
    CMD_GET_CHAT_HISTORY = "CMD_GET_CHAT_HISTORY"
    CMD_INJECT_UTTERANCE = "CMD_INJECT_UTTERANCE"
    CMD_GET_CONFIG = "CMD_GET_CONFIG"
    CMD_APPLY_CONFIG = "CMD_APPLY_CONFIG"
    CMD_RESTORE_DEFAULT_CONFIG = "CMD_RESTORE_DEFAULT_CONFIG"
    CMD_SHUTDOWN = "CMD_SHUTDOWN"

    # Events (Server -> Client)
    EVT_STATUS = "EVT_STATUS"
    EVT_HEALTH = "EVT_HEALTH"
    EVT_MOOD = "EVT_MOOD"
    EVT_AMPLITUDE = "EVT_AMPLITUDE"
    EVT_AUDIO_METER = "EVT_AUDIO_METER"
    EVT_PLAYBACK_AMPLITUDE = "EVT_PLAYBACK_AMPLITUDE"
    EVT_CHAT_CHUNK = "EVT_CHAT_CHUNK"
    EVT_CHAT_DONE = "EVT_CHAT_DONE"
    EVT_CHAT_MESSAGE = "EVT_CHAT_MESSAGE"
    EVT_DIALOGUE = "EVT_DIALOGUE"
    EVT_MIND = "EVT_MIND"
    EVT_DREAM = "EVT_DREAM"


def get_default_ipc_socket_path() -> Path:
    """Resolve default Unix domain socket path with secure permissions."""
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime and os.path.exists(xdg_runtime):
        base_dir = Path(xdg_runtime) / "hal9000"
        host_sock = base_dir / "hal9000.sock"
        # When running on the host (e.g. F9 stop-speaking hotkey or GTK4 GUI),
        # automatically target the strict Snap's IPC socket if the host socket is absent.
        if not os.environ.get("SNAP") and not host_sock.exists():
            snap_sock = Path(xdg_runtime) / "snap.hal9000-inside" / "hal9000" / "hal9000.sock"
            if snap_sock.exists():
                return snap_sock
    else:
        # Fallback to user data dir
        user_data = os.environ.get("SNAP_USER_DATA", os.path.expanduser("~/.local/share"))
        base_dir = Path(user_data) / "hal9000-inside"
    
    try:
        base_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    except Exception:
        pass
    return base_dir / "hal9000.sock"


def get_default_panel_ipc_socket_path() -> Path:
    """Resolve telemetry-only Unix domain socket path for desktop panel integrations.

    Only status, health, desktop display preferences, and normalized mic VU meter
    events are transmitted over this socket — never credentials, dialogue, or memories.
    """
    return get_default_ipc_socket_path().with_name("hal9000-panel.sock")


class IpcMessage:
    """Structured message envelope for IPC communication."""

    def __init__(
        self,
        msg_type: Union[MessageType, str],
        payload: Optional[Dict[str, Any]] = None,
        msg_id: Optional[str] = None,
        reply_to: Optional[str] = None,
        seq: int = 0,
        timestamp: Optional[float] = None,
    ):
        self.type = str(msg_type.value if isinstance(msg_type, MessageType) else msg_type)
        self.payload = payload or {}
        self.msg_id = msg_id or f"msg_{time.monotonic_ns()}"
        self.reply_to = reply_to
        self.seq = seq
        self.timestamp = timestamp or time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "v": PROTOCOL_VERSION,
            "type": self.type,
            "id": self.msg_id,
            "reply_to": self.reply_to,
            "seq": self.seq,
            "ts": self.timestamp,
            "payload": self.payload,
        }

    def serialize(self) -> bytes:
        data = json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=True)
        return (data + "\n").encode("utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IpcMessage:
        return cls(
            msg_type=data.get("type", "UNKNOWN"),
            payload=data.get("payload", {}),
            msg_id=data.get("id"),
            reply_to=data.get("reply_to"),
            seq=int(data.get("seq", 0)),
            timestamp=float(data.get("ts", time.time())),
        )

    @classmethod
    def parse_line(cls, line: Union[str, bytes]) -> Optional[IpcMessage]:
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        line = line.strip()
        if not line:
            return None
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return cls.from_dict(parsed)
        except Exception:
            pass
        return None
