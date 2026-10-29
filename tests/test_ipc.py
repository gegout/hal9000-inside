"""Unit and integration tests for HAL 9000 IPC protocol and server."""

import asyncio
import os
import tempfile
import time
from pathlib import Path
import pytest

from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.ipc.server import IpcServer
from hal9000_inside.ipc.client import IpcClient


def test_ipc_message_serialization():
    msg = IpcMessage(
        MessageType.EVT_STATUS,
        payload={"state": "listening", "local_ready": True},
        seq=42,
    )
    raw = msg.serialize()
    assert raw.endswith(b"\n")
    parsed = IpcMessage.parse_line(raw)
    assert parsed is not None
    assert parsed.type == MessageType.EVT_STATUS.value
    assert parsed.seq == 42
    assert parsed.payload["state"] == "listening"
    assert parsed.payload["local_ready"] is True


def test_ipc_server_and_client_roundtrip():
    async def _async_test():
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = Path(tmpdir) / "test_hal.sock"

            def _snapshot():
                return {"status": {"state": "idle"}, "mood": {"mood": "nominal"}}

            commands_received = []

            def _on_cmd(msg):
                commands_received.append(msg)
                return {"received_type": msg.type}

            server = IpcServer(
                socket_path=sock_path,
                snapshot_provider=_snapshot,
                command_handler=_on_cmd,
            )
            await server.start()
            assert sock_path.exists()

            events_received = []

            client = IpcClient(
                socket_path=sock_path,
                on_event=lambda m: events_received.append(m),
            )
            client.start()

            # Wait for client to connect
            for _ in range(20):
                if client.is_connected:
                    break
                await asyncio.sleep(0.05)
            assert client.is_connected

            # Wait for handshake & snapshot events
            for _ in range(20):
                if any(e.type == MessageType.SNAPSHOT.value for e in events_received):
                    break
                await asyncio.sleep(0.05)
            assert any(e.type == MessageType.SNAPSHOT.value for e in events_received)

            # Broadcast custom event from server
            server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": 0.75}, is_amplitude=True)

            for _ in range(20):
                if any(e.type == MessageType.EVT_AMPLITUDE.value for e in events_received):
                    break
                await asyncio.sleep(0.05)
            assert any(e.type == MessageType.EVT_AMPLITUDE.value and e.payload.get("amp") == 0.75 for e in events_received)

            # Send command from client to server
            client.send_command(MessageType.CMD_SET_MUTE, {"muted": True})

            for _ in range(20):
                if commands_received:
                    break
                await asyncio.sleep(0.05)
            assert len(commands_received) == 1
            assert commands_received[0].type == MessageType.CMD_SET_MUTE.value
            assert commands_received[0].payload.get("muted") is True

            # PTT Lease renew and expiry test
            assert not server.is_ptt_lease_active
            server.renew_ptt_lease(0.1)
            assert server.is_ptt_lease_active
            await asyncio.sleep(0.15)
            assert not server.is_ptt_lease_active

            client.stop()
            await server.stop()

    asyncio.run(_async_test())
