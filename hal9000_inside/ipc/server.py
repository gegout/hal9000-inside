"""Unix domain socket IPC server for HAL 9000 Assistant.

Serves connected GUI and CLI clients asynchronously.
Guarantees:
- Non-blocking writes: slow or hanging clients never block HAL audio/cognitive threads.
- Bounded client queues with drop-oldest for high-frequency amplitude events.
- Monotonic sequence numbers and snapshot generation on initial connection.
- Clean lease management for PTT (Push-To-Talk) safety.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from .protocol import (
    IpcMessage,
    MessageType,
    get_default_ipc_socket_path,
    get_default_panel_ipc_socket_path,
)

logger = logging.getLogger(__name__)

# Events permitted over the telemetry-only desktop panel socket.
# Never includes EVT_DIALOGUE, EVT_MIND, EVT_DREAM, or TTS EVT_AMPLITUDE.
PANEL_ALLOWED_EVENTS = frozenset({
    MessageType.EVT_STATUS.value,
    MessageType.EVT_HEALTH.value,
    MessageType.EVT_AUDIO_METER.value,
    MessageType.EVT_PLAYBACK_AMPLITUDE.value,
})

# Commands forbidden over the telemetry-only panel socket (e.g. reading raw config/keys or chat text).
PANEL_FORBIDDEN_COMMANDS = frozenset({
    MessageType.CMD_GET_CONFIG.value,
    MessageType.CMD_INJECT_UTTERANCE.value,
    MessageType.CMD_SEND_CHAT_MESSAGE.value,
    MessageType.CMD_GET_CHAT_HISTORY.value,
})


class IpcServer:
    """Async Unix socket server running inside HAL 9000 process."""

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        snapshot_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        command_handler: Optional[Callable[[IpcMessage], Any]] = None,
        panel_socket_path: Optional[Path] = None,
    ):
        self.socket_path = socket_path or get_default_ipc_socket_path()
        self.panel_socket_path = (
            panel_socket_path
            if panel_socket_path is not None
            else self.socket_path.with_name("hal9000-panel.sock")
        )
        self.snapshot_provider = snapshot_provider
        self.command_handler = command_handler
        self._server: Optional[asyncio.AbstractServer] = None
        self._panel_server: Optional[asyncio.AbstractServer] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._clients: Set[asyncio.StreamWriter] = set()
        self._panel_clients: Set[asyncio.StreamWriter] = set()
        self._client_queues: Dict[asyncio.StreamWriter, asyncio.Queue] = {}
        self._seq = 0
        self._running = False
        self._ptt_lease_expiry: float = 0.0
        self._ptt_lease_duration = 1.0  # seconds

    @property
    def running(self) -> bool:
        return self._running

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def is_ptt_lease_active(self) -> bool:
        return time.monotonic() < self._ptt_lease_expiry

    async def start(self) -> None:
        """Start listening on the Unix domain socket."""
        if self._running:
            return

        # Ensure parent directory exists with 0o700 permissions
        self.socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._loop = asyncio.get_running_loop()
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except Exception as e:
                logger.warning(f"Could not remove stale IPC socket {self.socket_path}: {e}")

        self._server = await asyncio.start_unix_server(
            lambda r, w: self._handle_client(r, w, telemetry_only=False),
            path=str(self.socket_path),
        )
        try:
            os.chmod(self.socket_path, 0o600)
        except Exception:
            pass

        # Start telemetry-only panel socket for GNOME Shell extension
        if self.panel_socket_path and self.panel_socket_path != self.socket_path:
            if self.panel_socket_path.exists():
                try:
                    self.panel_socket_path.unlink()
                except Exception as e:
                    logger.warning(f"Could not remove stale panel IPC socket {self.panel_socket_path}: {e}")
            self._panel_server = await asyncio.start_unix_server(
                lambda r, w: self._handle_client(r, w, telemetry_only=True),
                path=str(self.panel_socket_path),
            )
            try:
                os.chmod(self.panel_socket_path, 0o600)
            except Exception:
                pass

        self._running = True
        logger.info(f"HAL 9000 IPC Server listening on {self.socket_path} (panel: {self.panel_socket_path})")

    async def stop(self) -> None:
        """Stop server and disconnect all clients."""
        self._running = False

        # Disconnect all active clients first so server can close immediately
        for writer in list(self._clients):
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
        self._clients.clear()
        self._panel_clients.clear()
        self._client_queues.clear()

        for srv in (self._server, self._panel_server):
            if srv:
                srv.close()
                try:
                    await srv.wait_closed()
                except Exception:
                    pass
        self._server = None
        self._panel_server = None

        for sock_path in (self.socket_path, self.panel_socket_path):
            if sock_path and sock_path.exists():
                try:
                    sock_path.unlink()
                except Exception:
                    pass
        logger.info("HAL 9000 IPC Server stopped")

    def renew_ptt_lease(self, duration: Optional[float] = None) -> bool:
        """Renew the PTT lease from a GUI hold."""
        d = duration if duration is not None else self._ptt_lease_duration
        self._ptt_lease_expiry = time.monotonic() + d
        return True

    def clear_ptt_lease(self) -> None:
        """Explicitly clear the PTT lease (e.g. button release or window focus lost)."""
        self._ptt_lease_expiry = 0.0

    @staticmethod
    def _filter_panel_snapshot(snapshot_data: Dict[str, Any]) -> Dict[str, Any]:
        """Return only non-sensitive status/health/desktop fields for panel clients."""
        status = snapshot_data.get("status")
        return {"status": status if isinstance(status, dict) else {}}

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        telemetry_only: bool = False,
    ) -> None:
        """Handle individual client connection."""
        self._clients.add(writer)
        if telemetry_only:
            self._panel_clients.add(writer)
        client_q: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._client_queues[writer] = client_q

        writer_task = asyncio.create_task(self._client_writer_loop(writer, client_q))

        try:
            # Send initial Handshake and Snapshot
            self._seq += 1
            hs_msg = IpcMessage(
                MessageType.HANDSHAKE,
                payload={
                    "service": "hal9000-inside",
                    "version": "1.0",
                    "telemetry_only": telemetry_only,
                },
                seq=self._seq,
            )
            await client_q.put(hs_msg)

            if self.snapshot_provider:
                snapshot_data = self.snapshot_provider()
                if asyncio.iscoroutine(snapshot_data):
                    snapshot_data = await snapshot_data
                if telemetry_only and isinstance(snapshot_data, dict):
                    snapshot_data = self._filter_panel_snapshot(snapshot_data)
                self._seq += 1
                snap_msg = IpcMessage(
                    MessageType.SNAPSHOT,
                    payload=snapshot_data,
                    seq=self._seq,
                )
                await client_q.put(snap_msg)

            # Read incoming client commands
            while self._running:
                line = await reader.readline()
                if not line:
                    break
                msg = IpcMessage.parse_line(line)
                if not msg:
                    continue

                await self._process_command(msg, writer, client_q, telemetry_only=telemetry_only)

        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            logger.debug(f"IPC client error: {e}")
        finally:
            self._clients.discard(writer)
            self._panel_clients.discard(writer)
            self._client_queues.pop(writer, None)
            writer_task.cancel()
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            # If PTT was held by this client, clear the lease for safety
            self.clear_ptt_lease()

    async def _client_writer_loop(
        self, writer: asyncio.StreamWriter, queue: asyncio.Queue
    ) -> None:
        """Asynchronously writes queued messages out to client."""
        try:
            while self._running:
                msg: IpcMessage = await queue.get()
                writer.write(msg.serialize())
                await writer.drain()
                queue.task_done()
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            logger.debug(f"Client writer loop terminated: {e}")

    async def _process_command(
        self,
        msg: IpcMessage,
        writer: asyncio.StreamWriter,
        queue: asyncio.Queue,
        telemetry_only: bool = False,
    ) -> None:
        """Handle incoming command from a client."""
        m_type = msg.type
        reply_payload: Dict[str, Any] = {"status": "ok"}

        if telemetry_only and m_type in PANEL_FORBIDDEN_COMMANDS:
            self._seq += 1
            err = IpcMessage(
                MessageType.ERROR,
                payload={"error": "forbidden_on_panel_socket", "command": m_type},
                reply_to=msg.msg_id,
                seq=self._seq,
            )
            try:
                queue.put_nowait(err)
            except asyncio.QueueFull:
                pass
            return

        if m_type == MessageType.CMD_GET_SNAPSHOT:
            if self.snapshot_provider:
                snapshot_data = self.snapshot_provider()
                if asyncio.iscoroutine(snapshot_data):
                    snapshot_data = await snapshot_data
                if telemetry_only and isinstance(snapshot_data, dict):
                    snapshot_data = self._filter_panel_snapshot(snapshot_data)
                reply_payload = snapshot_data

        elif m_type == MessageType.CMD_RENEW_PTT_LEASE:
            duration = float(msg.payload.get("duration", 1.0))
            self.renew_ptt_lease(duration)
            reply_payload = {"lease_active": True, "expiry_monotonic": self._ptt_lease_expiry}
            if self.command_handler:
                res = self.command_handler(msg)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, dict):
                    reply_payload.update(res)

        elif m_type == MessageType.CMD_TOGGLE_PTT:
            # Delegate to custom command handler
            if self.command_handler:
                res = self.command_handler(msg)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, dict):
                    reply_payload = res

        else:
            # Forward other commands to command_handler
            if self.command_handler:
                res = self.command_handler(msg)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, dict):
                    reply_payload = res

        # Respond with ACK
        self._seq += 1
        ack = IpcMessage(
            MessageType.ACK,
            payload=reply_payload,
            reply_to=msg.msg_id,
            seq=self._seq,
        )
        try:
            queue.put_nowait(ack)
        except asyncio.QueueFull:
            pass

    def broadcast_event(
        self,
        event_type: Union[MessageType, str],
        payload: Dict[str, Any],
        is_amplitude: bool = False,
    ) -> None:
        """Broadcast an event to all connected clients without blocking callers."""
        if not self._clients:
            return

        self._seq += 1
        msg = IpcMessage(
            msg_type=event_type,
            payload=payload,
            seq=self._seq,
        )

        event_name = str(event_type.value if isinstance(event_type, MessageType) else event_type)
        panel_allowed = event_name in PANEL_ALLOWED_EVENTS

        def _enqueue():
            for writer, queue in list(self._client_queues.items()):
                if writer in self._panel_clients and not panel_allowed:
                    continue
                try:
                    if is_amplitude:
                        # For high-frequency meter/amplitude events, drop oldest if queue is congested
                        if queue.full():
                            try:
                                queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        queue.put_nowait(msg)
                    else:
                        queue.put_nowait(msg)
                except asyncio.QueueFull:
                    logger.debug("Client IPC queue full; dropped message")
                except Exception:
                    pass

        if self._loop and self._loop.is_running():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is self._loop:
                _enqueue()
            else:
                self._loop.call_soon_threadsafe(_enqueue)
        else:
            _enqueue()
