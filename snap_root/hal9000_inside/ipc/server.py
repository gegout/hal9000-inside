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

from .protocol import IpcMessage, MessageType, get_default_ipc_socket_path

logger = logging.getLogger(__name__)


class IpcServer:
    """Async Unix socket server running inside HAL 9000 process."""

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        snapshot_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        command_handler: Optional[Callable[[IpcMessage], Any]] = None,
    ):
        self.socket_path = socket_path or get_default_ipc_socket_path()
        self.snapshot_provider = snapshot_provider
        self.command_handler = command_handler
        self._server: Optional[asyncio.AbstractServer] = None
        self._clients: Set[asyncio.StreamWriter] = set()
        self._client_queues: Dict[asyncio.StreamWriter, asyncio.Queue] = {}
        self._seq = 0
        self._running = False
        self._ptt_lease_expiry: float = 0.0
        self._ptt_lease_duration = 1.0  # seconds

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
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except Exception as e:
                logger.warning(f"Could not remove stale IPC socket {self.socket_path}: {e}")

        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
        )
        try:
            os.chmod(self.socket_path, 0o600)
        except Exception:
            pass

        self._running = True
        logger.info(f"HAL 9000 IPC Server listening on {self.socket_path}")

    async def stop(self) -> None:
        """Stop server and disconnect all clients."""
        self._running = False
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

        # Disconnect all active clients
        for writer in list(self._clients):
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
        self._clients.clear()
        self._client_queues.clear()

        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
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

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Handle individual client connection."""
        self._clients.add(writer)
        client_q: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._client_queues[writer] = client_q

        writer_task = asyncio.create_task(self._client_writer_loop(writer, client_q))

        try:
            # Send initial Handshake and Snapshot
            self._seq += 1
            hs_msg = IpcMessage(
                MessageType.HANDSHAKE,
                payload={"service": "hal9000-inside", "version": "1.0"},
                seq=self._seq,
            )
            await client_q.put(hs_msg)

            if self.snapshot_provider:
                snapshot_data = self.snapshot_provider()
                if asyncio.iscoroutine(snapshot_data):
                    snapshot_data = await snapshot_data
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

                await self._process_command(msg, writer, client_q)

        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            logger.debug(f"IPC client error: {e}")
        finally:
            self._clients.discard(writer)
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
        self, msg: IpcMessage, writer: asyncio.StreamWriter, queue: asyncio.Queue
    ) -> None:
        """Handle incoming command from a client."""
        m_type = msg.type
        reply_payload: Dict[str, Any] = {"status": "ok"}
        
        if m_type == MessageType.CMD_GET_SNAPSHOT:
            if self.snapshot_provider:
                snapshot_data = self.snapshot_provider()
                if asyncio.iscoroutine(snapshot_data):
                    snapshot_data = await snapshot_data
                reply_payload = snapshot_data

        elif m_type == MessageType.CMD_RENEW_PTT_LEASE:
            duration = float(msg.payload.get("duration", 1.0))
            self.renew_ptt_lease(duration)
            reply_payload = {"lease_active": True, "expiry_monotonic": self._ptt_lease_expiry}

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

        for writer, queue in list(self._client_queues.items()):
            try:
                if is_amplitude:
                    # For 25 Hz amplitude events, drop oldest if queue is congested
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
