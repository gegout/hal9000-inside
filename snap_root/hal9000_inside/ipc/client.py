"""IPC Client for HAL 9000 Desktop GUI.

Runs non-blocking stream client connected to HAL's Unix domain socket.
Dispatches messages onto the GLib main loop (thread-safe) using GLib.idle_add.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .protocol import IpcMessage, MessageType, get_default_ipc_socket_path

logger = logging.getLogger(__name__)


class IpcClient:
    """Client for connecting GUI to HAL Assistant core process."""

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        on_event: Optional[Callable[[IpcMessage], None]] = None,
        on_connected: Optional[Callable[[], None]] = None,
        on_disconnected: Optional[Callable[[], None]] = None,
    ):
        self.socket_path = socket_path or get_default_ipc_socket_path()
        self.on_event = on_event
        self.on_connected = on_connected
        self.on_disconnected = on_disconnected
        self._connected = False
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._pending_commands: Dict[str, asyncio.Future] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def start(self) -> None:
        """Start client background connection thread."""
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._run_thread,
            name="HAL-IPC-Client",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        """Stop client and disconnect."""
        self._running = False
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._disconnect)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def _run_thread(self) -> None:
        """Background thread loop handling async socket connection."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._connection_supervisor())
        finally:
            self._loop.close()

    async def _connection_supervisor(self) -> None:
        """Continuously attempts connection to HAL server with backoff."""
        backoff = 0.5
        while self._running:
            if not self.socket_path.exists():
                await asyncio.sleep(0.5)
                continue

            try:
                reader, writer = await asyncio.open_unix_connection(str(self.socket_path))
                self._writer = writer
                self._connected = True
                backoff = 0.5

                if self.on_connected:
                    self._dispatch_callback(self.on_connected)

                # Process incoming stream
                while self._running:
                    line = await reader.readline()
                    if not line:
                        break
                    msg = IpcMessage.parse_line(line)
                    if not msg:
                        continue

                    # Check if this resolves a pending command
                    if msg.type == MessageType.ACK and msg.reply_to in self._pending_commands:
                        fut = self._pending_commands.pop(msg.reply_to)
                        if not fut.done():
                            fut.set_result(msg.payload)

                    if self.on_event:
                        self._dispatch_callback(self.on_event, msg)

            except (ConnectionRefusedError, FileNotFoundError, OSError):
                pass
            except Exception as e:
                logger.debug(f"IPC client connection error: {e}")
            finally:
                self._disconnect()
                if self.on_disconnected:
                    self._dispatch_callback(self.on_disconnected)

            if self._running:
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 1.5)

    def _disconnect(self) -> None:
        """Clean up connection handles."""
        self._connected = False
        if self._writer:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None

    def _dispatch_callback(self, callback: Callable, *args: Any) -> None:
        """Dispatch a callback safely to GLib main loop if GLib is currently running, else call directly."""
        try:
            import gi
            gi.require_version("GLib", "2.0")
            from gi.repository import GLib
            # Check if GLib main loop is running in this thread or context
            main_ctx = GLib.MainContext.default()
            if main_ctx.is_owner() or GLib.main_depth() > 0:
                GLib.idle_add(callback, *args)
                return
        except Exception:
            pass

        try:
            callback(*args)
        except Exception as e:
            logger.error(f"Callback dispatch error: {e}")

    def send_command(
        self,
        command_type: Union[MessageType, str],
        payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Fire-and-forget send command to server."""
        if not self._connected or not self._writer or not self._loop:
            return None

        msg = IpcMessage(
            msg_type=command_type,
            payload=payload or {},
        )
        self._loop.call_soon_threadsafe(self._write_msg, msg)
        return msg.msg_id

    def _write_msg(self, msg: IpcMessage) -> None:
        """Write message on loop thread."""
        if self._writer:
            try:
                self._writer.write(msg.serialize())
            except Exception as e:
                logger.debug(f"Failed to write IPC message: {e}")
