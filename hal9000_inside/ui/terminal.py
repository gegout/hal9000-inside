"""Terminal UI for HAL 9000 Inside.

Single terminal output owner coordinating:
- Colored state transitions: [LISTENING] / [THINKING] / [SPEAKING] / [ERROR] / [SLEEPING]
- Live status line and optional text input prompt preservation
- Committed dialogue transcripts (User and HAL 9000)
- Non-blocking background cognitive activity blocks (`🧠` SECOND THOUGHT, DEEP SEARCH,
  FINDINGS, CONTEXT, REFLECTION, SLEEP) rendered above the live status line
- Display backpressure coalescing and dropped-event renderer diagnostics
- Redirected stdout (plain-text without ANSI or cursor movement) and `NO_COLOR` support
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from collections import deque
from typing import Callable, Deque, Optional, TextIO

from hal9000_inside.ui.brain_view import (
    BRAIN_VIEW_CYCLE_ORDER,
    VALID_BRAIN_VIEW_MODES,
    BrainBlockFormatter,
    BrainEvent,
    sanitize_terminal_text,
)

# ANSI Color Codes
RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"
DIM = "\033[2m"


class TerminalUI:
    """Single terminal output owner for speech pipeline states, dialogue, and brain activity."""

    # Emoticons for statuses
    STATUS_ICONS = {
        "LISTENING": "👂",       # Just listening
        "VOICE_DETECTED": "🗣️ ",  # User speaking / voice detected
        "THINKING": "🧠",        # Model thinking / transcribing
        "RESPONDING": "🔴",       # Model responding / speaking (HAL 9000 eye)
        "ERROR": "⚠️ ",          # Error
        "IDLE": "⏸️ ",           # Idle / paused
        "SLEEPING": "😴",       # Sleeping
        "MUTED": "🔇",          # Microphone muted
        "PTT": "🎙️ ",           # Push-to-Talk active
    }

    def __init__(
        self,
        brain_view_mode: str = "compact",
        max_display_queue_size: int = 64,
        stream: Optional[TextIO] = None,
        is_tty: Optional[bool] = None,
        no_color: Optional[bool] = None,
        terminal_columns: Optional[int] = None,
        write_delay_seconds: float = 0.0,
    ):
        self.current_state = "LISTENING"
        self._current_user_text = ""
        self._last_line_len = 0
        self._progress_active = False

        mode_norm = (brain_view_mode or "compact").strip().lower()
        if mode_norm not in VALID_BRAIN_VIEW_MODES:
            mode_norm = "compact"
        self._brain_view_mode = mode_norm

        self._explicit_stream = stream
        self._explicit_is_tty = is_tty
        self._explicit_no_color = no_color
        self._explicit_columns = terminal_columns
        self._write_delay_seconds = max(0.0, float(write_delay_seconds))
        self.on_state_change: Optional[Callable[[str, str], None]] = None
        self.on_dialogue: Optional[Callable[[str, str], None]] = None

        # Single terminal output owner lock
        self._io_lock = threading.RLock()

        # Live line and text-input prompt state (so committed blocks can clear & redraw cleanly)
        self._active_live_line: str = ""
        self._last_live_args: Optional[tuple] = None
        self._text_input_active: bool = False
        self._text_input_prompt: str = "> "
        self._text_input_buffer: str = ""

        # Non-blocking brain display queue + single ordered background writer thread
        self.max_display_queue_size = max(4, int(max_display_queue_size))
        self._queue_lock = threading.Lock()
        self._queue_cond = threading.Condition(self._queue_lock)
        self._display_queue: Deque[BrainEvent] = deque()
        self._dropped_display_events: int = 0
        self._total_dropped_display_events: int = 0
        self._coalesced_display_events: int = 0
        self._writer_closed: bool = False
        self._output_broken: bool = False

        self._writer_thread = threading.Thread(
            target=self._brain_writer_loop,
            name="hal9000-terminal-brain-writer",
            daemon=True,
        )
        self._writer_thread.start()

    def _get_stream(self) -> TextIO:
        return self._explicit_stream if self._explicit_stream is not None else sys.stdout

    def _is_interactive_tty(self) -> bool:
        if self._explicit_is_tty is not None:
            return bool(self._explicit_is_tty)
        stream = self._get_stream()
        try:
            return bool(hasattr(stream, "isatty") and stream.isatty())
        except Exception:
            return False

    @property
    def use_color(self) -> bool:
        return self._use_color()

    def _use_color(self) -> bool:
        if self._explicit_no_color is not None:
            if self._explicit_no_color:
                return False
        else:
            # Respect standard NO_COLOR environment variable when present and non-empty
            if os.environ.get("NO_COLOR", ""):
                return False
        return self._is_interactive_tty()

    def _use_cursor_codes(self) -> bool:
        """Emit \\r\\033[K cursor movement only on interactive TTYs, never on redirected stdout."""
        return self._is_interactive_tty()

    def _get_terminal_columns(self) -> int:
        if self._explicit_columns is not None and self._explicit_columns > 0:
            return int(self._explicit_columns)
        try:
            return max(40, shutil.get_terminal_size(fallback=(120, 24)).columns)
        except Exception:
            return 120

    def set_terminal_columns(self, columns: Optional[int]):
        with self._io_lock:
            self._explicit_columns = columns
            if self._active_live_line:
                self._redraw_live_line_locked()

    @property
    def brain_view_mode(self) -> str:
        with self._io_lock:
            return self._brain_view_mode

    def set_brain_view_mode(self, mode: str) -> str:
        mode_norm = (mode or "compact").strip().lower()
        if mode_norm not in VALID_BRAIN_VIEW_MODES:
            raise ValueError(f"Invalid brain view mode '{mode}'.")
        with self._io_lock:
            self._brain_view_mode = mode_norm
            self._refresh_status_after_mode_change_locked()
            return self._brain_view_mode

    def cycle_brain_view_mode(self) -> str:
        """Cycle compact -> full -> off -> compact and update the live status line."""
        with self._io_lock:
            try:
                idx = BRAIN_VIEW_CYCLE_ORDER.index(self._brain_view_mode)
            except ValueError:
                idx = 0
            self._brain_view_mode = BRAIN_VIEW_CYCLE_ORDER[(idx + 1) % len(BRAIN_VIEW_CYCLE_ORDER)]
            self._refresh_status_after_mode_change_locked()
            return self._brain_view_mode

    def _refresh_status_after_mode_change_locked(self):
        """Immediately reflect the updated brain view mode in the live status line."""
        if self._last_live_args is not None:
            sig, nf, spk, txt, extra = self._last_live_args
            self.update_live_status(sig, nf, spk, txt, extra)
        elif self._active_live_line:
            self.set_state(self.current_state)

    # --- Text input prompt support (ensuring 'B' is not consumed during text entry) ---

    def is_text_input_active(self) -> bool:
        with self._io_lock:
            return self._text_input_active

    def set_text_input_mode(
        self,
        active: bool,
        prompt: str = "> ",
        buffer_text: str = "",
        prompt_text: Optional[str] = None,
    ):
        with self._io_lock:
            self._text_input_active = bool(active)
            self._text_input_prompt = prompt_text if prompt_text is not None else prompt
            self._text_input_buffer = buffer_text
            if self._text_input_active:
                self._redraw_live_line_locked()

    def append_text_input(self, ch: str) -> str:
        with self._io_lock:
            self._text_input_buffer += ch
            if self._text_input_active:
                self._redraw_live_line_locked()
            return self._text_input_buffer

    def get_text_input_buffer(self) -> str:
        with self._io_lock:
            return self._text_input_buffer

    # --- Low-level single-owner terminal writer primitives ---

    def _safe_write_locked(self, data: str):
        if self._output_broken or not data:
            return
        stream = self._get_stream()
        try:
            if self._write_delay_seconds > 0.0:
                time.sleep(self._write_delay_seconds)
            stream.write(data)
            stream.flush()
        except BrokenPipeError:
            self._output_broken = True
        except Exception:
            self._output_broken = True

    def _format_live_footer_locked(self) -> str:
        """Return the current live status line or active text input prompt for redraw."""
        if self._text_input_active:
            return f"{self._text_input_prompt}{self._text_input_buffer}"
        return self._active_live_line

    def _redraw_live_line_locked(self):
        footer = self._format_live_footer_locked()
        if not footer:
            return
        if self._use_cursor_codes():
            self._safe_write_locked(f"\r\033[K{footer}")

    def _write_committed_block_locked(self, block_text: str):
        """Clear the live status line, write the committed block, then redraw the live status line."""
        if not block_text:
            return
        if not block_text.endswith("\n"):
            block_text += "\n"

        if self._use_cursor_codes():
            footer = self._format_live_footer_locked()
            if footer:
                self._safe_write_locked(f"\r\033[K{block_text}\r\033[K{footer}")
            else:
                self._safe_write_locked(f"\r\033[K{block_text}")
        else:
            # Redirected stdout: readable plain-text blocks without ANSI or cursor movement
            self._safe_write_locked(block_text)

    def _brain_badge_str(self) -> str:
        use_color = self._use_color()
        c_dim = DIM if use_color else ""
        c_reset = RESET if use_color else ""
        return f"{c_dim}[Brain:{self._brain_view_mode}]{c_reset}"

    # --- Non-blocking Brain Event Display Queue & Coalescing ---

    def enqueue_brain_event(self, event: BrainEvent) -> bool:
        """Non-blocking producer entry point for brain activity rendering.

        Never awaits terminal I/O. Under display backpressure:
        1. Coalesces superseded CONTEXT updates and intermediate DEEP_SEARCH progress updates first.
        2. Preserves task start/terminal states where capacity permits.
        3. Drops display events if capacity is still exhausted and tracks dropped count for
           post-recovery renderer diagnostic reporting.
        """
        # Read lock-free atomic attribute reference so producers never block on active stdout writes
        current_mode = self._brain_view_mode
        if current_mode == "off" or self._output_broken:
            return False

        with self._queue_cond:
            if self._writer_closed:
                return False

            # Under backpressure (queue full), attempt to coalesce in-queue superseded updates first
            if len(self._display_queue) >= self.max_display_queue_size:
                if self._coalesce_in_queue_locked(event):
                    self._coalesced_display_events += 1
                    self._queue_cond.notify()
                    return True
                # Could not free space via coalescing -> drop display event without blocking producer
                self._dropped_display_events += 1
                self._total_dropped_display_events += 1
                return False

            # Also coalesce duplicate pending CONTEXT updates if the latest queued item is CONTEXT
            if event.event_type == "CONTEXT":
                for idx in range(len(self._display_queue) - 1, -1, -1):
                    if self._display_queue[idx].event_type == "CONTEXT":
                        self._display_queue[idx] = event
                        self._coalesced_display_events += 1
                        self._queue_cond.notify()
                        return True

            self._display_queue.append(event)
            self._queue_cond.notify()
            return True

    def _coalesce_in_queue_locked(self, incoming: BrainEvent) -> bool:
        """Coalesce superseded CONTEXT or intermediate DEEP_SEARCH progress events when queue is full."""
        # 1. If incoming is CONTEXT and an older CONTEXT is in queue, replace it in-place
        if incoming.event_type == "CONTEXT":
            for idx in range(len(self._display_queue) - 1, -1, -1):
                if self._display_queue[idx].event_type == "CONTEXT":
                    self._display_queue[idx] = incoming
                    return True

        # 2. If incoming is DEEP_SEARCH (progress or terminal), replace an existing intermediate progress for the same task
        if incoming.event_type == "DEEP_SEARCH":
            in_task = incoming.task_id or incoming.record_id
            for idx in range(len(self._display_queue) - 1, -1, -1):
                queued = self._display_queue[idx]
                if (
                    queued.event_type == "DEEP_SEARCH"
                    and (queued.task_id or queued.record_id) == in_task
                    and str(queued.payload.get("phase") or "").lower() == "progress"
                ):
                    self._display_queue[idx] = incoming
                    return True

        # 3. Evict the oldest queued CONTEXT or intermediate DEEP_SEARCH progress to make room for higher-priority events
        in_phase = str(incoming.payload.get("phase") or "").lower()
        is_incoming_ephemeral = incoming.event_type == "CONTEXT" or (
            incoming.event_type == "DEEP_SEARCH" and in_phase == "progress"
        )
        if not is_incoming_ephemeral:
            for idx, queued in enumerate(self._display_queue):
                q_phase = str(queued.payload.get("phase") or "").lower()
                if queued.event_type == "CONTEXT" or (
                    queued.event_type == "DEEP_SEARCH" and q_phase == "progress"
                ):
                    del self._display_queue[idx]
                    self._display_queue.append(incoming)
                    return True

        # 4. If multiple CONTEXT updates exist in queue, collapse older ones
        ctx_indices = [i for i, q in enumerate(self._display_queue) if q.event_type == "CONTEXT"]
        if len(ctx_indices) >= 2:
            del self._display_queue[ctx_indices[0]]
            self._display_queue.append(incoming)
            return True

        return False

    def _brain_writer_loop(self):
        while True:
            with self._queue_cond:
                while not self._display_queue and not self._writer_closed:
                    self._queue_cond.wait(timeout=0.5)
                if not self._display_queue and self._writer_closed:
                    break
                event = self._display_queue.popleft()
                dropped_to_report = 0
                if self._dropped_display_events > 0 and len(self._display_queue) < self.max_display_queue_size // 2:
                    dropped_to_report = self._dropped_display_events
                    self._dropped_display_events = 0

            try:
                with self._io_lock:
                    mode = self._brain_view_mode
                    use_color = self._use_color()
                    cols = self._get_terminal_columns()

                    if dropped_to_report > 0 and mode != "off":
                        c_dim = DIM if use_color else ""
                        c_yellow = YELLOW if use_color else ""
                        c_reset = RESET if use_color else ""
                        diag_line = (
                            f"{c_dim}[RENDERER DIAGNOSTIC]{c_reset} {c_yellow}Dropped "
                            f"{dropped_to_report} display event(s) due to output backpressure.{c_reset}\n"
                        )
                        self._write_committed_block_locked(diag_line)

                    if mode != "off":
                        formatter = BrainBlockFormatter(use_color=use_color, max_columns=cols)
                        block = formatter.format_event(event, mode=mode)
                        if block:
                            self._write_committed_block_locked(block)
            except Exception:
                # Never allow a broken stdout destination to crash or recursively log
                pass

    def flush_brain_events(self, timeout: float = 1.0) -> bool:
        """Wait up to timeout seconds for queued brain display events to be written."""
        deadline = time.monotonic() + max(0.05, timeout)
        while time.monotonic() < deadline:
            with self._queue_lock:
                if not self._display_queue or self._output_broken:
                    break
            time.sleep(0.01)

        # If any dropped events remain unreported after queue drains, emit diagnostic now
        with self._queue_lock:
            remaining_dropped = self._dropped_display_events
            if remaining_dropped > 0 and not self._display_queue:
                self._dropped_display_events = 0
            empty = len(self._display_queue) == 0

        if remaining_dropped > 0:
            with self._io_lock:
                if self._brain_view_mode != "off" and not self._output_broken:
                    use_color = self._use_color()
                    c_dim = DIM if use_color else ""
                    c_yellow = YELLOW if use_color else ""
                    c_reset = RESET if use_color else ""
                    diag_line = (
                        f"{c_dim}[RENDERER DIAGNOSTIC]{c_reset} {c_yellow}Dropped "
                        f"{remaining_dropped} display event(s) due to output backpressure.{c_reset}\n"
                    )
                    self._write_committed_block_locked(diag_line)
        return empty

    def close(self, timeout: float = 1.0):
        """Orderly shutdown of the background display writer within a bounded deadline."""
        with self._queue_cond:
            self._writer_closed = True
            self._queue_cond.notify_all()
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=max(0.05, timeout))

    # --- Existing UI Methods (Preserved & Coordinated Through Single Output Owner) ---

    def header(self):
        try:
            from hal9000_inside import __version__
            version_str = f" v{__version__}"
        except Exception:
            version_str = ""

        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_red = RED if use_color else ""
            c_white = WHITE if use_color else ""
            c_dim = DIM if use_color else ""
            c_reset = RESET if use_color else ""

            lines = [
                f"{c_bold}{c_red}======================================================{c_reset}",
                f"{c_bold}{c_red}       HAL 9000 INSIDE - VOICE ASSISTANT{version_str}       {c_reset}",
                f"{c_bold}{c_white}  \"Good afternoon, gentlemen. I am a HAL 9000 computer.\" {c_reset}",
                f"{c_bold}{c_red}======================================================{c_reset}",
                (
                    f"{c_dim}Controls: [Space] Push-to-Talk | [M] Mute | [C] Cancel | "
                    f"[B] Brain ({self._brain_view_mode}) | [S] Sleep | [Q] Quit{c_reset}\n"
                ),
            ]
            self._write_committed_block_locked("\n".join(lines) + "\n")

    def make_gauge(self, signal: float, noise_floor: float, is_speaking: bool) -> str:
        """Create a compact mic raw input gauge showing noise vs signal power."""
        gauge_width = 8
        max_scale = max(noise_floor * 2.5, 350.0)
        filled = min(gauge_width, max(0, int((signal / max_scale) * gauge_width)))

        use_color = self._use_color()
        c_dim = DIM if use_color else ""
        c_green = GREEN if use_color else ""
        c_reset = RESET if use_color else ""

        if is_speaking:
            bar_color = c_green
            bar_chars = "■" * filled + "·" * (gauge_width - filled)
        else:
            bar_color = c_dim
            bar_chars = "—" * filled + "·" * (gauge_width - filled)

        sig_int = int(signal)
        noise_int = int(noise_floor)
        return f"{c_dim}[{c_reset}{bar_color}{bar_chars}{c_reset}{c_dim} {sig_int:3d}/{noise_int:2d}]{c_reset}"

    def update_live_status(
        self,
        signal: float,
        noise_floor: float,
        is_speaking: bool,
        text: str = "",
        extra_status: str = "",
    ):
        """Render live compact status line with gauge, emoticon, brain mode, and detected speech."""
        with self._io_lock:
            self._last_live_args = (signal, noise_floor, is_speaking, text, extra_status)
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_white = WHITE if use_color else ""
            c_green = GREEN if use_color else ""
            c_reset = RESET if use_color else ""

            gauge = self.make_gauge(signal, noise_floor, is_speaking)
            icon = self.STATUS_ICONS["VOICE_DETECTED"] if is_speaking else self.STATUS_ICONS["LISTENING"]
            badge = self._brain_badge_str()

            txt_display = ""
            if text.strip():
                clean_txt = sanitize_terminal_text(text.strip())
                txt_display = f" {c_bold}{c_white}\"{clean_txt}\"{c_reset}"
            elif extra_status:
                txt_display = f" {extra_status}"
            elif is_speaking:
                txt_display = f" {c_green}(speaking...){c_reset}"

            self._active_live_line = f"{gauge} {badge} {icon}{txt_display}"
            if self._use_cursor_codes():
                self._redraw_live_line_locked()

    def update_sleep_status(
        self,
        curiosity_done: int = 0,
        curiosity_total: int = 0,
        notes_added: int = 0,
        is_online: bool = False,
        seconds_left: Optional[float] = None,
        dream: Optional[str] = None,
    ):
        """Render sleeping single line: 😴 Sleeping · curiosity 3/10 · notes +5 · dreaming: \"...\" · offline · 12:40 left"""
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_blue = BLUE if use_color else ""
            c_magenta = MAGENTA if use_color else ""
            c_reset = RESET if use_color else ""

            conn_str = "online" if is_online else "offline"
            if seconds_left is not None and seconds_left >= 0:
                m = int(seconds_left // 60)
                s = int(seconds_left % 60)
                time_str = f" · {m:02d}:{s:02d} left"
            else:
                time_str = ""

            dream_str = ""
            if dream:
                clean_dream = sanitize_terminal_text(" ".join(dream.split()).strip())
                if clean_dream.startswith("Discovery regarding '"):
                    clean_dream = clean_dream[21:].split("'")[0]

                term_cols = self._get_terminal_columns()
                if term_cols > 45:
                    prefix_plain = f"😴 Sleeping · curiosity {curiosity_done}/{curiosity_total} · notes +{notes_added}"
                    suffix_plain = f" · {conn_str}{time_str}"
                    max_dream_chars = max(16, term_cols - len(prefix_plain) - len(suffix_plain) - 19)
                    if len(clean_dream) > max_dream_chars:
                        clean_dream = clean_dream[: max_dream_chars - 1].rstrip() + "…"

                dream_str = f" · {c_magenta}dreaming: \"{clean_dream}\"{c_reset}"

            content = (
                f"😴 {c_bold}{c_blue}Sleeping{c_reset} · curiosity {curiosity_done}/{curiosity_total} "
                f"· notes +{notes_added}{dream_str} · {conn_str}{time_str}"
            )
            self._active_live_line = content
            if self._use_cursor_codes():
                self._safe_write_locked(f"\r\033[K{content}")
            else:
                self._safe_write_locked(f"{content}\n")

    def set_state(self, state: str, detail: str = ""):
        """Update status emoticon when state changes (THINKING, RESPONDING, ERROR, SLEEPING, MUTED, PTT)."""
        with self._io_lock:
            self.current_state = state.upper()
            self._last_live_args = None
            use_color = self._use_color()
            c_yellow = YELLOW if use_color else ""
            c_cyan = CYAN if use_color else ""
            c_red = RED if use_color else ""
            c_blue = BLUE if use_color else ""
            c_green = GREEN if use_color else ""
            c_reset = RESET if use_color else ""

            icon = self.STATUS_ICONS.get(self.current_state, "●")
            badge = self._brain_badge_str()
            clean_detail = sanitize_terminal_text(detail) if detail else ""

            if self.current_state == "THINKING":
                status_desc = f"{c_yellow}Thinking...{c_reset}"
            elif self.current_state in ("RESPONDING", "SPEAKING"):
                icon = self.STATUS_ICONS["RESPONDING"]
                status_desc = f"{c_cyan}Responding...{c_reset}"
            elif self.current_state == "ERROR":
                icon = self.STATUS_ICONS["ERROR"]
                status_desc = f"{c_red}Error: {clean_detail}{c_reset}"
            elif self.current_state == "SLEEPING":
                icon = self.STATUS_ICONS["SLEEPING"]
                status_desc = f"{c_blue}Sleeping...{c_reset}"
            elif self.current_state == "MUTED":
                icon = self.STATUS_ICONS["MUTED"]
                status_desc = f"{c_yellow}Muted (press [M] to unmute){c_reset}"
            elif self.current_state == "PTT":
                icon = self.STATUS_ICONS["PTT"]
                status_desc = f"{c_green}Push-to-Talk (listening... press [Space] to finish){c_reset}"
            else:
                status_desc = clean_detail

            self._active_live_line = f"[        --/--] {badge} {icon} {status_desc}".rstrip()
            if self._use_cursor_codes():
                self._redraw_live_line_locked()

        if self.on_state_change is not None:
            try:
                self.on_state_change(self.current_state, detail)
            except Exception:
                pass

    def show_committed_user(self, text: str):
        """Finalize user utterance on a permanent clean line above the live status line."""
        clean_text = sanitize_terminal_text(text.strip())
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_white = WHITE if use_color else ""
            c_reset = RESET if use_color else ""
            icon = self.STATUS_ICONS["VOICE_DETECTED"]
            self._write_committed_block_locked(f"{icon} {c_bold}{c_white}User:{c_reset} {clean_text}\n")

        if self.on_dialogue is not None:
            try:
                self.on_dialogue("user", clean_text)
            except Exception:
                pass

    def show_hal_reply(self, text: str):
        """Display HAL response cleanly on a committed line above the live status line."""
        clean_text = sanitize_terminal_text(text.strip())
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_red = RED if use_color else ""
            c_reset = RESET if use_color else ""
            icon = self.STATUS_ICONS["RESPONDING"]
            self._write_committed_block_locked(f"{icon} {c_bold}{c_red}HAL 9000:{c_reset} {clean_text}\n")

        if self.on_dialogue is not None:
            try:
                self.on_dialogue("assistant", clean_text)
            except Exception:
                pass

    def show_progress(self, step: int, total_steps: int, description: str = ""):
        """Render a single-line loading progress bar during initialization without text."""
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_cyan = CYAN if use_color else ""
            c_green = GREEN if use_color else ""
            c_dim = DIM if use_color else ""
            c_reset = RESET if use_color else ""

            bar_len = 24
            ratio = max(0.0, min(1.0, step / float(total_steps)))
            filled = int(ratio * bar_len)
            bar = "█" * filled + "░" * (bar_len - filled)
            pct = int(ratio * 100)

            self._progress_active = True
            if self._use_cursor_codes():
                bar_line = f"\r\033[K{c_bold}{c_cyan}Initializing HAL 9000 [{bar}] {pct:3d}%{c_reset} {c_dim}({step}/{total_steps}){c_reset}"
                self._safe_write_locked(bar_line)
                if step >= total_steps:
                    self._progress_active = False
                    self._safe_write_locked(f"\r\033[K{c_bold}{c_green}✔ HAL 9000 ready.{c_reset}\n\n")
            else:
                if step >= total_steps:
                    self._progress_active = False
                    self._safe_write_locked("✔ HAL 9000 ready.\n\n")

    def show_warning(self, message: str):
        """Prints warning line nicely without breaking layout."""
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_yellow = YELLOW if use_color else ""
            c_reset = RESET if use_color else ""
            icon = self.STATUS_ICONS.get("ERROR", "⚠️ ")
            clean_msg = sanitize_terminal_text(message)
            self._write_committed_block_locked(f"{icon} {c_bold}{c_yellow}Warning:{c_reset} {clean_msg}\n")

    def show_error(self, message: str):
        """Prints error line."""
        with self._io_lock:
            use_color = self._use_color()
            c_bold = BOLD if use_color else ""
            c_red = RED if use_color else ""
            c_reset = RESET if use_color else ""
            icon = self.STATUS_ICONS["ERROR"]
            clean_msg = sanitize_terminal_text(message)
            self._write_committed_block_locked(f"{icon} {c_bold}{c_red}Error:{c_reset} {clean_msg}\n")

    def show_info(self, message: str):
        """Prints diagnostic info."""
        with self._io_lock:
            if not self._progress_active:
                use_color = self._use_color()
                c_dim = DIM if use_color else ""
                c_reset = RESET if use_color else ""
                clean_msg = sanitize_terminal_text(message)
                self._write_committed_block_locked(f"{c_dim}[INFO] {clean_msg}{c_reset}\n")

    def restore(self):
        """Restores terminal cursor and state and flushes background writer."""
        self.flush_brain_events(timeout=0.5)
        self.close(timeout=0.5)
        with self._io_lock:
            self._active_live_line = ""
            if self._use_cursor_codes():
                use_color = self._use_color()
                c_reset = RESET if use_color else ""
                self._safe_write_locked(f"\r\033[K{c_reset}\n")
