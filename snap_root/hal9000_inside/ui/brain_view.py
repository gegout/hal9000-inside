"""Practical brain activity event bus, formatter, sanitizer, redactor, and JSONL logger.

Provides:
- Canonical structured `BrainEvent` records subscribed to internal cognitive sources of truth:
  * SECOND_THOUGHT (`SecondThoughtController` / `MemoryStore.internal_assessments`)
  * DEEP_SEARCH (`TaskLedger` search lifecycle: start, 10s-throttled intermediate progress, terminal)
  * FINDINGS (`TaskLedger` / `SecondThoughtController` research findings with deduplicated URLs)
  * CONTEXT (`ContextSummaryManager` `local_context` and `remote_context` snapshots on change)
  * REFLECTION (`SleepManager` self-model tunable changes: before/proposed/after/applied + consolidation counts)
  * SLEEP (`SleepManager` enter/leave, scheduled vs completed jobs, budget consumed with units)
- Deterministic redaction of credentials, bearer tokens, API keys, and URL secrets.
- Terminal control sequence and fake-heading escaping (`sanitize_terminal_text`).
- Append-only JSONL logger (`BrainJsonlLogger`) with bounded handoff queue, `0o600` permissions,
  incomplete trailing line recovery after crash, sequence gap reporting, and bounded shutdown flush.
- Display formatter (`BrainBlockFormatter`) for `compact` and `full` modes, respecting TTY,
  redirected stdout, `NO_COLOR`, and terminal column widths.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import shutil
import stat
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BRAIN_SCHEMA_VERSION = "1.0"
VALID_BRAIN_VIEW_MODES = ("compact", "full", "off")
BRAIN_VIEW_CYCLE_ORDER = ("compact", "full", "off")

BRAIN_EVENT_TYPES = (
    "SECOND_THOUGHT",
    "DEEP_SEARCH",
    "FINDINGS",
    "CONTEXT",
    "REFLECTION",
    "SLEEP",
)

# ANSI styling constants (only emitted when color is enabled on an interactive terminal)
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_BLUE = "\033[34m"
ANSI_MAGENTA = "\033[35m"
ANSI_CYAN = "\033[36m"
ANSI_WHITE = "\033[37m"

# Regexes for terminal control sequence stripping
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_SINGLE_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Regexes for raw reasoning / hidden chain-of-thought blocks that must never be exposed
_RAW_REASONING_BLOCK_RE = re.compile(
    r"<(think|thinking|reasoning|analysis|scratchpad)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_REASONING_RE = re.compile(
    r"<(think|thinking|reasoning|analysis|scratchpad)\b[^>]*>.*$",
    re.IGNORECASE | re.DOTALL,
)
_CONTROL_TOKENS_RE = re.compile(
    r"(?:<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|/no_think\b|/think\b)",
    re.IGNORECASE,
)

# Regexes for credential and secret redaction
_OPENROUTER_KEY_RE = re.compile(r"\bsk-or-v1-[A-Za-z0-9_\-]{8,}\b")
_GENERIC_SK_KEY_RE = re.compile(r"\b(?:sk|pk|rk|ak)-[A-Za-z0-9_\-]{12,}\b")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9_\-\.~+/]+=*")
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+:[^/\s@]+)@")
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_key|apikey|access_token|auth_token|token|secret|password|key|sig|signature)=)([^&#\s]+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b((?:openrouter_api_key|api_key|apikey|access_token|refresh_token|auth_token|client_secret|secret_key|private_key|password|passwd|authorization)\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)(['\"]?)"
)
_SENSITIVE_DICT_KEYS = frozenset({
    "api_key",
    "apikey",
    "openrouter_api_key",
    "token",
    "access_token",
    "refresh_token",
    "auth_token",
    "secret",
    "client_secret",
    "secret_key",
    "private_key",
    "password",
    "passwd",
    "credential",
    "credentials",
    "authorization",
    "cookie",
    "set-cookie",
})


def strip_raw_reasoning(text: str) -> str:
    """Remove any raw chain-of-thought, model analysis tags, or control tokens."""
    if not text:
        return ""
    cleaned = _RAW_REASONING_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_REASONING_RE.sub("", cleaned)
    cleaned = _CONTROL_TOKENS_RE.sub("", cleaned)
    return cleaned.strip()


def redact_sensitive_text(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Redact credentials, API keys, bearer tokens, and URL secrets from text."""
    if not text:
        return ""
    out = strip_raw_reasoning(str(text))
    out = _OPENROUTER_KEY_RE.sub("[REDACTED]", out)
    out = _GENERIC_SK_KEY_RE.sub("[REDACTED]", out)
    out = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", out)
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _URL_QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    out = _KV_SECRET_RE.sub(r"\1[REDACTED]\3", out)
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6 and secret in out:
                out = out.replace(secret, "[REDACTED]")
    return out


def sanitize_terminal_text(text: str, single_line: bool = True) -> str:
    """Escape/strip terminal control sequences, cursor commands, and fake brain headings."""
    if not text:
        return ""
    out = str(text)
    # Strip ANSI CSI, OSC, and 2-byte ESC sequences
    out = _ANSI_OSC_RE.sub("", out)
    out = _ANSI_CSI_RE.sub("", out)
    out = _ANSI_SINGLE_RE.sub("", out)
    out = out.replace("\x1b", "")
    # Replace carriage returns so external text cannot overwrite terminal lines
    out = out.replace("\r\n", "\n").replace("\r", " ")
    # Strip C0/C1 control characters (except \n and \t before normalization)
    out = _CONTROL_CHARS_RE.sub("", out)
    out = out.replace("\t", " ")
    # Prevent external content from injecting misleading extra 🧠 headings
    out = out.replace("🧠", "[brain-icon]")
    if single_line:
        out = " ".join(out.split())
    else:
        lines = [" ".join(line.split()) for line in out.split("\n")]
        out = "\n".join(line for line in lines if line)
    return out


def sanitize_and_redact_value(
    value: Any,
    extra_secrets: Optional[List[str]] = None,
    key_name: Optional[str] = None,
) -> Any:
    """Recursively redact sensitive fields and strip terminal controls/reasoning from payloads."""
    if key_name and key_name.lower().strip() in _SENSITIVE_DICT_KEYS:
        return "[REDACTED]"
    # Never allow raw reasoning keys in payloads
    if key_name and key_name.lower().strip() in (
        "raw_reasoning",
        "chain_of_thought",
        "cot",
        "internal_prompt",
        "system_prompt",
        "analysis_tokens",
        "thinking",
    ):
        return "[OMITTED_INTERNAL]"

    if isinstance(value, str):
        redacted = redact_sensitive_text(value, extra_secrets=extra_secrets)
        return sanitize_terminal_text(redacted, single_line=True)
    if isinstance(value, dict):
        cleaned_dict: Dict[str, Any] = {}
        for k, v in value.items():
            k_str = sanitize_terminal_text(str(k), single_line=True)
            cleaned_dict[k_str] = sanitize_and_redact_value(
                v, extra_secrets=extra_secrets, key_name=k_str
            )
        return cleaned_dict
    if isinstance(value, (list, tuple)):
        return [
            sanitize_and_redact_value(item, extra_secrets=extra_secrets, key_name=key_name)
            for item in value
        ]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_terminal_text(
        redact_sensitive_text(str(value), extra_secrets=extra_secrets),
        single_line=True,
    )


def deduplicate_urls(urls: List[str], extra_secrets: Optional[List[str]] = None) -> List[str]:
    """Deduplicate evidence URLs within a block while preserving order and sanitizing/redacting."""
    seen = set()
    result: List[str] = []
    for raw_url in urls:
        if not raw_url or not isinstance(raw_url, str):
            continue
        cleaned = sanitize_terminal_text(
            redact_sensitive_text(raw_url.strip(), extra_secrets=extra_secrets),
            single_line=True,
        )
        if not cleaned:
            continue
        norm = cleaned[:-1] if (cleaned.endswith("/") and cleaned.count("/") >= 3) else cleaned
        if norm in seen:
            continue
        seen.add(norm)
        result.append(norm)
    return result


@dataclass
class BrainEvent:
    """Canonical structured cognitive event originating from a committed internal record."""

    event_type: str
    payload: Dict[str, Any]
    turn_id: Optional[str] = None
    task_id: Optional[str] = None
    record_id: Optional[str] = None
    schema_version: str = BRAIN_SCHEMA_VERSION
    event_id: str = field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:12]}")
    sequence: int = 0
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="milliseconds"
        )
    )
    monotonic_ns: int = field(default_factory=time.monotonic_ns)

    def to_jsonl_dict(self) -> Dict[str, Any]:
        """Serialize to canonical JSONL dictionary."""
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "turn_id": self.turn_id,
            "task_id": self.task_id,
            "record_id": self.record_id,
            "payload": self.payload,
        }


class BrainJsonlLogger:
    """Non-blocking append-only JSONL logger for canonical brain events (`--brain-log`).

    Features:
    - Receives canonical redacted events before display mode filtering, cadence limits, or coalescing.
    - Dedicated bounded queue and single background writer thread so foreground never blocks on disk I/O.
    - Creates new log files with restrictive `0o600` permissions.
    - Detects and handles an incomplete trailing line after a prior crash on startup.
    - Tracks sequence numbers and explicitly records missing sequence ranges (`LOG_DIAGNOSTIC`)
      if queue saturation or write errors cause event loss.
    - Flushes accepted events on shutdown within a bounded deadline.
    """

    def __init__(
        self,
        log_path: str,
        max_queue_size: int = 256,
        session_boot_id: Optional[str] = None,
        error_callback: Optional[Callable[[str], None]] = None,
        write_hook: Optional[Callable[[str], None]] = None,
    ):
        self.log_path = os.path.abspath(os.path.expanduser(log_path))
        self.max_queue_size = max(8, int(max_queue_size))
        self.session_boot_id = session_boot_id or f"boot-{uuid.uuid4().hex[:8]}"
        self._error_callback = error_callback
        self._write_hook = write_hook

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: Deque[Dict[str, Any]] = deque()
        self._closed = False
        self._disabled = False
        self.init_error: Optional[str] = None
        self.recovered_incomplete_trailing_line: bool = False
        self._recovered_trailing_bytes: int = 0

        # Sequence tracking for gap detection
        self._dropped_first_seq: Optional[int] = None
        self._dropped_last_seq: Optional[int] = None
        self._dropped_count: int = 0
        self._total_written: int = 0
        self._reported_io_error: bool = False
        self._file_handle = None

        self._prepare_log_file()
        self._writer_thread: Optional[threading.Thread] = None
        if not self._disabled:
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="hal9000-brain-jsonl-writer",
                daemon=True,
            )
            self._writer_thread.start()

    def _report_error(self, msg: str):
        try:
            sys.stderr.write(f"[BRAIN-LOG WARNING] {msg}\n")
            sys.stderr.flush()
        except Exception:
            pass
        if self._error_callback:
            try:
                self._error_callback(msg)
            except Exception:
                pass

    def _check_snap_confinement(self, target_path: str) -> Optional[str]:
        """Check whether snap confinement restricts writing to target_path."""
        snap_env = os.environ.get("SNAP")
        if not snap_env:
            return None
        allowed_prefixes = [
            os.environ.get("SNAP_USER_COMMON", ""),
            os.environ.get("SNAP_USER_DATA", ""),
            os.environ.get("SNAP_COMMON", ""),
            os.environ.get("SNAP_DATA", ""),
            os.path.expanduser("~"),
            "/tmp",
        ]
        allowed_prefixes = [os.path.abspath(p) for p in allowed_prefixes if p]
        if not any(target_path.startswith(prefix) for prefix in allowed_prefixes):
            return (
                f"Path '{target_path}' may be outside writable Snap confinement directories "
                f"(prefer SNAP_USER_COMMON or $HOME)."
            )
        return None

    def _prepare_log_file(self):
        """Open/create the JSONL file with 0o600 permissions and recover incomplete trailing lines."""
        snap_note = self._check_snap_confinement(self.log_path)
        try:
            parent_dir = os.path.dirname(self.log_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True, mode=0o700)

            file_existed = os.path.exists(self.log_path)
            if file_existed and os.path.getsize(self.log_path) > 0:
                self._inspect_and_recover_trailing_line()

            fd = os.open(
                self.log_path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
            except Exception:
                pass
            self._file_handle = os.fdopen(fd, "a", encoding="utf-8")

            if self.recovered_incomplete_trailing_line:
                diag_record = {
                    "schema_version": BRAIN_SCHEMA_VERSION,
                    "event_id": f"evt-{uuid.uuid4().hex[:12]}",
                    "sequence": 0,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                        timespec="milliseconds"
                    ),
                    "event_type": "LOG_DIAGNOSTIC",
                    "turn_id": None,
                    "task_id": None,
                    "record_id": self.session_boot_id,
                    "payload": {
                        "diagnostic": "recovered_incomplete_trailing_line",
                        "truncated_bytes": self._recovered_trailing_bytes,
                        "session_boot_id": self.session_boot_id,
                    },
                }
                self._queue.append(diag_record)
        except Exception as e:
            self._disabled = True
            err_detail = f"Cannot open brain JSONL log at '{self.log_path}': {e}"
            if snap_note:
                err_detail = f"{err_detail} ({snap_note})"
            self.init_error = err_detail
            self._report_error(err_detail)

    def _inspect_and_recover_trailing_line(self):
        """Detect an incomplete or corrupted trailing line from an unclean shutdown and truncate it."""
        with open(self.log_path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return
            # Read up to the last 64 KB to locate the final line
            read_len = min(size, 65536)
            f.seek(size - read_len)
            tail = f.read(read_len)

            ends_with_nl = tail.endswith(b"\n")
            if ends_with_nl:
                trimmed = tail[:-1]
                last_nl_idx = trimmed.rfind(b"\n")
                last_line_bytes = trimmed[last_nl_idx + 1 :] if last_nl_idx >= 0 else trimmed
                line_start_offset = (size - read_len) + (last_nl_idx + 1 if last_nl_idx >= 0 else 0)
            else:
                last_nl_idx = tail.rfind(b"\n")
                last_line_bytes = tail[last_nl_idx + 1 :] if last_nl_idx >= 0 else tail
                line_start_offset = (size - read_len) + (last_nl_idx + 1 if last_nl_idx >= 0 else 0)

            is_valid_json = False
            if ends_with_nl and last_line_bytes.strip():
                try:
                    parsed = json.loads(last_line_bytes.decode("utf-8"))
                    if isinstance(parsed, dict) and "schema_version" in parsed and "event_type" in parsed:
                        is_valid_json = True
                except Exception:
                    is_valid_json = False
            elif ends_with_nl and not last_line_bytes.strip():
                is_valid_json = True

            if not is_valid_json:
                # Truncate the incomplete/corrupted trailing line cleanly at the previous newline boundary
                f.seek(line_start_offset)
                f.truncate()
                f.flush()
                self.recovered_incomplete_trailing_line = True
                self._recovered_trailing_bytes = size - line_start_offset

    def enqueue(self, event: BrainEvent) -> bool:
        """Non-blocking enqueue of a canonical redacted BrainEvent."""
        if self._disabled:
            return False
        record = event.to_jsonl_dict()
        with self._cond:
            if self._closed or self._disabled:
                return False
            if len(self._queue) >= self.max_queue_size:
                if self._dropped_first_seq is None:
                    self._dropped_first_seq = event.sequence
                self._dropped_last_seq = event.sequence
                self._dropped_count += 1
                return False

            # If we previously dropped events and now have room for both the gap diagnostic and the new event
            if self._dropped_count > 0 and len(self._queue) + 1 < self.max_queue_size:
                gap_record = {
                    "schema_version": BRAIN_SCHEMA_VERSION,
                    "event_id": f"evt-{uuid.uuid4().hex[:12]}",
                    "sequence": event.sequence,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                        timespec="milliseconds"
                    ),
                    "event_type": "LOG_DIAGNOSTIC",
                    "turn_id": None,
                    "task_id": None,
                    "record_id": self.session_boot_id,
                    "payload": {
                        "diagnostic": "sequence_gap_detected",
                        "missing_sequence_start": self._dropped_first_seq,
                        "missing_sequence_end": self._dropped_last_seq,
                        "dropped_events": self._dropped_count,
                        "reason": "log_queue_backpressure_or_io_error",
                    },
                }
                self._queue.append(gap_record)
                self._dropped_first_seq = None
                self._dropped_last_seq = None
                self._dropped_count = 0

            self._queue.append(record)
            self._cond.notify()
            return True

    def _writer_loop(self):
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait(timeout=0.5)
                if not self._queue and self._closed:
                    break
                record = self._queue.popleft()

            try:
                line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                if self._write_hook is not None:
                    self._write_hook(line)
                if self._file_handle is not None:
                    self._file_handle.write(line)
                    self._file_handle.flush()
                with self._lock:
                    self._total_written += 1
                    self._reported_io_error = False
            except Exception as e:
                seq = record.get("sequence", 0)
                with self._lock:
                    if isinstance(seq, int) and seq > 0:
                        if self._dropped_first_seq is None:
                            self._dropped_first_seq = seq
                        self._dropped_last_seq = seq
                        self._dropped_count += 1
                    should_report = not self._reported_io_error
                    self._reported_io_error = True
                if should_report:
                    self._report_error(
                        f"Failed writing brain event seq={seq} to '{self.log_path}': {e}"
                    )

    def flush(self, timeout: float = 1.0) -> bool:
        """Wait up to timeout seconds for queued events to be written."""
        deadline = time.monotonic() + max(0.05, timeout)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._queue or self._disabled:
                    return True
            time.sleep(0.01)
        with self._lock:
            return len(self._queue) == 0

    def close(self, timeout: float = 1.5):
        """Flush accepted events within a bounded deadline and close the file handle."""
        with self._cond:
            if self._closed:
                return
            if self._dropped_count > 0 and len(self._queue) < self.max_queue_size:
                gap_record = {
                    "schema_version": BRAIN_SCHEMA_VERSION,
                    "event_id": f"evt-{uuid.uuid4().hex[:12]}",
                    "sequence": self._dropped_last_seq or 0,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                        timespec="milliseconds"
                    ),
                    "event_type": "LOG_DIAGNOSTIC",
                    "turn_id": None,
                    "task_id": None,
                    "record_id": self.session_boot_id,
                    "payload": {
                        "diagnostic": "sequence_gap_detected",
                        "missing_sequence_start": self._dropped_first_seq,
                        "missing_sequence_end": self._dropped_last_seq,
                        "dropped_events": self._dropped_count,
                        "reason": "shutdown_with_dropped_events",
                    },
                }
                self._queue.append(gap_record)
                self._dropped_count = 0
            self._closed = True
            self._cond.notify_all()

        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=max(0.05, timeout))

        try:
            if self._file_handle is not None and (
                self._writer_thread is None or not self._writer_thread.is_alive()
            ):
                self._file_handle.flush()
                self._file_handle.close()
        except Exception:
            pass


class BrainBlockFormatter:
    """Deterministic formatter turning canonical `BrainEvent` records into compact/full stdout blocks.

    Rules:
    - Never calls a model or generates summaries.
    - Every displayed factual value originates from its referenced stored record.
    - If a field is absent, omits it or labels it `unavailable`.
    - Escapes terminal control sequences and redacts credentials before output.
    - Respects `use_color` (`isatty()` and not `NO_COLOR`) and terminal column widths.
    """

    HEADING_LABELS = {
        "SECOND_THOUGHT": "SECOND THOUGHT",
        "DEEP_SEARCH": "DEEP SEARCH",
        "FINDINGS": "FINDINGS",
        "CONTEXT": "CONTEXT",
        "REFLECTION": "REFLECTION",
        "SLEEP": "SLEEP",
    }

    def __init__(self, use_color: bool = True, max_columns: Optional[int] = None):
        self.use_color = use_color
        self.max_columns = max_columns

    def _get_columns(self) -> int:
        if self.max_columns is not None and self.max_columns > 0:
            return self.max_columns
        try:
            return max(40, shutil.get_terminal_size(fallback=(100, 24)).columns)
        except Exception:
            return 100

    def _wrap_indented(self, label: str, value: str, indent: str = "  ") -> List[str]:
        """Wrap long text cleanly to terminal width while preserving Unicode characters."""
        cols = max(40, self._get_columns())
        prefix_plain = f"{indent}{label}: " if label else indent
        avail = max(20, cols - len(prefix_plain))

        words = value.split(" ")
        if not words:
            return [f"{prefix_plain}unavailable"]

        lines: List[str] = []
        current: List[str] = []
        current_len = 0
        cont_indent = indent + "  "

        for word in words:
            w_len = len(word)
            if not current:
                if w_len > avail:
                    # Break very long unspaced token (e.g. long URL) cleanly only if narrower than cols
                    lines.append(f"{prefix_plain if not lines else cont_indent}{word}")
                else:
                    current.append(word)
                    current_len = w_len
            elif current_len + 1 + w_len <= avail:
                current.append(word)
                current_len += 1 + w_len
            else:
                line_prefix = prefix_plain if not lines else cont_indent
                lines.append(f"{line_prefix}{' '.join(current)}")
                current = [word]
                current_len = w_len
                avail = max(20, cols - len(cont_indent))

        if current:
            line_prefix = prefix_plain if not lines else cont_indent
            lines.append(f"{line_prefix}{' '.join(current)}")
        return lines

    def _format_time_short(self, iso_ts: str) -> str:
        if not iso_ts:
            return "--:--:--"
        try:
            dt = datetime.datetime.fromisoformat(iso_ts)
            return dt.strftime("%H:%M:%S")
        except Exception:
            if "T" in iso_ts:
                return iso_ts.split("T", 1)[1][:8]
            return iso_ts[:8]

    def format_event(self, event: BrainEvent, mode: str = "compact") -> str:
        """Render a single `BrainEvent` into a complete multi-line stdout block."""
        if mode == "off":
            return ""

        full_mode = mode == "full"
        c_bold = ANSI_BOLD if self.use_color else ""
        c_dim = ANSI_DIM if self.use_color else ""
        c_cyan = ANSI_CYAN if self.use_color else ""
        c_magenta = ANSI_MAGENTA if self.use_color else ""
        c_yellow = ANSI_YELLOW if self.use_color else ""
        c_green = ANSI_GREEN if self.use_color else ""
        c_blue = ANSI_BLUE if self.use_color else ""
        c_reset = ANSI_RESET if self.use_color else ""

        heading_color = {
            "SECOND_THOUGHT": c_magenta,
            "DEEP_SEARCH": c_cyan,
            "FINDINGS": c_green,
            "CONTEXT": c_blue,
            "REFLECTION": c_yellow,
            "SLEEP": c_blue,
        }.get(event.event_type, c_cyan)

        heading_title = self.HEADING_LABELS.get(event.event_type, event.event_type)
        ts_short = self._format_time_short(event.timestamp)

        id_tags: List[str] = []
        if event.turn_id:
            id_tags.append(f"turn={sanitize_terminal_text(str(event.turn_id))}")
        if event.task_id:
            id_tags.append(f"task={sanitize_terminal_text(str(event.task_id))}")
        if event.record_id and (full_mode or not id_tags):
            id_tags.append(f"rec={sanitize_terminal_text(str(event.record_id))}")
        elif event.record_id and not full_mode:
            id_tags.append(f"rec={sanitize_terminal_text(str(event.record_id))}")
        if full_mode and event.event_id:
            id_tags.append(f"evt={sanitize_terminal_text(str(event.event_id))}")

        ids_str = f" [{', '.join(id_tags)}]" if id_tags else ""
        header_line = (
            f"{c_dim}[{ts_short}]{c_reset} 🧠 {c_bold}{heading_color}{heading_title}{c_reset}"
            f"{c_dim}{ids_str}{c_reset}"
        )

        body_lines: List[str] = []
        p = event.payload or {}

        if event.event_type == "SECOND_THOUGHT":
            decision = p.get("decision") or "unavailable"
            uncertainty = p.get("uncertainty")
            confidence = p.get("confidence")
            if isinstance(uncertainty, (int, float)):
                unc_str = f"{float(uncertainty):.2f}"
                if isinstance(confidence, (int, float)):
                    unc_str += f" (confidence={float(confidence):.2f})"
            else:
                unc_str = "unavailable"
            action = p.get("intended_action") or "unavailable"
            summary = p.get("summary") or p.get("reason") or "unavailable"

            body_lines.append(f"  decision: {decision} | uncertainty: {unc_str} | next: {action}")
            body_lines.extend(self._wrap_indented("summary", str(summary)))
            if full_mode:
                needs_res = p.get("needs_research")
                delivery_state = p.get("delivery_decision") or p.get("delivery_state")
                meta_items = []
                if needs_res is not None:
                    meta_items.append(f"needs_research={bool(needs_res)}")
                if delivery_state:
                    meta_items.append(f"delivery={delivery_state}")
                if p.get("duration_ms") is not None:
                    meta_items.append(f"duration={float(p['duration_ms']):.0f}ms")
                if meta_items:
                    body_lines.append(f"  details: {', '.join(meta_items)}")

        elif event.event_type == "DEEP_SEARCH":
            objective = p.get("objective") or "unavailable"
            phase = p.get("phase") or p.get("status") or "unavailable"
            progress = p.get("progress") or "unavailable"
            sources = p.get("sources_checked")
            if isinstance(sources, list) and sources:
                sources_str = ", ".join(str(s) for s in sources)
            elif isinstance(sources, str) and sources:
                sources_str = sources
            else:
                sources_str = "none yet"

            body_lines.extend(self._wrap_indented("objective", str(objective)))
            body_lines.extend(
                self._wrap_indented("status", f"{phase} — {progress} (sources: {sources_str})")
            )
            if full_mode:
                tools = p.get("tools") or p.get("required_tools")
                transition = p.get("transition")
                dur_ms = p.get("duration_ms")
                coalesced = p.get("coalesced_updates")
                extra = []
                if tools:
                    t_str = ", ".join(str(t) for t in tools) if isinstance(tools, list) else str(tools)
                    extra.append(f"tools=[{t_str}]")
                if transition:
                    extra.append(f"transition={transition}")
                if dur_ms is not None:
                    extra.append(f"duration={float(dur_ms):.0f}ms")
                if coalesced:
                    extra.append(f"coalesced={int(coalesced)}")
                if extra:
                    body_lines.append(f"  trace: {', '.join(extra)}")

        elif event.event_type == "FINDINGS":
            status = p.get("status") or p.get("execution_status") or "unavailable"
            delivery = p.get("delivery_status")
            status_line = f"{status}" + (f" (delivery={delivery})" if delivery else "")
            results = p.get("results") or p.get("summary") or "unavailable"
            unresolved = p.get("unresolved") or p.get("limitations") or "none"
            raw_urls = p.get("evidence_urls") or []
            urls = deduplicate_urls(raw_urls if isinstance(raw_urls, list) else [str(raw_urls)])

            body_lines.append(f"  status: {status_line}")
            body_lines.extend(self._wrap_indented("results", str(results)))
            if urls:
                body_lines.append(f"  evidence ({len(urls)}):")
                for u in urls:
                    body_lines.append(f"    - {u}")
            else:
                body_lines.append("  evidence: none")
            body_lines.extend(self._wrap_indented("unresolved", str(unresolved)))

            if full_mode:
                refs = p.get("evidence_refs") or []
                dur_ms = p.get("duration_ms")
                if dur_ms is not None:
                    body_lines.append(f"  duration: {float(dur_ms):.0f}ms")
                if isinstance(refs, list) and refs:
                    body_lines.append(f"  references ({len(refs)}):")
                    for ref in refs[:5]:
                        if isinstance(ref, dict):
                            src = ref.get("source", "unknown")
                            q = ref.get("query", "")
                            title = ref.get("title", "")
                            body_lines.append(f"    * [{src}] query=\"{q}\" title=\"{title}\"")

        elif event.event_type == "CONTEXT":
            # Preserve the exact <=64-token snapshot text without regenerating or truncating
            changed_kind = p.get("changed_kind") or "both"
            local_text = p.get("local_context")
            local_tokens = p.get("local_tokens")
            remote_text = p.get("remote_context")
            remote_tokens = p.get("remote_tokens")

            local_label = (
                f"local_context ({local_tokens} tok)"
                if local_tokens is not None
                else "local_context"
            )
            remote_label = (
                f"remote_context ({remote_tokens} tok)"
                if remote_tokens is not None
                else "remote_context"
            )

            body_lines.append(
                f"  {local_label}: {local_text if local_text else 'unavailable'}"
            )
            body_lines.append(
                f"  {remote_label}: {remote_text if remote_text else 'unavailable'}"
            )
            if full_mode:
                src_turn = p.get("source_turn_id") or event.turn_id or "unavailable"
                body_lines.append(f"  updated: {changed_kind} | source_turn={src_turn}")

        elif event.event_type == "REFLECTION":
            changes = p.get("tunable_changes") or []
            consolidation = p.get("consolidation_counts") or {}

            if isinstance(changes, list) and changes:
                for ch in changes:
                    if not isinstance(ch, dict):
                        continue
                    param = ch.get("parameter", "unknown")
                    before_v = ch.get("before", "unavailable")
                    proposed_v = ch.get("proposed", ch.get("after", "unavailable"))
                    after_v = ch.get("after", "unavailable")
                    applied = bool(ch.get("applied", False))
                    state_tag = "APPLIED" if applied else "PROPOSED (unchanged)"
                    reason = ch.get("reason") or "unavailable"
                    body_lines.append(
                        f"  tunable {param}: before={before_v} -> proposed={proposed_v} -> after={after_v} [{state_tag}]"
                    )
                    if full_mode or applied or proposed_v != before_v:
                        body_lines.extend(
                            self._wrap_indented(f"{param} reason", str(reason))
                        )
            else:
                body_lines.append("  tunable_changes: none")

            if isinstance(consolidation, dict) and consolidation:
                inspected = consolidation.get("memories_inspected", 0)
                merged = consolidation.get("duplicates_merged", 0)
                contradictions = consolidation.get("contradictions_lowered", 0)
                deactivated = consolidation.get("stale_deactivated", 0)
                summaries = consolidation.get("summaries_written", 0)
                body_lines.append(
                    f"  consolidation counts: inspected={inspected}, merged={merged}, "
                    f"contradictions_lowered={contradictions}, stale_deactivated={deactivated}, "
                    f"summaries_written={summaries}"
                )
            else:
                body_lines.append("  consolidation counts: unavailable")

            if full_mode and p.get("telemetry_window"):
                tw = p["telemetry_window"]
                if isinstance(tw, dict):
                    body_lines.append(
                        f"  telemetry_window: turns={tw.get('turns_analyzed', 0)}, "
                        f"errors={tw.get('total_errors', 0)}, tool_calls={tw.get('total_tools', 0)}"
                    )

        elif event.event_type == "SLEEP":
            phase = p.get("phase") or "unavailable"
            sched = p.get("scheduled_jobs")
            comp = p.get("completed_jobs")
            skipped = p.get("skipped_jobs")
            budget = p.get("budget_consumed") or {}

            sched_str = ", ".join(str(x) for x in sched) if isinstance(sched, list) and sched else (str(sched) if sched else "none")
            comp_str = ", ".join(str(x) for x in comp) if isinstance(comp, list) and comp else (str(comp) if comp else "none")

            body_lines.append(f"  state: {phase}")
            body_lines.append(f"  scheduled_jobs: {sched_str}")
            body_lines.append(f"  completed_jobs: {comp_str}")
            if full_mode and skipped:
                skip_str = ", ".join(str(x) for x in skipped) if isinstance(skipped, list) else str(skipped)
                body_lines.append(f"  skipped_jobs: {skip_str}")

            if isinstance(budget, dict) and budget:
                dur_s = budget.get("duration_seconds")
                max_dur_s = budget.get("max_duration_seconds")
                tok = budget.get("tokens_used")
                max_tok = budget.get("max_tokens")
                fetches = budget.get("web_fetches_used")
                max_fetches = budget.get("max_web_fetches")

                b_parts = []
                if dur_s is not None:
                    if max_dur_s is not None:
                        b_parts.append(f"time={float(dur_s):.1f}s/{float(max_dur_s):.1f}s")
                    else:
                        b_parts.append(f"time={float(dur_s):.1f}s")
                if tok is not None:
                    if max_tok is not None:
                        b_parts.append(f"tokens={int(tok)}/{int(max_tok)} tokens")
                    else:
                        b_parts.append(f"tokens={int(tok)} tokens")
                if fetches is not None:
                    if max_fetches is not None:
                        b_parts.append(f"web_fetches={int(fetches)}/{int(max_fetches)} fetches")
                    else:
                        b_parts.append(f"web_fetches={int(fetches)} fetches")
                if b_parts:
                    body_lines.append(f"  budget_consumed: {', '.join(b_parts)}")
            else:
                body_lines.append("  budget_consumed: unavailable")

        else:
            for k, v in p.items():
                body_lines.append(f"  {k}: {v}")

        return "\n".join([header_line] + body_lines) + "\n"


@dataclass
class _SearchCadenceState:
    """Tracks per-task 10-second cadence state for intermediate DEEP_SEARCH progress updates."""

    last_progress_emit_ns: int = 0
    coalesced_event: Optional[BrainEvent] = None
    coalesced_count: int = 0
    terminal_seen: bool = False


class BrainActivityController:
    """Coordinates canonical brain event creation, redaction, JSONL logging, cadence, and display queuing.

    - Producers call `emit_*` or `publish_event()` synchronously without awaiting any terminal or file I/O.
    - All events are sanitized & redacted immediately, assigned a monotonic sequence number, and
      enqueued to `BrainJsonlLogger` (if configured) before display filtering/cadence/coalescing.
    - Display events then pass through:
      1. Context change filter (suppresses unchanged `CONTEXT` snapshots).
      2. Search progress cadence filter (`start` and terminal states pass immediately; intermediate
         `progress` prints at most once every `search_progress_cadence_seconds` (default 10.0s) per task,
         coalescing intervening updates into the latest state).
      3. Display mode filter (`off` drops display output; `compact`/`full` hands off to `TerminalUI`).
    """

    def __init__(
        self,
        view_mode: str = "compact",
        jsonl_logger: Optional[BrainJsonlLogger] = None,
        display_sink: Optional[Callable[[BrainEvent], None]] = None,
        search_progress_cadence_seconds: float = 10.0,
        extra_secrets: Optional[List[str]] = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        mode_norm = (view_mode or "compact").strip().lower()
        if mode_norm not in VALID_BRAIN_VIEW_MODES:
            mode_norm = "compact"
        self._view_mode = mode_norm
        self._jsonl_logger = jsonl_logger
        self._display_sink = display_sink
        self.search_progress_cadence_ns = int(max(0.0, float(search_progress_cadence_seconds)) * 1_000_000_000)
        self._extra_secrets: List[str] = [s for s in (extra_secrets or []) if s and len(s) >= 6]
        self._clock_ns = clock_ns

        self._lock = threading.Lock()
        self._sequence = 0
        self._last_context_pair: Optional[Tuple[str, str]] = None
        self._search_cadence: Dict[str, _SearchCadenceState] = {}

    @property
    def view_mode(self) -> str:
        with self._lock:
            return self._view_mode

    def set_view_mode(self, mode: str) -> str:
        mode_norm = (mode or "compact").strip().lower()
        if mode_norm not in VALID_BRAIN_VIEW_MODES:
            raise ValueError(f"Invalid brain view mode '{mode}'. Choose from {VALID_BRAIN_VIEW_MODES}.")
        with self._lock:
            self._view_mode = mode_norm
            return self._view_mode

    def cycle_view_mode(self) -> str:
        """Cycle compact -> full -> off -> compact at runtime. Affects only future output."""
        with self._lock:
            try:
                idx = BRAIN_VIEW_CYCLE_ORDER.index(self._view_mode)
            except ValueError:
                idx = 0
            self._view_mode = BRAIN_VIEW_CYCLE_ORDER[(idx + 1) % len(BRAIN_VIEW_CYCLE_ORDER)]
            return self._view_mode

    def register_secret(self, secret: Optional[str]):
        """Register a runtime secret (e.g., loaded API key) so it is always redacted."""
        if secret and isinstance(secret, str) and len(secret.strip()) >= 6:
            with self._lock:
                s = secret.strip()
                if s not in self._extra_secrets:
                    self._extra_secrets.append(s)

    def set_display_sink(self, sink: Optional[Callable[[BrainEvent], None]]):
        with self._lock:
            self._display_sink = sink

    def publish_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        turn_id: Optional[str] = None,
        task_id: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> BrainEvent:
        """Create a canonical redacted BrainEvent, send to JSONL log, and route to display sink."""
        now_ns = self._clock_ns()
        with self._lock:
            secrets = list(self._extra_secrets)

        clean_payload = sanitize_and_redact_value(payload or {}, extra_secrets=secrets)
        if not isinstance(clean_payload, dict):
            clean_payload = {"value": clean_payload}

        # Deduplicate evidence URLs in FINDINGS payload canonically
        if event_type == "FINDINGS" and "evidence_urls" in clean_payload:
            raw_urls = clean_payload.get("evidence_urls") or []
            if isinstance(raw_urls, list):
                clean_payload["evidence_urls"] = deduplicate_urls(raw_urls, extra_secrets=secrets)

        clean_turn_id = (
            sanitize_terminal_text(redact_sensitive_text(str(turn_id), secrets))
            if turn_id is not None
            else None
        )
        clean_task_id = (
            sanitize_terminal_text(redact_sensitive_text(str(task_id), secrets))
            if task_id is not None
            else None
        )
        clean_record_id = (
            sanitize_terminal_text(redact_sensitive_text(str(record_id), secrets))
            if record_id is not None
            else None
        )

        with self._lock:
            self._sequence += 1
            seq = self._sequence
            active_mode = self._view_mode
            sink = self._display_sink

        event = BrainEvent(
            event_type=event_type,
            payload=clean_payload,
            turn_id=clean_turn_id,
            task_id=clean_task_id,
            record_id=clean_record_id,
            sequence=seq,
            monotonic_ns=now_ns,
        )

        # 1. Always enqueue canonical redacted event to JSONL logger before display filtering/cadence/coalescing
        if self._jsonl_logger is not None:
            self._jsonl_logger.enqueue(event)

        # 2. Apply context change suppression & search cadence before display sink
        display_events = self._filter_for_display(event, now_ns)
        if active_mode != "off" and sink is not None:
            for dev in display_events:
                sink(dev)

        return event

    def emit(
        self,
        event_type: str,
        payload: Dict[str, Any],
        turn_id: Optional[str] = None,
        task_id: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> BrainEvent:
        """Alias for `publish_event`."""
        return self.publish_event(
            event_type=event_type,
            payload=payload,
            turn_id=turn_id,
            task_id=task_id,
            record_id=record_id,
        )

    def _filter_for_display(self, event: BrainEvent, now_ns: int) -> List[BrainEvent]:
        """Apply context-change deduplication and per-task 10s intermediate search progress cadence."""
        out: List[BrainEvent] = []
        with self._lock:
            # Flush any matured coalesced search progress events first, except when the incoming
            # event is itself an update for that same task (which will supersede or merge it below)
            incoming_t_key = (
                (event.task_id or event.record_id or "_default_task")
                if event.event_type == "DEEP_SEARCH"
                else None
            )
            out.extend(self._collect_due_progress_locked(now_ns, exclude_task_key=incoming_t_key))

            if event.event_type == "CONTEXT":
                local_txt = str(event.payload.get("local_context") or "")
                remote_txt = str(event.payload.get("remote_context") or "")
                pair = (local_txt, remote_txt)
                if self._last_context_pair == pair:
                    return out
                self._last_context_pair = pair
                out.append(event)
                return out

            if event.event_type == "DEEP_SEARCH":
                t_key = event.task_id or event.record_id or "_default_task"
                state = self._search_cadence.setdefault(t_key, _SearchCadenceState())
                phase = str(event.payload.get("phase") or "").lower()

                if phase == "start":
                    state.terminal_seen = False
                    state.coalesced_event = None
                    state.coalesced_count = 0
                    # Start prints immediately without cadence delay; also starts the 10s progress window
                    state.last_progress_emit_ns = now_ns
                    out.append(event)
                    return out

                if phase in ("completed", "partial", "failed", "cancelled"):
                    # Terminal state supersedes any pending coalesced intermediate progress and prints immediately
                    if state.coalesced_count > 0:
                        merged_payload = dict(event.payload)
                        merged_payload["coalesced_updates"] = state.coalesced_count
                        event = BrainEvent(
                            event_type=event.event_type,
                            payload=merged_payload,
                            turn_id=event.turn_id,
                            task_id=event.task_id,
                            record_id=event.record_id,
                            schema_version=event.schema_version,
                            event_id=event.event_id,
                            sequence=event.sequence,
                            timestamp=event.timestamp,
                            monotonic_ns=event.monotonic_ns,
                        )
                    state.coalesced_event = None
                    state.coalesced_count = 0
                    state.terminal_seen = True
                    out.append(event)
                    return out

                # Intermediate progress: rate-limit to at most once every 10 seconds per task
                if state.terminal_seen:
                    return out

                elapsed_ns = now_ns - state.last_progress_emit_ns
                if state.last_progress_emit_ns == 0 or elapsed_ns >= self.search_progress_cadence_ns:
                    if state.coalesced_count > 0:
                        merged_payload = dict(event.payload)
                        merged_payload["coalesced_updates"] = state.coalesced_count + 1
                        event = BrainEvent(
                            event_type=event.event_type,
                            payload=merged_payload,
                            turn_id=event.turn_id,
                            task_id=event.task_id,
                            record_id=event.record_id,
                            schema_version=event.schema_version,
                            event_id=event.event_id,
                            sequence=event.sequence,
                            timestamp=event.timestamp,
                            monotonic_ns=event.monotonic_ns,
                        )
                    state.last_progress_emit_ns = now_ns
                    state.coalesced_event = None
                    state.coalesced_count = 0
                    out.append(event)
                else:
                    state.coalesced_count += 1
                    merged_payload = dict(event.payload)
                    merged_payload["coalesced_updates"] = state.coalesced_count
                    state.coalesced_event = BrainEvent(
                        event_type=event.event_type,
                        payload=merged_payload,
                        turn_id=event.turn_id,
                        task_id=event.task_id,
                        record_id=event.record_id,
                        schema_version=event.schema_version,
                        event_id=event.event_id,
                        sequence=event.sequence,
                        timestamp=event.timestamp,
                        monotonic_ns=event.monotonic_ns,
                    )
                return out

            out.append(event)
            return out

    def _collect_due_progress_locked(
        self, now_ns: int, exclude_task_key: Optional[str] = None
    ) -> List[BrainEvent]:
        due: List[BrainEvent] = []
        for t_key, state in self._search_cadence.items():
            if exclude_task_key is not None and t_key == exclude_task_key:
                continue
            if (
                state.coalesced_event is not None
                and not state.terminal_seen
                and (now_ns - state.last_progress_emit_ns) >= self.search_progress_cadence_ns
            ):
                due.append(state.coalesced_event)
                state.last_progress_emit_ns = now_ns
                state.coalesced_event = None
                state.coalesced_count = 0
        return due

    def flush_due_progress(self) -> List[BrainEvent]:
        """Flush any coalesced intermediate search progress events whose 10s window has elapsed."""
        now_ns = self._clock_ns()
        with self._lock:
            due = self._collect_due_progress_locked(now_ns)
            active_mode = self._view_mode
            sink = self._display_sink
        if active_mode != "off" and sink is not None:
            for dev in due:
                sink(dev)
        return due

    def close(self, timeout: float = 1.5):
        if self._jsonl_logger is not None:
            self._jsonl_logger.close(timeout=timeout)
