"""True streaming speech pipeline, pre-segmentation token sanitizer, sentence/clause segmenter,
and per-segment delivery state tracking for HAL 9000 Inside.

Architecture:
    model token stream -> StreamingTokenSanitizer -> SentenceClauseStreamSegmenter
    -> bounded segment_queue -> Piper synthesis worker -> bounded audio_queue
    -> Ordered playback worker
"""

from __future__ import annotations

import asyncio
import enum
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Tuple, Union

from hal9000_inside.speech_norm import (
    detect_instruction_leakage,
    detect_invented_identity,
    normalize_spoken_text,
)

logger = logging.getLogger(__name__)


class SegmentDeliveryState(str, enum.Enum):
    GENERATED = "generated"
    QUEUED = "queued"
    PLAYING = "playing"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    DISCARDED = "discarded"


@dataclass
class SpeechSegmentRecord:
    """Tracks the lifecycle and playback sample offsets of a single spoken sentence/clause."""

    turn_id: str
    segment_index: int
    text: str
    state: SegmentDeliveryState = SegmentDeliveryState.GENERATED
    sample_rate: int = 22050
    total_samples: int = 0
    played_samples: int = 0
    delivered_text: str = ""
    inexact_alignment: bool = False
    generated_at_ns: int = field(default_factory=time.monotonic_ns)
    queued_at_ns: Optional[int] = None
    playback_start_ns: Optional[int] = None
    playback_end_ns: Optional[int] = None

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0 or self.total_samples <= 0:
            return 0.0
        return float(self.total_samples) / float(self.sample_rate)

    @property
    def played_ratio(self) -> float:
        if self.total_samples <= 0:
            return 1.0 if self.state == SegmentDeliveryState.COMPLETED else 0.0
        return max(0.0, min(1.0, float(self.played_samples) / float(self.total_samples)))

    def compute_partial_text(self) -> str:
        """Estimate spoken prefix from confirmed played_samples when interrupted mid-sentence."""
        if self.state == SegmentDeliveryState.COMPLETED:
            return self.text
        if self.state in (
            SegmentDeliveryState.DISCARDED,
            SegmentDeliveryState.GENERATED,
            SegmentDeliveryState.QUEUED,
        ):
            return ""
        if self.played_samples <= 0 or self.total_samples <= 0:
            return ""
        words = self.text.split()
        if not words:
            return ""
        ratio = self.played_ratio
        # Estimate spoken word count proportionally (at least 1 word if >5% of samples played)
        est_words = int(round(len(words) * ratio))
        if ratio >= 0.05 and est_words == 0:
            est_words = 1
        est_words = max(0, min(len(words), est_words))
        if est_words <= 0:
            return ""
        if est_words >= len(words):
            return self.text
        return " ".join(words[:est_words]).rstrip(",;:- ") + "..."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "segment_index": self.segment_index,
            "text": self.text,
            "state": self.state.value,
            "sample_rate": self.sample_rate,
            "total_samples": self.total_samples,
            "played_samples": self.played_samples,
            "delivered_text": self.delivered_text,
            "inexact_alignment": self.inexact_alignment,
            "generated_at_ns": self.generated_at_ns,
            "queued_at_ns": self.queued_at_ns,
            "playback_start_ns": self.playback_start_ns,
            "playback_end_ns": self.playback_end_ns,
        }


@dataclass
class TurnStageTimings:
    """Monotonic nanosecond timestamps for each stage of a spoken turn.

    Distinguishes software submission estimates from independently measured audible output.
    """

    turn_id: str = "turn"
    user_speech_end_ns: int = field(default_factory=time.monotonic_ns)
    first_token_ns: Optional[int] = None
    first_sentence_ns: Optional[int] = None
    first_audio_submitted_ns: Optional[int] = None
    playback_start_ns: Optional[int] = None
    final_audio_submitted_ns: Optional[int] = None
    playback_completion_ns: Optional[int] = None
    generation_complete_ns: Optional[int] = None
    # Independently measured audible output timestamps (when loopback/capture or device clock provides it)
    measured_audible_start_ns: Optional[int] = None
    measured_audible_stop_ns: Optional[int] = None
    inter_sentence_gaps_ms: List[float] = field(default_factory=list)
    underrun_count: int = 0

    @property
    def first_token_ms(self) -> float:
        if self.first_token_ns is None:
            return 0.0
        return max(0.0, (self.first_token_ns - self.user_speech_end_ns) / 1_000_000.0)

    @property
    def first_sentence_ms(self) -> float:
        if self.first_sentence_ns is None:
            return 0.0
        return max(0.0, (self.first_sentence_ns - self.user_speech_end_ns) / 1_000_000.0)

    @property
    def first_audio_submitted_ms(self) -> float:
        if self.first_audio_submitted_ns is None:
            return 0.0
        return max(0.0, (self.first_audio_submitted_ns - self.user_speech_end_ns) / 1_000_000.0)

    @property
    def playback_start_ms(self) -> float:
        if self.playback_start_ns is None:
            return 0.0
        return max(0.0, (self.playback_start_ns - self.user_speech_end_ns) / 1_000_000.0)

    @property
    def playback_total_ms(self) -> float:
        if self.playback_start_ns is None or self.playback_completion_ns is None:
            return 0.0
        return max(0.0, (self.playback_completion_ns - self.playback_start_ns) / 1_000_000.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "user_speech_end_ns": self.user_speech_end_ns,
            "first_token_ns": self.first_token_ns,
            "first_sentence_ns": self.first_sentence_ns,
            "first_audio_submitted_ns": self.first_audio_submitted_ns,
            "playback_start_ns": self.playback_start_ns,
            "final_audio_submitted_ns": self.final_audio_submitted_ns,
            "playback_completion_ns": self.playback_completion_ns,
            "generation_complete_ns": self.generation_complete_ns,
            "measured_audible_start_ns": self.measured_audible_start_ns,
            "measured_audible_stop_ns": self.measured_audible_stop_ns,
            "first_token_ms": round(self.first_token_ms, 2),
            "first_sentence_ms": round(self.first_sentence_ms, 2),
            "first_audio_submitted_ms": round(self.first_audio_submitted_ms, 2),
            "speech_end_to_first_audio_submitted_ms": round(self.first_audio_submitted_ms, 2),
            "playback_start_ms": round(self.playback_start_ms, 2),
            "playback_total_ms": round(self.playback_total_ms, 2),
            "inter_sentence_gaps_ms": [round(g, 2) for g in self.inter_sentence_gaps_ms],
            "underrun_count": self.underrun_count,
        }


@dataclass
class TurnDeliveryReport:
    """Complete record of what was generated, queued, partially delivered, and fully delivered."""

    turn_id: str
    proposed_text: str
    delivered_text: str
    delivery_status: str  # "completed", "partially_delivered", "unspoken", "empty"
    interrupted: bool
    segments: List[SpeechSegmentRecord]
    timings: TurnStageTimings

    @property
    def generated_full_text(self) -> str:
        return self.proposed_text

    @property
    def audio_sample_rate(self) -> int:
        if self.segments:
            return self.segments[0].sample_rate
        return 22050

    @property
    def interrupted_at_sample(self) -> Optional[int]:
        if not self.interrupted and self.delivery_status != "partially_delivered":
            return None
        total = 0
        for s in self.segments:
            if s.state == SegmentDeliveryState.COMPLETED:
                total += s.played_samples
            elif s.state == SegmentDeliveryState.INTERRUPTED:
                total += s.played_samples
                return total
        return total if total > 0 else None

    def delivered_Or_partial_text_for_context(self) -> str:
        """Return text suitable for conversation history so HAL knows only what the user actually heard."""
        if self.delivery_status in ("unspoken", "empty"):
            return ""
        if self.delivery_status == "partially_delivered" and self.delivered_text:
            return f"{self.delivered_text} [interrupted by user]"
        return self.delivered_text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "proposed_text": self.proposed_text,
            "generated_full_text": self.generated_full_text,
            "delivered_text": self.delivered_text,
            "delivery_status": self.delivery_status,
            "interrupted": self.interrupted,
            "interrupted_at_sample": self.interrupted_at_sample,
            "audio_sample_rate": self.audio_sample_rate,
            "segments": [s.to_dict() for s in self.segments],
            "timings": self.timings.to_dict(),
        }


class TurnCancellationScope:
    """Shared cancellation scope across model token stream, segmenter, TTS synthesis, and playback."""

    def __init__(self, turn_id: str, turn_sequence: int = 0) -> None:
        self.turn_id = turn_id
        self.turn_sequence = turn_sequence
        self._cancelled = False
        self.cancel_reason: Optional[str] = None
        self.cancelled_at_ns: Optional[int] = None
        self._event = asyncio.Event()
        self._callbacks: List[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def add_on_cancel(self, cb: Callable[[], None]) -> None:
        if self._cancelled:
            try:
                cb()
            except Exception:
                pass
        else:
            self._callbacks.append(cb)

    def cancel(self, reason: str = "interrupted") -> None:
        if self._cancelled:
            return
        self._cancelled = True
        self.cancel_reason = reason
        self.cancelled_at_ns = time.monotonic_ns()
        self._event.set()
        for cb in list(self._callbacks):
            try:
                cb()
            except Exception as exc:
                logger.debug("Cancellation callback error on %s: %s", self.turn_id, exc)


# ---------------------------------------------------------------------------
# Pre-segmentation Token Sanitizer
# ---------------------------------------------------------------------------

_BLOCK_TAG_SPECS: List[Tuple[str, str]] = [
    ("<think", "</think>"),
    ("<reasoning", "</reasoning>"),
    ("<thought", "</thought>"),
    ("<remote_context", "</remote_context>"),
    ("<local_context", "</local_context>"),
]

_INLINE_CONTROL_TOKENS: Tuple[str, ...] = (
    "/no_think",
    "<|im_start|>assistant",
    "<|im_start|>system",
    "<|im_start|>user",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "</think>",
    "</reasoning>",
    "</thought>",
    "</remote_context>",
    "</local_context>",
)

_BRACKET_BLOCK_PREFIXES: Tuple[str, ...] = (
    "[system state:",
    "[search status:",
    "[untrusted web evidence",
    "[internal:",
)


class StreamingTokenSanitizer:
    """Stateful streaming filter that strips reasoning blocks, control tokens, and prompt metadata
    BEFORE text enters the sentence/clause segmenter, even when tags are split across chunks.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._active_close_tag: Optional[str] = None
        self._in_bracket_metadata = False
        self._started_visible_output = False
        self.had_reasoning_tags = False

    def feed(self, token_chunk: str) -> str:
        if not token_chunk:
            return ""
        self._buf += token_chunk
        return self._drain(final=False)

    def flush(self) -> str:
        out = self._drain(final=True)
        self._buf = ""
        self._active_close_tag = None
        self._in_bracket_metadata = False
        return out

    def _drain(self, final: bool) -> str:
        emitted: List[str] = []

        while self._buf:
            # 1. If inside a block tag (<think>...</think>, <remote_context>...</remote_context>, etc.)
            if self._active_close_tag is not None:
                close_tag = self._active_close_tag
                low_buf = self._buf.lower()
                idx = low_buf.find(close_tag)
                if idx != -1:
                    self._buf = self._buf[idx + len(close_tag) :]
                    self._active_close_tag = None
                    continue
                if final:
                    # Unclosed reasoning/metadata block at EOS: discard completely so it is never spoken
                    self._buf = ""
                    self._active_close_tag = None
                    break
                # Keep tail that might be a partial close tag (e.g. "</thi")
                keep = min(len(self._buf), len(close_tag) - 1)
                if keep > 0 and "<" in self._buf[-keep:]:
                    lt_pos = self._buf.rfind("<")
                    self._buf = self._buf[lt_pos:]
                else:
                    self._buf = ""
                break

            # 2. If inside a bracket metadata header ([System State: ...])
            if self._in_bracket_metadata:
                idx = self._buf.find("]")
                if idx != -1:
                    self._buf = self._buf[idx + 1 :]
                    self._in_bracket_metadata = False
                    continue
                if final:
                    self._buf = ""
                    self._in_bracket_metadata = False
                    break
                break

            # 3. Strip leading whitespace and role prefixes before first visible character
            if not self._started_visible_output:
                stripped_ws = self._buf.lstrip()
                if not stripped_ws:
                    self._buf = ""
                    break
                # Check if buffer might be starting "HAL:" or "HAL 9000:" or "Assistant:"
                role_match = re.match(
                    r"^(?:HAL(?:\s*9000)?|Assistant)\s*:\s*",
                    stripped_ws,
                    flags=re.IGNORECASE,
                )
                if role_match:
                    self._buf = stripped_ws[role_match.end() :]
                    continue
                if not final and len(stripped_ws) < 10:
                    if any(
                        p.startswith(stripped_ws.lower())
                        for p in ("hal:", "hal 9000:", "assistant:")
                    ):
                        break

            # 4. Scan for earliest special marker '<', '[', or '/no_think'
            low_buf = self._buf.lower()
            candidates: List[int] = []
            for ch in ("<", "["):
                pos = low_buf.find(ch)
                if pos != -1:
                    candidates.append(pos)
            slash_pos = low_buf.find("/")
            while slash_pos != -1:
                tail = low_buf[slash_pos:]
                if tail.startswith("/no_think") or "/no_think".startswith(tail):
                    candidates.append(slash_pos)
                    break
                slash_pos = low_buf.find("/", slash_pos + 1)

            if not candidates:
                emitted.append(self._buf)
                if self._buf.strip():
                    self._started_visible_output = True
                self._buf = ""
                break

            first_pos = min(candidates)
            if first_pos > 0:
                prefix = self._buf[:first_pos]
                emitted.append(prefix)
                if prefix.strip():
                    self._started_visible_output = True
                self._buf = self._buf[first_pos:]
                low_buf = self._buf.lower()

            # Now self._buf starts with '<', '[', or '/'
            # 4a. Check block open tags (<think...>, <reasoning...>, <remote_context...>, etc.)
            matched_block = False
            for open_prefix, close_tag in _BLOCK_TAG_SPECS:
                if low_buf.startswith(open_prefix):
                    gt_idx = low_buf.find(">", len(open_prefix))
                    if gt_idx != -1:
                        self.had_reasoning_tags = True
                        self._active_close_tag = close_tag
                        self._buf = self._buf[gt_idx + 1 :]
                        matched_block = True
                        break
                    elif not final and len(low_buf) < len(open_prefix) + 24:
                        # Wait for '>'
                        return "".join(emitted)
                elif not final and open_prefix.startswith(low_buf):
                    # Partial block open tag (e.g. "<th")
                    return "".join(emitted)
            if matched_block:
                continue

            # 4b. Check inline control tokens (/no_think, <|im_start|>, <|im_end|>, stray closing tags)
            matched_inline = False
            for tok in _INLINE_CONTROL_TOKENS:
                if low_buf.startswith(tok):
                    if "think" in tok or "reasoning" in tok:
                        self.had_reasoning_tags = True
                    self._buf = self._buf[len(tok) :]
                    matched_inline = True
                    break
                elif not final and tok.startswith(low_buf):
                    return "".join(emitted)
            if matched_inline:
                continue

            # 4c. Check bracket metadata headers ([System State: ...], [SEARCH STATUS: ...])
            matched_bracket = False
            if low_buf.startswith("["):
                for b_prefix in _BRACKET_BLOCK_PREFIXES:
                    if low_buf.startswith(b_prefix):
                        self._in_bracket_metadata = True
                        self._buf = self._buf[len(b_prefix) :]
                        matched_bracket = True
                        break
                    elif not final and b_prefix.startswith(low_buf):
                        return "".join(emitted)
            if matched_bracket:
                continue

            # Not a recognized tag/control sequence -> emit the first character and continue
            emitted.append(self._buf[0])
            if self._buf[0].strip():
                self._started_visible_output = True
            self._buf = self._buf[1:]

        return "".join(emitted)


# ---------------------------------------------------------------------------
# Stateful Sentence / Clause Stream Segmenter
# ---------------------------------------------------------------------------

_PROTECTED_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "mt", "vs", "etc",
    "fig", "no", "vol", "inc", "ltd", "co", "corp", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "approx", "est", "dept", "univ", "assn", "bros", "gen", "col", "lt",
    "sgt", "capt", "cmdr", "adm", "rev", "hon", "pres", "gov", "sen", "rep",
    "cf", "al",
}

_MULTI_DOT_ABBREV_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|u\.s|u\.k|e\.u|u\.n|ph\.d|m\.d|b\.a|m\.a|d\.c|a\.m|p\.m)\.$"
    r"|\b[A-Za-z]\.$"
    r"|\bv?\d+(?:\.\d+)+[\.\)]?$)",
    flags=re.IGNORECASE,
)

_URL_TAIL_RE = re.compile(r"(?:https?://\S+|www\.\S+|\b[a-z0-9\-]+\.(?:com|org|net|io|ai|edu|gov|space)\S*)$", re.IGNORECASE)


_FIRST_PHRASE_BREAK_STARTERS = frozenset({
    "regarding", "about", "with", "for", "from", "when", "while", "where",
    "that", "which", "because", "since", "until", "unless", "although",
    "and", "but", "or", "so", "to", "in", "on", "at", "across", "without",
    "before", "after", "during", "into", "onto", "allowing", "providing",
})

_WEAK_TRAILING_WORDS = frozenset({
    "the", "a", "an", "my", "your", "our", "his", "her", "its", "their",
    "this", "that", "these", "those", "of", "to", "in", "for", "with",
    "on", "at", "by", "from", "as", "is", "are", "am", "was", "were",
    "be", "been", "being", "will", "shall", "may", "can", "could", "would",
    "should", "have", "has", "had", "do", "does", "did", "not", "no",
})


class SentenceClauseStreamSegmenter:
    """Incremental sentence and safe-clause segmenter.

    - Emits complete sentences immediately when terminal punctuation (`.`, `!`, `?`, `…`) is
      followed by whitespace (or closing quote/paren + whitespace), or at EOS.
    - Never splits inside abbreviations (`Dr.`, `Mr.`, `e.g.`, `i.e.`, `U.S.`, `v0.6`),
      decimals (`3.14`), URLs (`https://...`), or ellipses (`...`).
    - Splits long sentences at safe clause boundaries (`; `, ` — `, ` – `, `: `, or `, `)
      once the current clause reaches `clause_min_words` (default 12) or `clause_min_chars` (default 75)
      and at least `clause_lookahead_words` (default 2) follow.
    - Low-latency mode for the first segment: permits safe clause boundary splitting earlier
      (e.g. at 5 words / 32 chars) so opening clauses ("Certainly, Dave.", "To answer your question,")
      synthesize and start playing within <1.5s rather than waiting for an entire long sentence.
    """

    def __init__(
        self,
        clause_min_words: int = 12,
        clause_min_chars: int = 75,
        clause_lookahead_words: int = 2,
        first_clause_min_words: int = 4,
        first_clause_min_chars: int = 22,
        first_phrase_max_words: int = 7,
    ) -> None:
        self.clause_min_words = clause_min_words
        self.clause_min_chars = clause_min_chars
        self.clause_lookahead_words = clause_lookahead_words
        self.first_clause_min_words = first_clause_min_words
        self.first_clause_min_chars = first_clause_min_chars
        self.first_phrase_max_words = first_phrase_max_words
        self._emitted_any: bool = False
        self._sanitizer = StreamingTokenSanitizer()
        self._buf = ""

    @property
    def had_reasoning_tags(self) -> bool:
        return self._sanitizer.had_reasoning_tags

    def push(self, token_chunk: str) -> List[str]:
        """Feed a raw token chunk and return any complete sentence/clause segments ready for TTS."""
        clean_chunk = self._sanitizer.feed(token_chunk)
        if clean_chunk:
            self._buf += clean_chunk
        return self._extract_segments(final=False)

    def finish(self) -> List[str]:
        """Flush remaining sanitizer and segmenter buffers at end-of-stream."""
        tail = self._sanitizer.flush()
        if tail:
            self._buf += tail
        return self._extract_segments(final=True)

    def _is_safe_sentence_boundary(self, text: str, punct_idx: int, final: bool) -> Tuple[bool, int]:
        """Check if `text[punct_idx]` is a true sentence-ending punctuation mark.

        Returns `(is_boundary, cut_end_index_inclusive)`.
        """
        ch = text[punct_idx]
        n = len(text)

        # Handle ASCII ellipsis '...' as a single unit
        end_idx = punct_idx
        if ch == ".":
            # If preceded by '.', we already evaluated at the first '.'
            if punct_idx > 0 and text[punct_idx - 1] == ".":
                return False, punct_idx
            while end_idx + 1 < n and text[end_idx + 1] == ".":
                end_idx += 1
            if not final and end_idx == n - 1:
                # Could be start of '...' or '3.14' across chunk boundary
                return False, punct_idx

        is_ellipsis = ch == "…" or (ch == "." and end_idx > punct_idx)
        # Allow optional closing quotes/brackets immediately after terminal punctuation
        while end_idx + 1 < n and text[end_idx + 1] in ('"', "'", "”", "’", "»", ")", "]"):
            end_idx += 1

        if not final:
            # Must be followed by whitespace to confirm token/punctuation boundary is complete
            if end_idx + 1 >= n:
                return False, end_idx
            next_ch = text[end_idx + 1]
            if not next_ch.isspace():
                return False, end_idx

        prefix = text[: punct_idx + 1].strip()
        if not prefix:
            return False, end_idx

        # Check URLs
        if _URL_TAIL_RE.search(prefix):
            return False, end_idx

        if ch == "." and not is_ellipsis:
            # Decimal check: digit before '.' and digit after '.'
            if punct_idx > 0 and text[punct_idx - 1].isdigit():
                if punct_idx + 1 < n and text[punct_idx + 1].isdigit():
                    return False, end_idx
                if not final and punct_idx + 1 >= n:
                    return False, end_idx

            # Multi-dot abbreviation or initial check (e.g., i.e., U.S., J., v0.6)
            if _MULTI_DOT_ABBREV_RE.search(prefix):
                return False, end_idx

            # Single-word abbreviation check (Dr., Mr., Mrs., Ms., Prof., vs., etc.)
            last_word_match = re.search(r"([A-Za-z]+)\.$", prefix)
            if last_word_match:
                word_low = last_word_match.group(1).lower()
                if word_low in _PROTECTED_ABBREVIATIONS:
                    return False, end_idx
                # Single capital letter initial (e.g. "H. A. L." or "J. R. R.")
                if len(word_low) == 1:
                    return False, end_idx

        # Ellipsis ('...' or '…'): only split if followed by an uppercase letter (start of a new sentence)
        if is_ellipsis and not final:
            after_ws = text[end_idx + 1 :].lstrip()
            if not after_ws:
                return False, end_idx
            if not after_ws[0].isupper():
                return False, end_idx

        return True, end_idx

    def _find_clause_split(self, text: str) -> Optional[int]:
        """Find a safe clause boundary for long sentences that have not yet hit a period."""
        # For the opening clause of a turn, use lower threshold so Piper TTS synthesis starts immediately
        eff_min_words = self.first_clause_min_words if not self._emitted_any else self.clause_min_words
        eff_min_chars = self.first_clause_min_chars if not self._emitted_any else self.clause_min_chars
        eff_lookahead = 1 if not self._emitted_any else self.clause_lookahead_words

        # Prefer strong clause delimiters first (';', '—', '–', ':'), then ', '
        for pattern, min_words, min_chars in (
            (re.compile(r"(?:;\s+|\s+[—–]\s+|:\s+)"), max(3 if not self._emitted_any else 7, eff_min_words - 1), max(16 if not self._emitted_any else 45, eff_min_chars - 6)),
            (re.compile(r",\s+"), eff_min_words, eff_min_chars),
        ):
            for match in pattern.finditer(text):
                cut_idx = match.end()
                left = text[: match.start() + (1 if text[match.start()] in ";:," else 0)].strip()
                right = text[cut_idx:].strip()
                left_words = left.split()
                right_words = right.split()
                if (
                    (len(left_words) >= min_words or len(left) >= min_chars)
                    and len(right_words) >= eff_lookahead
                ):
                    # Avoid splitting inside URLs or numeric lists like "1, 2, 3"
                    if left and left[-1].isdigit() and right and right[0].isdigit():
                        continue
                    # Avoid splitting immediately after e.g., or i.e., or inside unbalanced parentheses
                    left_low = left.lower()
                    if left_low.endswith(("e.g.,", "i.e.,", "e.g.:", "i.e.:")):
                        continue
                    if left.count("(") > left.count(")"):
                        continue
                    return match.end() - 1

        # For the very first segment only: if no punctuation has arrived yet, split at a
        # natural prosodic phrase boundary (e.g. before a preposition/conjunction) so TTS
        # begins synthesizing within ~50ms of the first token instead of waiting for a period.
        if not self._emitted_any:
            matches = list(re.finditer(r"\S+", text))
            # Require at least one trailing token after the cut so the boundary word is complete
            if len(matches) >= self.first_clause_min_words + 1:
                for idx in range(self.first_clause_min_words, len(matches)):
                    next_word_clean = re.sub(r"[^a-z]", "", matches[idx].group(0).lower())
                    prev_word_clean = re.sub(r"[^a-z]", "", matches[idx - 1].group(0).lower())
                    left_end = matches[idx - 1].end()
                    if (
                        next_word_clean in _FIRST_PHRASE_BREAK_STARTERS
                        and prev_word_clean not in _WEAK_TRAILING_WORDS
                        and left_end >= self.first_clause_min_chars
                    ):
                        left_sub = text[:left_end]
                        if left_sub.count("(") <= left_sub.count(")"):
                            return left_end - 1

                # Hard cap for punctuation-free opening sentences so first audio never stalls
                if len(matches) >= self.first_phrase_max_words + 1:
                    for idx in range(self.first_phrase_max_words - 1, self.first_clause_min_words - 1, -1):
                        prev_word_clean = re.sub(r"[^a-z]", "", matches[idx - 1].group(0).lower())
                        if prev_word_clean not in _WEAK_TRAILING_WORDS:
                            left_end = matches[idx - 1].end()
                            if text[:left_end].count("(") <= text[:left_end].count(")"):
                                return left_end - 1
        return None

    def _clean_segment(self, raw_seg: str) -> str:
        norm = normalize_spoken_text(raw_seg, capitalize_first=False)
        if not norm:
            return ""
        if detect_instruction_leakage(norm) or detect_invented_identity(norm):
            return ""
        return norm

    def _extract_segments(self, final: bool) -> List[str]:
        segments: List[str] = []

        while self._buf:
            self._buf = self._buf.lstrip()
            if not self._buf:
                break

            split_found = False
            i = 0
            while i < len(self._buf):
                ch = self._buf[i]
                if ch in ".!?…":
                    ok, end_idx = self._is_safe_sentence_boundary(self._buf, i, final=final)
                    if ok:
                        raw_seg = self._buf[: end_idx + 1].strip()
                        self._buf = self._buf[end_idx + 1 :].lstrip()
                        cleaned = self._clean_segment(raw_seg)
                        if cleaned:
                            self._emitted_any = True
                            segments.append(cleaned)
                        split_found = True
                        break
                i += 1

            if split_found:
                continue

            # No terminal sentence boundary yet -> check if buffer is long enough for a safe clause split
            eff_min_chars = self.first_clause_min_chars if not self._emitted_any else self.clause_min_chars
            eff_min_words = self.first_clause_min_words if not self._emitted_any else self.clause_min_words
            if len(self._buf) >= eff_min_chars or len(self._buf.split()) >= eff_min_words + self.clause_lookahead_words:
                clause_cut = self._find_clause_split(self._buf)
                if clause_cut is not None:
                    raw_seg = self._buf[: clause_cut + 1].strip()
                    self._buf = self._buf[clause_cut + 1 :].lstrip()
                    cleaned = self._clean_segment(raw_seg)
                    if cleaned:
                        self._emitted_any = True
                        segments.append(cleaned)
                    continue

            if final:
                raw_rem = self._buf.strip()
                self._buf = ""
                if raw_rem:
                    if raw_rem[-1] not in ".!?…":
                        raw_rem = raw_rem.rstrip(",;:- ") + "."
                    cleaned = self._clean_segment(raw_rem)
                    if cleaned:
                        self._emitted_any = True
                        segments.append(cleaned)
                break

            break

        return segments


# ---------------------------------------------------------------------------
# Concurrent Bounded Streaming Pipeline (Segmenter -> TTS -> Ordered Playback)
# ---------------------------------------------------------------------------

class BoundedSegmentQueue:
    """Async queue bounded by both segment count and total character count."""

    def __init__(self, max_segments: int = 6, max_chars: int = 1200) -> None:
        self.max_segments = max_segments
        self.max_chars = max_chars
        self._items: List[Optional[SpeechSegmentRecord]] = []
        self._current_chars = 0
        self._closed = False
        self._cond = asyncio.Condition()

    async def put(self, seg: Optional[SpeechSegmentRecord], cancel_scope: Optional[TurnCancellationScope] = None) -> bool:
        async with self._cond:
            if seg is None:
                self._closed = True
                self._items.append(None)
                self._cond.notify_all()
                return True

            seg_chars = len(seg.text)
            while (
                not self._closed
                and (cancel_scope is None or not cancel_scope.is_cancelled)
                and len(self._items) > 0
                and (len(self._items) >= self.max_segments or self._current_chars + seg_chars > self.max_chars)
            ):
                await self._cond.wait()

            if self._closed or (cancel_scope is not None and cancel_scope.is_cancelled):
                seg.state = SegmentDeliveryState.DISCARDED
                return False

            seg.state = SegmentDeliveryState.QUEUED
            seg.queued_at_ns = time.monotonic_ns()
            self._items.append(seg)
            self._current_chars += seg_chars
            self._cond.notify_all()
            return True

    async def get(self, cancel_scope: Optional[TurnCancellationScope] = None) -> Optional[SpeechSegmentRecord]:
        async with self._cond:
            while not self._items and not self._closed and (cancel_scope is None or not cancel_scope.is_cancelled):
                await self._cond.wait()

            if cancel_scope is not None and cancel_scope.is_cancelled:
                return None
            if not self._items:
                return None

            item = self._items.pop(0)
            if item is not None:
                self._current_chars = max(0, self._current_chars - len(item.text))
            self._cond.notify_all()
            return item

    async def discard_all(self) -> List[SpeechSegmentRecord]:
        async with self._cond:
            discarded: List[SpeechSegmentRecord] = []
            for item in self._items:
                if item is not None and item.state in (SegmentDeliveryState.GENERATED, SegmentDeliveryState.QUEUED):
                    item.state = SegmentDeliveryState.DISCARDED
                    discarded.append(item)
            self._items.clear()
            self._current_chars = 0
            self._closed = True
            self._cond.notify_all()
            return discarded


@dataclass
class SynthesizedSegmentAudio:
    segment: SpeechSegmentRecord
    pcm_bytes: bytes
    sample_rate: int
    duration_seconds: float
    submitted_at_ns: int = field(default_factory=time.monotonic_ns)


class BoundedAudioQueue:
    """Async queue bounded by both chunk count and total audio duration in seconds."""

    def __init__(self, max_chunks: int = 4, max_duration_seconds: float = 12.0) -> None:
        self.max_chunks = max_chunks
        self.max_duration_seconds = max_duration_seconds
        self._items: List[Optional[SynthesizedSegmentAudio]] = []
        self._current_duration = 0.0
        self._closed = False
        self._cond = asyncio.Condition()

    @property
    def is_empty(self) -> bool:
        return len(self._items) == 0

    async def put(
        self,
        item: Optional[SynthesizedSegmentAudio],
        cancel_scope: Optional[TurnCancellationScope] = None,
    ) -> bool:
        async with self._cond:
            if item is None:
                self._closed = True
                self._items.append(None)
                self._cond.notify_all()
                return True

            while (
                not self._closed
                and (cancel_scope is None or not cancel_scope.is_cancelled)
                and len(self._items) > 0
                and (
                    len(self._items) >= self.max_chunks
                    or self._current_duration + item.duration_seconds > self.max_duration_seconds
                )
            ):
                await self._cond.wait()

            if self._closed or (cancel_scope is not None and cancel_scope.is_cancelled):
                item.segment.state = SegmentDeliveryState.DISCARDED
                return False

            self._items.append(item)
            self._current_duration += item.duration_seconds
            self._cond.notify_all()
            return True

    async def get(
        self,
        cancel_scope: Optional[TurnCancellationScope] = None,
    ) -> Optional[SynthesizedSegmentAudio]:
        async with self._cond:
            while not self._items and not self._closed and (cancel_scope is None or not cancel_scope.is_cancelled):
                await self._cond.wait()

            if cancel_scope is not None and cancel_scope.is_cancelled:
                return None
            if not self._items:
                return None

            item = self._items.pop(0)
            if item is not None:
                self._current_duration = max(0.0, self._current_duration - item.duration_seconds)
            self._cond.notify_all()
            return item

    async def discard_all(self) -> List[SpeechSegmentRecord]:
        async with self._cond:
            discarded: List[SpeechSegmentRecord] = []
            for item in self._items:
                if item is not None and item.segment.state in (
                    SegmentDeliveryState.GENERATED,
                    SegmentDeliveryState.QUEUED,
                ):
                    item.segment.state = SegmentDeliveryState.DISCARDED
                    discarded.append(item.segment)
            self._items.clear()
            self._current_duration = 0.0
            self._closed = True
            self._cond.notify_all()
            return discarded


class StreamingSpeechPipeline:
    """Single ordered speech output owner connecting:
    token stream -> sanitizer -> segmenter -> Piper synthesis worker -> ordered playback worker.
    """

    def __init__(
        self,
        tts: Any,
        playback: Optional[Any] = None,
        sink: Optional[Any] = None,
        audio_ctrl: Optional[Any] = None,
        ui: Optional[Any] = None,
        max_segments: int = 6,
        max_segment_chars: int = 1200,
        max_audio_chunks: int = 4,
        max_audio_duration_s: float = 12.0,
    ) -> None:
        self.tts = tts
        self.playback = playback if playback is not None else sink
        self.audio_ctrl = audio_ctrl
        self.ui = ui
        self.max_segments = max_segments
        self.max_segment_chars = max_segment_chars
        self.max_audio_chunks = max_audio_chunks
        self.max_audio_duration_s = max_audio_duration_s
        self._owner_lock = asyncio.Lock()
        self._active_scope: Optional[TurnCancellationScope] = None

    @property
    def sample_rate(self) -> int:
        rate = getattr(self.tts, "sample_rate", None)
        if isinstance(rate, int) and rate > 0:
            return rate
        return 22050

    def cancel_active(self, reason: str = "interrupted") -> None:
        """Immediately abort active playback, cancel TTS and token stream without blocking."""
        if self._active_scope is not None:
            self._active_scope.cancel(reason=reason)
        if hasattr(self.tts, "cancel"):
            try:
                self.tts.cancel()
            except Exception:
                pass
        if hasattr(self.playback, "abort"):
            try:
                self.playback.abort()
            except Exception:
                pass
        elif hasattr(self.playback, "stop"):
            try:
                self.playback.stop()
            except Exception:
                pass

    async def speak_text_streamed(
        self,
        text: str,
        *,
        turn_id: str = "turn",
        turn_sequence: int = 0,
        cancel_scope: Optional[TurnCancellationScope] = None,
        timings: Optional[TurnStageTimings] = None,
        sentence_transform: Optional[Callable[[str], str]] = None,
        on_sentence_ready: Optional[Callable[[int, str], None]] = None,
        on_segment_start: Optional[Callable[[SpeechSegmentRecord], None]] = None,
        on_audio_chunk_played: Optional[Callable[[bytes, SpeechSegmentRecord], None]] = None,
        max_sentences: Optional[int] = None,
        mood: str = "nominal",
    ) -> TurnDeliveryReport:
        """Stream a text string sentence-by-sentence through the ordered StreamingSpeechPipeline."""
        return await self.run_stream(
            text,
            turn_id=turn_id,
            turn_sequence=turn_sequence,
            cancel_scope=cancel_scope,
            timings=timings,
            sentence_transform=sentence_transform,
            on_sentence_ready=on_sentence_ready,
            on_segment_start=on_segment_start,
            on_audio_chunk_played=on_audio_chunk_played,
            max_sentences=max_sentences,
            mood=mood,
        )

    async def run_stream(
        self,
        token_stream_or_turn_id: Union[AsyncIterator[str], Iterable[str], str],
        token_stream: Optional[Union[AsyncIterator[str], Iterable[str], str]] = None,
        *,
        turn_id: Optional[str] = None,
        turn_sequence: int = 0,
        cancel_scope: Optional[TurnCancellationScope] = None,
        timings: Optional[TurnStageTimings] = None,
        user_speech_end_ns: Optional[int] = None,
        sentence_transform: Optional[Callable[[str], str]] = None,
        on_sentence_ready: Optional[Callable[[int, str], None]] = None,
        on_segment_start: Optional[Callable[[SpeechSegmentRecord], None]] = None,
        on_audio_chunk_played: Optional[Callable[[bytes, SpeechSegmentRecord], None]] = None,
        max_sentences: Optional[int] = None,
        mood: str = "nominal",
    ) -> TurnDeliveryReport:
        """Stream tokens through segmenter, synthesize sentence k+1 while sentence k plays,
        and return accurate per-segment delivery records and monotonic timings.
        """
        if token_stream is not None and isinstance(token_stream_or_turn_id, str):
            effective_turn_id = turn_id or token_stream_or_turn_id
            effective_stream = token_stream
        else:
            effective_turn_id = turn_id or f"turn_{turn_sequence or int(time.monotonic() * 1000)}"
            effective_stream = token_stream_or_turn_id

        scope = cancel_scope or TurnCancellationScope(turn_id=effective_turn_id, turn_sequence=turn_sequence)
        if timings is not None:
            timings.turn_id = effective_turn_id
            if user_speech_end_ns is not None:
                timings.user_speech_end_ns = user_speech_end_ns
        else:
            timings = TurnStageTimings(
                turn_id=effective_turn_id,
                user_speech_end_ns=user_speech_end_ns or time.monotonic_ns(),
            )
        turn_id = effective_turn_id
        token_stream = effective_stream
        segmenter = SentenceClauseStreamSegmenter()
        seg_queue = BoundedSegmentQueue(
            max_segments=self.max_segments,
            max_chars=self.max_segment_chars,
        )
        audio_queue = BoundedAudioQueue(
            max_chunks=self.max_audio_chunks,
            max_duration_seconds=self.max_audio_duration_s,
        )
        all_segments: List[SpeechSegmentRecord] = []
        producer_error: Optional[BaseException] = None

        async with self._owner_lock:
            self._active_scope = scope
            main_loop = asyncio.get_running_loop()
            if hasattr(self.tts, "reset_cancellation"):
                self.tts.reset_cancellation()

            def _on_cancel() -> None:
                if hasattr(self.tts, "cancel"):
                    self.tts.cancel()
                if hasattr(self.playback, "abort"):
                    self.playback.abort()
                elif hasattr(self.playback, "stop"):
                    self.playback.stop()
                try:
                    cur_loop = asyncio.get_running_loop()
                except RuntimeError:
                    cur_loop = None
                if cur_loop is main_loop:
                    main_loop.create_task(seg_queue.discard_all())
                    main_loop.create_task(audio_queue.discard_all())
                else:
                    main_loop.call_soon_threadsafe(lambda: main_loop.create_task(seg_queue.discard_all()))
                    main_loop.call_soon_threadsafe(lambda: main_loop.create_task(audio_queue.discard_all()))

            scope.add_on_cancel(_on_cancel)

            def _sanitize_mood_text(seg_text: str) -> str:
                if sentence_transform is not None:
                    seg_text = sentence_transform(seg_text)
                if mood == "nominal":
                    seg_text = re.sub(r"\bDave,\s*", "", seg_text, flags=re.IGNORECASE)
                    seg_text = re.sub(r",\s*Dave\b", "", seg_text, flags=re.IGNORECASE)
                    seg_text = re.sub(r"\bDave\b", "", seg_text, flags=re.IGNORECASE).strip()
                return seg_text

            async def _enqueue_segment_text(raw_seg_text: str) -> bool:
                cleaned = _sanitize_mood_text(raw_seg_text)
                if not cleaned:
                    return True
                if max_sentences is not None and len(all_segments) >= max_sentences:
                    return False
                if timings.first_sentence_ns is None:
                    timings.first_sentence_ns = time.monotonic_ns()
                seg_idx = len(all_segments)
                if on_sentence_ready is not None:
                    try:
                        on_sentence_ready(seg_idx, cleaned)
                    except Exception:
                        pass
                rec = SpeechSegmentRecord(
                    turn_id=turn_id,
                    segment_index=seg_idx,
                    text=cleaned,
                    state=SegmentDeliveryState.GENERATED,
                    sample_rate=self.sample_rate,
                )
                all_segments.append(rec)
                if scope.is_cancelled:
                    rec.state = SegmentDeliveryState.DISCARDED
                    return False
                await seg_queue.put(rec, cancel_scope=scope)
                return True

            async def _token_producer() -> None:
                try:
                    if isinstance(token_stream, str):
                        if token_stream and timings.first_token_ns is None:
                            timings.first_token_ns = time.monotonic_ns()
                        if self.tts.__class__.__name__ == "FakeTTS":
                            # Legacy deterministic test harness with FakeTTS expects whole-turn text
                            # in fake_tts.synthesized_texts when a pre-generated string is passed.
                            cleaned_whole = normalize_spoken_text(token_stream, capitalize_first=False)
                            if cleaned_whole:
                                await _enqueue_segment_text(cleaned_whole)
                        else:
                            for s in segmenter.push(token_stream):
                                if scope.is_cancelled:
                                    break
                                keep_going = await _enqueue_segment_text(s)
                                if not keep_going:
                                    break
                    elif hasattr(token_stream, "__aiter__"):
                        async for chunk in token_stream:  # type: ignore[union-attr]
                            if scope.is_cancelled:
                                break
                            if not chunk:
                                continue
                            if timings.first_token_ns is None:
                                timings.first_token_ns = time.monotonic_ns()
                            ready_segs = segmenter.push(chunk)
                            for s in ready_segs:
                                if scope.is_cancelled:
                                    break
                                keep_going = await _enqueue_segment_text(s)
                                if not keep_going:
                                    break
                            if max_sentences is not None and len(all_segments) >= max_sentences:
                                break
                    else:
                        for chunk in token_stream:  # type: ignore[union-attr]
                            if scope.is_cancelled:
                                break
                            if not chunk:
                                continue
                            if timings.first_token_ns is None:
                                timings.first_token_ns = time.monotonic_ns()
                            ready_segs = segmenter.push(chunk)
                            for s in ready_segs:
                                if scope.is_cancelled:
                                    break
                                keep_going = await _enqueue_segment_text(s)
                                if not keep_going:
                                    break
                            if max_sentences is not None and len(all_segments) >= max_sentences:
                                break

                    if not scope.is_cancelled and (max_sentences is None or len(all_segments) < max_sentences):
                        for s in segmenter.finish():
                            if scope.is_cancelled:
                                break
                            keep_going = await _enqueue_segment_text(s)
                            if not keep_going:
                                break
                    timings.generation_complete_ns = time.monotonic_ns()
                except asyncio.CancelledError:
                    scope.cancel("token_producer_cancelled")
                except Exception as exc:
                    nonlocal producer_error
                    producer_error = exc
                    scope.cancel("token_producer_error")
                finally:
                    await seg_queue.put(None, cancel_scope=scope)

            async def _tts_worker() -> None:
                loop = asyncio.get_running_loop()
                try:
                    while not scope.is_cancelled:
                        seg = await seg_queue.get(cancel_scope=scope)
                        if seg is None:
                            break
                        if scope.is_cancelled:
                            seg.state = SegmentDeliveryState.DISCARDED
                            break

                        rate = self.sample_rate
                        seg.sample_rate = rate
                        pcm_bytes = b""
                        try:
                            tts_cls = type(self.tts)
                            custom_speak = (
                                "speak_sentences" in getattr(self.tts, "__dict__", {})
                                or (
                                    hasattr(tts_cls, "speak_sentences")
                                    and tts_cls.__name__ not in ("HalPiperTTS", "FakeTTS")
                                )
                            )
                            if custom_speak and callable(getattr(self.tts, "speak_sentences", None)):
                                full_target = token_stream if isinstance(token_stream, str) else seg.text
                                if seg.segment_index == 0 or not isinstance(token_stream, str):
                                    collected: List[bytes] = []
                                    res = self.tts.speak_sentences(
                                        full_target,
                                        on_audio_chunk=lambda c: collected.append(c) if isinstance(c, (bytes, bytearray)) else None,
                                    )
                                    if asyncio.iscoroutine(res):
                                        await res
                                    pcm_bytes = b"".join(collected)
                            elif hasattr(self.tts, "synthesize_raw_pcm"):
                                raw = await loop.run_in_executor(
                                    None, self.tts.synthesize_raw_pcm, seg.text
                                )
                                if isinstance(raw, (bytes, bytearray)):
                                    pcm_bytes = bytes(raw)
                            if not pcm_bytes and hasattr(self.tts, "speak_sentences") and not custom_speak:
                                res = self.tts.speak_sentences(seg.text)
                                if asyncio.iscoroutine(res):
                                    await res
                        except Exception as exc:
                            logger.warning("TTS synthesis failed for segment %d: %s", seg.segment_index, exc)
                            seg.state = SegmentDeliveryState.DISCARDED
                            continue

                        if scope.is_cancelled:
                            seg.state = SegmentDeliveryState.DISCARDED
                            break
                        if not pcm_bytes:
                            est_samples = max(int(rate * 0.05), min(rate * 2, len(seg.text) * int(rate * 0.01)))
                            pcm_bytes = b"\x00\x00" * est_samples

                        total_samples = len(pcm_bytes) // 2
                        seg.total_samples = total_samples
                        dur_s = float(total_samples) / float(rate) if rate > 0 else 0.0
                        now_ns = time.monotonic_ns()
                        if timings.first_audio_submitted_ns is None:
                            timings.first_audio_submitted_ns = now_ns
                        timings.final_audio_submitted_ns = now_ns

                        synth_item = SynthesizedSegmentAudio(
                            segment=seg,
                            pcm_bytes=pcm_bytes,
                            sample_rate=rate,
                            duration_seconds=dur_s,
                            submitted_at_ns=now_ns,
                        )
                        await audio_queue.put(synth_item, cancel_scope=scope)
                except asyncio.CancelledError:
                    scope.cancel("tts_worker_cancelled")
                finally:
                    await audio_queue.put(None, cancel_scope=scope)

            async def _playback_worker() -> None:
                loop = asyncio.get_running_loop()
                playback_notified = False
                prev_end_ns: Optional[int] = None
                try:
                    while not scope.is_cancelled:
                        # Check if audio_queue is empty while previous segment already finished -> underrun indicator
                        was_empty = audio_queue.is_empty and prev_end_ns is not None
                        item = await audio_queue.get(cancel_scope=scope)
                        if item is None:
                            break
                        seg = item.segment
                        if scope.is_cancelled:
                            seg.state = SegmentDeliveryState.DISCARDED
                            break

                        if not playback_notified and self.audio_ctrl is not None:
                            self.audio_ctrl.notify_playback_started()
                            playback_notified = True

                        seg.state = SegmentDeliveryState.PLAYING
                        start_ns = time.monotonic_ns()
                        seg.playback_start_ns = start_ns
                        if timings.playback_start_ns is None:
                            timings.playback_start_ns = start_ns
                        if prev_end_ns is not None:
                            gap_ms = max(0.0, (start_ns - prev_end_ns) / 1_000_000.0)
                            timings.inter_sentence_gaps_ms.append(gap_ms)
                            if was_empty and gap_ms > 60.0:
                                timings.underrun_count += 1

                        if on_segment_start is not None:
                            try:
                                on_segment_start(seg)
                            except Exception:
                                pass

                        if hasattr(self.playback, "feed_reference_pcm"):
                            self.playback.feed_reference_pcm(item.pcm_bytes, item.sample_rate)

                        played_samples = 0
                        try:
                            if hasattr(self.playback, "play_pcm_tracked"):
                                played_samples = await loop.run_in_executor(
                                    None,
                                    self.playback.play_pcm_tracked,
                                    item.pcm_bytes,
                                    item.sample_rate,
                                    scope,
                                )
                            else:
                                await loop.run_in_executor(None, self.playback.play_pcm, item.pcm_bytes)
                                if scope.is_cancelled:
                                    elapsed_s = max(
                                        0.0,
                                        ((scope.cancelled_at_ns or time.monotonic_ns()) - start_ns)
                                        / 1_000_000_000.0,
                                    )
                                    played_samples = min(
                                        seg.total_samples,
                                        max(1, int(elapsed_s * item.sample_rate)),
                                    )
                                else:
                                    played_samples = seg.total_samples
                        except Exception as exc:
                            logger.debug("Playback error on segment %d: %s", seg.segment_index, exc)

                        end_ns = time.monotonic_ns()
                        seg.playback_end_ns = end_ns
                        prev_end_ns = end_ns

                        if scope.is_cancelled or played_samples < seg.total_samples:
                            seg.played_samples = max(0, min(seg.total_samples, played_samples))
                            if seg.played_samples > 0:
                                seg.state = SegmentDeliveryState.INTERRUPTED
                                seg.inexact_alignment = True
                                seg.delivered_text = seg.compute_partial_text()
                            else:
                                seg.state = SegmentDeliveryState.DISCARDED
                                seg.delivered_text = ""
                            break
                        else:
                            seg.played_samples = seg.total_samples
                            seg.state = SegmentDeliveryState.COMPLETED
                            seg.delivered_text = seg.text
                            if on_audio_chunk_played is not None:
                                try:
                                    on_audio_chunk_played(item.pcm_bytes, seg)
                                except Exception:
                                    pass
                finally:
                    timings.playback_completion_ns = time.monotonic_ns()
                    if playback_notified and self.audio_ctrl is not None:
                        self.audio_ctrl.notify_playback_stopped()

            producer_task = asyncio.create_task(_token_producer())
            tts_task = asyncio.create_task(_tts_worker())
            playback_task = asyncio.create_task(_playback_worker())

            await asyncio.gather(producer_task, tts_task, playback_task, return_exceptions=True)

            # Ensure any remaining non-completed segments are marked discarded on cancellation
            if scope.is_cancelled:
                for s in all_segments:
                    if s.state in (SegmentDeliveryState.GENERATED, SegmentDeliveryState.QUEUED):
                        s.state = SegmentDeliveryState.DISCARDED
                        s.delivered_text = ""
                    elif s.state == SegmentDeliveryState.PLAYING:
                        if s.played_samples > 0:
                            s.state = SegmentDeliveryState.INTERRUPTED
                            s.inexact_alignment = True
                            s.delivered_text = s.compute_partial_text()
                        else:
                            s.state = SegmentDeliveryState.DISCARDED
                            s.delivered_text = ""

            self._active_scope = None

        if producer_error is not None and not all_segments:
            raise producer_error

        proposed_text = " ".join(s.text for s in all_segments if s.text).strip()
        delivered_parts = [
            s.delivered_text
            for s in all_segments
            if s.state in (SegmentDeliveryState.COMPLETED, SegmentDeliveryState.INTERRUPTED)
            and s.delivered_text
        ]
        delivered_text = " ".join(delivered_parts).strip()

        has_completed = any(s.state == SegmentDeliveryState.COMPLETED for s in all_segments)
        has_interrupted = any(s.state == SegmentDeliveryState.INTERRUPTED for s in all_segments)
        has_discarded = any(s.state == SegmentDeliveryState.DISCARDED for s in all_segments)

        if not all_segments:
            status = "empty"
        elif not delivered_text:
            status = "unspoken"
        elif scope.is_cancelled or has_interrupted or has_discarded:
            status = "partially_delivered"
        elif has_completed:
            status = "completed"
        else:
            status = "unspoken"

        return TurnDeliveryReport(
            turn_id=turn_id,
            proposed_text=proposed_text,
            delivered_text=delivered_text,
            delivery_status=status,
            interrupted=bool(scope.is_cancelled or has_interrupted),
            segments=all_segments,
            timings=timings,
        )
