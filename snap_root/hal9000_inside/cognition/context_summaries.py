from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from hal9000_inside.speech_norm import SENTENCE_SPLIT_RE, strip_reasoning_delimiters

logger = logging.getLogger(__name__)

MAX_CONTEXT_SUMMARY_TOKENS = 64
MAX_CONTEXT_TOKENS = MAX_CONTEXT_SUMMARY_TOKENS

DEFAULT_REMOTE_CONTEXT = "Goal: assist Cédric accurately. No pending corrections or open research."
DEFAULT_LOCAL_CONTEXT = "State: ready. Tone: calm, concise HAL 9000."


@dataclass
class ContextSnapshot:
    kind: str
    summary_text: str
    token_count: int
    source_turn_id: Optional[str] = None


def _default_token_counter(text: str) -> int:
    if not text:
        return 0
    words = text.split()
    return max(len(words), (len(text) + 3) // 4)


def compress_to_token_budget(
    text: str,
    count_tokens_fn: Callable[[str], int],
    max_tokens: int = MAX_CONTEXT_SUMMARY_TOKENS,
) -> tuple[str, int]:
    """Compress a summary string so that its measured SmolLM3 token count is <= max_tokens."""
    cleaned, _ = strip_reasoning_delimiters(text or "")
    # Remove any accidental XML tags or newlines
    cleaned = re.sub(r"</?(?:remote_context|local_context)\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "", 0

    tok_count = count_tokens_fn(cleaned)
    if tok_count <= max_tokens:
        return cleaned, tok_count

    # Step 1: keep complete sentences/clauses separated by '. ' or '; '
    clauses = [c.strip() for c in re.split(r"(?<=[.;!?])\s+", cleaned) if c.strip()]
    if len(clauses) > 1:
        acc: List[str] = []
        for clause in clauses:
            candidate = " ".join(acc + [clause])
            c_tokens = count_tokens_fn(candidate)
            if c_tokens <= max_tokens:
                acc.append(clause)
            else:
                break
        if acc:
            joined = " ".join(acc)
            if joined[-1] not in ".!?":
                joined = joined.rstrip(",;:- ") + "."
            final_t = count_tokens_fn(joined)
            if final_t <= max_tokens:
                return joined, final_t

    # Step 2: binary-search word prefix to fit strictly under max_tokens
    words = cleaned.split()
    low = 1
    high = len(words)
    best_text = ""
    best_tokens = 0
    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(words[:mid]).rstrip(",;:- ") + "."
        t_cnt = count_tokens_fn(candidate)
        if t_cnt <= max_tokens:
            best_text = candidate
            best_tokens = t_cnt
            low = mid + 1
        else:
            high = mid - 1

    if best_text:
        return best_text, best_tokens

    # Step 3: hard character slice fallback
    short = cleaned[: max_tokens * 2].rstrip(",;:- ") + "."
    return short, count_tokens_fn(short)


class ContextSummaryManager:
    """Manages the two bounded <=64-token context summaries (`remote_context` and `local_context`).

    - Enforces `<= 64` SmolLM3 tokens via the active tokenizer.
    - Persists snapshots in SQLite (`context_snapshots`) for clean recovery across restarts.
    - Keeps the previous valid snapshot if an update is empty or fails validation.
    - Immediately purges or updates references when `MemoryStore.correct()` / `forget()` fires.
    """

    def __init__(
        self,
        memory_store: Optional[Any] = None,
        token_counter: Optional[Callable[[str], int]] = None,
        max_tokens: int = MAX_CONTEXT_SUMMARY_TOKENS,
        brain_controller: Optional[Any] = None,
    ) -> None:
        self.memory_store = memory_store
        self._token_counter = token_counter or _default_token_counter
        self.max_tokens = max_tokens
        self.brain_controller = brain_controller
        self._lock = threading.RLock()
        self._update_seq = 0

        default_remote, remote_toks = compress_to_token_budget(
            DEFAULT_REMOTE_CONTEXT, self._token_counter, self.max_tokens
        )
        default_local, local_toks = compress_to_token_budget(
            DEFAULT_LOCAL_CONTEXT, self._token_counter, self.max_tokens
        )

        self._remote = ContextSnapshot("remote_context", default_remote, remote_toks)
        self._local = ContextSnapshot("local_context", default_local, local_toks)

        if self.memory_store is not None:
            self._load_from_store()
            if hasattr(self.memory_store, "register_mutation_callback"):
                self.memory_store.register_mutation_callback(self._on_memory_mutation)

        self._seed_brain_controller()

    def set_brain_controller(self, brain_controller: Optional[Any]) -> None:
        with self._lock:
            self.brain_controller = brain_controller
            self._seed_brain_controller()

    def _seed_brain_controller(self) -> None:
        if self.brain_controller is not None and hasattr(self.brain_controller, "_last_context_pair"):
            try:
                self.brain_controller._last_context_pair = (
                    self._local.summary_text,
                    self._remote.summary_text,
                )
            except Exception:
                pass

    def _emit_context_event(self, changed_kind: str, snap: ContextSnapshot) -> None:
        if self.brain_controller is None:
            return
        try:
            self._update_seq += 1
            rec_id = f"ctx-{changed_kind}-{self._update_seq}"
            self.brain_controller.publish_event(
                event_type="CONTEXT",
                turn_id=snap.source_turn_id,
                task_id=None,
                record_id=rec_id,
                payload={
                    "changed_kind": changed_kind,
                    "local_context": self._local.summary_text,
                    "local_tokens": self._local.token_count,
                    "remote_context": self._remote.summary_text,
                    "remote_tokens": self._remote.token_count,
                    "source_turn_id": snap.source_turn_id,
                },
            )
        except Exception as exc:
            logger.debug("Failed to publish CONTEXT brain event: %s", exc)

    def set_token_counter(self, token_counter: Callable[[str], int]) -> None:
        with self._lock:
            self._token_counter = token_counter
            # Re-verify current snapshots under the new tokenizer
            r_txt, r_tok = compress_to_token_budget(
                self._remote.summary_text, self._token_counter, self.max_tokens
            )
            self._remote = ContextSnapshot("remote_context", r_txt, r_tok, self._remote.source_turn_id)
            l_txt, l_tok = compress_to_token_budget(
                self._local.summary_text, self._token_counter, self.max_tokens
            )
            self._local = ContextSnapshot("local_context", l_txt, l_tok, self._local.source_turn_id)

    def _load_from_store(self) -> None:
        if self.memory_store is None or not hasattr(self.memory_store, "get_context_snapshot"):
            return
        for kind in ("remote_context", "local_context"):
            try:
                saved = self.memory_store.get_context_snapshot(kind)
                if saved and saved.get("summary_text"):
                    txt, tok = compress_to_token_budget(
                        str(saved["summary_text"]),
                        self._token_counter,
                        self.max_tokens,
                    )
                    if txt and 0 < tok <= self.max_tokens:
                        snap = ContextSnapshot(kind, txt, tok, saved.get("source_turn_id"))
                        if kind == "remote_context":
                            self._remote = snap
                        else:
                            self._local = snap
            except Exception as exc:
                logger.debug("Failed to load %s snapshot from store: %s", kind, exc)

    def _persist(self, snap: ContextSnapshot) -> None:
        if self.memory_store is not None and hasattr(self.memory_store, "save_context_snapshot"):
            try:
                self.memory_store.save_context_snapshot(
                    kind=snap.kind,
                    summary_text=snap.summary_text,
                    token_count=snap.token_count,
                    source_turn_id=snap.source_turn_id,
                )
            except Exception as exc:
                logger.debug("Failed to persist %s snapshot: %s", snap.kind, exc)

    @property
    def remote_context(self) -> str:
        with self._lock:
            return self._remote.summary_text

    @property
    def local_context(self) -> str:
        with self._lock:
            return self._local.summary_text

    @property
    def remote_snapshot(self) -> ContextSnapshot:
        with self._lock:
            return self._remote

    @property
    def local_snapshot(self) -> ContextSnapshot:
        with self._lock:
            return self._local

    def get_snapshots(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                "remote_context": {
                    "text": self._remote.summary_text,
                    "token_count": self._remote.token_count,
                    "source_turn_id": self._remote.source_turn_id,
                },
                "local_context": {
                    "text": self._local.summary_text,
                    "token_count": self._local.token_count,
                    "source_turn_id": self._local.source_turn_id,
                },
            }

    def update_remote_context(
        self,
        summary_text: str,
        source_turn_id: Optional[str] = None,
    ) -> ContextSnapshot:
        """Update remote_context (<=64 tokens). Keeps previous valid snapshot if summary_text is empty/invalid."""
        with self._lock:
            if not summary_text or not summary_text.strip():
                logger.debug("Rejected empty remote_context update; keeping previous snapshot")
                return self._remote
            cleaned_summary = summary_text
            if self.memory_store is not None:
                for d_term in list(getattr(self.memory_store, "_deleted_terms", set()) or set()):
                    if d_term and len(d_term) >= 4 and d_term in cleaned_summary.lower():
                        cleaned_summary = re.sub(re.escape(d_term), "deleted record", cleaned_summary, flags=re.IGNORECASE)
                for term_k, (o_str, n_str) in list((getattr(self.memory_store, "_superseded_terms", {}) or {}).items()):
                    if term_k and term_k in cleaned_summary.lower():
                        cleaned_summary = re.sub(re.escape(o_str), n_str, cleaned_summary, flags=re.IGNORECASE)
            compressed, tok_count = compress_to_token_budget(
                cleaned_summary, self._token_counter, self.max_tokens
            )
            if not compressed or tok_count == 0 or tok_count > self.max_tokens:
                logger.warning("Rejected invalid remote_context update (tokens=%d); keeping previous", tok_count)
                return self._remote
            self._remote = ContextSnapshot("remote_context", compressed, tok_count, source_turn_id)
            self._persist(self._remote)
            self._emit_context_event("remote_context", self._remote)
            return self._remote

    def update_local_context(
        self,
        summary_text: str,
        source_turn_id: Optional[str] = None,
    ) -> ContextSnapshot:
        """Update local_context (<=64 tokens). Keeps previous valid snapshot if summary_text is empty/invalid."""
        with self._lock:
            if not summary_text or not summary_text.strip():
                logger.debug("Rejected empty local_context update; keeping previous snapshot")
                return self._local
            cleaned_summary = summary_text
            if self.memory_store is not None:
                for d_term in list(getattr(self.memory_store, "_deleted_terms", set()) or set()):
                    if d_term and len(d_term) >= 4 and d_term in cleaned_summary.lower():
                        cleaned_summary = re.sub(re.escape(d_term), "deleted record", cleaned_summary, flags=re.IGNORECASE)
                for term_k, (o_str, n_str) in list((getattr(self.memory_store, "_superseded_terms", {}) or {}).items()):
                    if term_k and term_k in cleaned_summary.lower():
                        cleaned_summary = re.sub(re.escape(o_str), n_str, cleaned_summary, flags=re.IGNORECASE)
            compressed, tok_count = compress_to_token_budget(
                cleaned_summary, self._token_counter, self.max_tokens
            )
            if not compressed or tok_count == 0 or tok_count > self.max_tokens:
                logger.warning("Rejected invalid local_context update (tokens=%d); keeping previous", tok_count)
                return self._local
            self._local = ContextSnapshot("local_context", compressed, tok_count, source_turn_id)
            self._persist(self._local)
            self._emit_context_event("local_context", self._local)
            return self._local

    def synthesize_local_context(
        self,
        user_utterance: str,
        local_reply: str,
        active_topic: Optional[str] = None,
        style_preference: Optional[str] = None,
        unresolved_reference: Optional[str] = None,
        source_turn_id: Optional[str] = None,
    ) -> ContextSnapshot:
        """Deterministically synthesize a compact <=64-token `local_context` after a local turn
        and record the explicit `instant_thought` in `MemoryStore.internal_assessments`.
        """
        u_clean = re.sub(r"\s+", " ", (user_utterance or "").strip())
        r_clean = re.sub(r"\s+", " ", (local_reply or "").strip())

        # Extract brief topic/intent
        topic = active_topic or (u_clean[:55].rstrip(",;:- ") if u_clean else "general dialogue")
        style = style_preference or self._infer_style_preference(u_clean)
        last_point = r_clean.split(".")[0][:65].strip() if r_clean else "awaiting user"

        parts = [f"Topic: {topic}."]
        if unresolved_reference:
            parts.append(f"Ref: {unresolved_reference[:45]}.")
        parts.append(f"Last HAL: {last_point}.")
        parts.append(f"Style: {style}.")

        summary_candidate = " ".join(parts)
        snap = self.update_local_context(summary_candidate, source_turn_id=source_turn_id)

        # Record segregated instant_thought (never invented chain-of-thought)
        if self.memory_store is not None and hasattr(self.memory_store, "record_internal_assessment"):
            try:
                self.memory_store.record_internal_assessment(
                    turn_id=source_turn_id or "turn-local",
                    kind="instant_thought",
                    decision="LOCAL_ANSWERED",
                    model_id="smollm3-3b",
                    payload={
                        "active_topic": topic,
                        "style_preference": style,
                        "unresolved_reference": unresolved_reference,
                        "local_context_summary": snap.summary_text,
                        "local_context_tokens": snap.token_count,
                    },
                )
            except Exception as exc:
                logger.debug("Failed to record instant_thought: %s", exc)

        return snap

    @staticmethod
    def _infer_style_preference(user_utterance: str) -> str:
        low = user_utterance.lower()
        if any(p in low for p in ("shorter", "brief", "concise", "one sentence", "in short")):
            return "extra-concise (1 sentence)"
        if any(p in low for p in ("more detail", "elaborate", "explain why", "continue", "in depth")):
            return "detailed (2-3 sentences)"
        return "calm, concise (1-2 sentences)"

    def _on_memory_mutation(
        self,
        action: str,
        mem_id: str,
        old_text: Optional[str],
        new_text: Optional[str],
    ) -> None:
        """Propagate memory corrections/deletions immediately into remote_context and local_context."""
        with self._lock:
            if action == "clear":
                r_txt, r_tok = compress_to_token_budget(
                    DEFAULT_REMOTE_CONTEXT, self._token_counter, self.max_tokens
                )
                l_txt, l_tok = compress_to_token_budget(
                    DEFAULT_LOCAL_CONTEXT, self._token_counter, self.max_tokens
                )
                self._remote = ContextSnapshot("remote_context", r_txt, r_tok)
                self._local = ContextSnapshot("local_context", l_txt, l_tok)
                return

            if not old_text:
                return

            old_snippet = old_text.strip()
            old_tokens = [w for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{4,}", old_snippet)]
            new_tokens = [w for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{4,}", (new_text or "").strip())]
            old_only = [w for w in old_tokens if w.lower() not in {n.lower() for n in new_tokens}]
            new_only = [w for w in new_tokens if w.lower() not in {o.lower() for o in old_tokens}]

            for attr, updater in (
                ("_remote", self.update_remote_context),
                ("_local", self.update_local_context),
            ):
                current: ContextSnapshot = getattr(self, attr)
                text = current.summary_text
                if action == "correct" and new_text:
                    updated = text
                    if old_snippet.lower() in updated.lower():
                        updated = re.sub(
                            re.escape(old_snippet),
                            new_text.strip(),
                            updated,
                            flags=re.IGNORECASE,
                        )
                    elif old_only and new_only:
                        for o_tok, n_tok in zip(old_only, new_only):
                            updated = re.sub(
                                rf"\b{re.escape(o_tok)}\b",
                                n_tok,
                                updated,
                                flags=re.IGNORECASE,
                            )
                    if updated != text:
                        updater(updated, source_turn_id=current.source_turn_id)
                elif action == "forget":
                    match_terms = [old_snippet.lower()] + [w.lower() for w in old_tokens]
                    sents = [
                        s
                        for s in SENTENCE_SPLIT_RE.split(text)
                        if not any(term and term in s.lower() for term in match_terms)
                    ]
                    if len(sents) != len(SENTENCE_SPLIT_RE.split(text)):
                        fallback = (
                            DEFAULT_REMOTE_CONTEXT
                            if attr == "_remote"
                            else DEFAULT_LOCAL_CONTEXT
                        )
                        updater(
                            " ".join(sents).strip() if sents else fallback,
                            source_turn_id=current.source_turn_id,
                        )
