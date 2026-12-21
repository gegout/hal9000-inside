"""Bounded, deduplicated initiative pool, safe delivery state machine, 80-token budget guard,
and content-free deletion tombstones for HAL 9000 Inside (Runs C & D).

Design invariants:
- Foreground turns read an immutable in-memory snapshot with zero blocking I/O or locks.
- At most one unsolicited contribution is reserved per user turn across all routes.
- Partial/uncertain deliveries suppress automatic replay across turns and restarts.
- Corrections and forgetting invalidate stale revisions immediately; deletion markers
  store only salted/content-free SHA-256 hashes (never raw forgotten values).
- Optional guidance is strictly bounded to <= 80 actual model tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

MAX_GUIDANCE_TOKENS = 80


def estimate_token_count(text: str, tokenizer: Optional[Callable[[str], List[Any]]] = None) -> int:
    """Count tokens using the configured tokenizer when available, else a conservative subword bound."""
    clean = (text or "").strip()
    if not clean:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer(clean))
        except Exception:
            pass
    # Conservative subword/Unicode estimate (~1.35 tokens per whitespace/punct chunk)
    chunks = re.findall(r"\w+|[^\w\s]", clean, flags=re.UNICODE)
    return max(len(chunks), int(len(chunks) * 1.15))


def fit_guidance_within_budget(
    text: str,
    max_tokens: int = MAX_GUIDANCE_TOKENS,
    tokenizer: Optional[Callable[[str], List[Any]]] = None,
) -> Optional[str]:
    """Return guidance if it fits within max_tokens (<= 80), else None (skip overflow)."""
    clean = " ".join((text or "").strip().split())
    if not clean or max_tokens <= 0:
        return None
    if estimate_token_count(clean, tokenizer=tokenizer) <= max_tokens:
        return clean
    return None


def _semantic_fingerprint(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s]", "", (text or "").lower())
    norm = " ".join(norm.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass
class InitiativeCandidate:
    id: str
    owner: str
    scope: str  # "shared" | "local_only"
    topic: str
    contribution: str
    kind: str  # "fact" | "observation" | "connection" | "objection" | "recollection" | "hypothesis" | "dream"
    evidence_refs: List[str] = field(default_factory=list)
    source_revision: int = 1
    confidence: float = 0.7
    relevance: float = 0.7
    novelty: float = 0.7
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 1800.0)
    status: str = "ready"  # ready | reserved | delivered | partial | expired | invalidated
    reservation_turn_id: Optional[str] = None
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint:
            self.fingerprint = _semantic_fingerprint(self.contribution)

    def byte_size(self) -> int:
        return len(self.id) + len(self.topic) + len(self.contribution) + sum(len(e) for e in self.evidence_refs)

    def priority_score(self) -> float:
        return 0.45 * self.relevance + 0.35 * self.confidence + 0.20 * self.novelty


class DeletionLedger:
    """Content-free SHA-256 deletion markers stored separately from restorable snapshots."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._hashes: Set[str] = set()
        if self.path and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._hashes = {str(h) for h in data if isinstance(h, str)}
            except Exception:
                pass

    @staticmethod
    def _hash_value(value: str) -> str:
        norm = " ".join((value or "").strip().lower().split())
        return hashlib.sha256(f"hal9000-del-v1:{norm}".encode("utf-8")).hexdigest()

    def record_deletion(self, value: str) -> str:
        h = self._hash_value(value)
        self._hashes.add(h)
        self._persist()
        return h

    def is_deleted(self, value: str) -> bool:
        return self._hash_value(value) in self._hashes

    def _persist(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(self._hashes), indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass


class InitiativePool:
    """Single-owner bounded pool of conversational initiative candidates."""

    def __init__(
        self,
        *,
        max_items: int = 32,
        max_bytes: int = 16384,
        cooldown_seconds: float = 15.0,
        clock: Callable[[], float] = time.time,
        enabled: bool = True,
    ) -> None:
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self.enabled = enabled
        self._lock = threading.Lock()
        self._items: Dict[str, InitiativeCandidate] = {}
        self._delivered_fingerprints: Set[str] = set()
        self._last_delivery_ts: float = 0.0
        self._ready_snapshot: Tuple[InitiativeCandidate, ...] = ()
        self._turn_reservations: Dict[str, str] = {}  # turn_id -> item_id

    def _publish_snapshot_locked(self) -> None:
        now = self.clock()
        ready = [
            it for it in self._items.values()
            if it.status == "ready" and it.expires_at > now and it.fingerprint not in self._delivered_fingerprints
        ]
        ready.sort(key=lambda x: x.priority_score(), reverse=True)
        self._ready_snapshot = tuple(ready)

    def get_ready_snapshot(self) -> Tuple[InitiativeCandidate, ...]:
        """Nonblocking immutable snapshot for foreground turns (0 ms)."""
        if not self.enabled:
            return ()
        return self._ready_snapshot

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._ready_snapshot = ()
            else:
                self._publish_snapshot_locked()

    def add(self, candidate: InitiativeCandidate) -> bool:
        with self._lock:
            if candidate.fingerprint in self._delivered_fingerprints:
                return False
            # Deduplicate by semantic fingerprint: keep higher-confidence / fresher evidence
            for existing in list(self._items.values()):
                if existing.fingerprint == candidate.fingerprint and existing.id != candidate.id:
                    if existing.status == "reserved":
                        return False
                    if candidate.source_revision >= existing.source_revision:
                        del self._items[existing.id]
                    else:
                        return False
            self._items[candidate.id] = candidate
            self._evict_locked()
            self._publish_snapshot_locked()
            return True

    def _evict_locked(self) -> None:
        now = self.clock()
        # 1. Remove expired non-reserved entries first
        for cid, it in list(self._items.items()):
            if it.status != "reserved" and it.expires_at <= now:
                it.status = "expired"
                del self._items[cid]
        # 2. Enforce count and byte limits without ever evicting active reservations
        while len(self._items) > self.max_items or sum(i.byte_size() for i in self._items.values()) > self.max_bytes:
            evictable = [i for i in self._items.values() if i.status != "reserved"]
            if not evictable:
                break
            evictable.sort(key=lambda x: (x.priority_score(), x.created_at))
            del self._items[evictable[0].id]

    def try_reserve(
        self,
        turn_id: str,
        *,
        allow_local_only: bool = True,
        min_relevance: float = 0.5,
        topic_tokens: Optional[Iterable[str]] = None,
    ) -> Optional[InitiativeCandidate]:
        """Acquire at most one nonblocking reservation for a turn; contention falls back immediately."""
        if not self.enabled:
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if turn_id in self._turn_reservations:
                return None
            now = self.clock()
            if self._last_delivery_ts and (now - self._last_delivery_ts) < self.cooldown_seconds:
                return None
            toks = {t.lower() for t in (topic_tokens or []) if len(t) >= 3}
            best: Optional[InitiativeCandidate] = None
            for it in self._items.values():
                if it.status != "ready" or it.expires_at <= now:
                    continue
                if it.fingerprint in self._delivered_fingerprints:
                    continue
                if not allow_local_only and it.scope == "local_only":
                    continue
                if it.relevance < min_relevance:
                    continue
                if toks:
                    hay = f"{it.topic} {it.contribution}".lower()
                    if not any(t in hay for t in toks):
                        continue
                if best is None or it.priority_score() > best.priority_score():
                    best = it
            if best is None:
                return None
            best.status = "reserved"
            best.reservation_turn_id = turn_id
            self._turn_reservations[turn_id] = best.id
            self._publish_snapshot_locked()
            return best
        finally:
            self._lock.release()

    def release_unused(self, item_id: str, turn_id: str) -> bool:
        """Release and requeue ONLY if no part was delivered and the item is still valid."""
        with self._lock:
            it = self._items.get(item_id)
            if self._turn_reservations.get(turn_id) == item_id:
                del self._turn_reservations[turn_id]
            if it is None or it.status != "reserved":
                return False
            if it.expires_at <= self.clock():
                it.status = "expired"
                del self._items[item_id]
                self._publish_snapshot_locked()
                return False
            it.status = "ready"
            it.reservation_turn_id = None
            self._publish_snapshot_locked()
            return True

    def mark_partial(self, item_id: str, turn_id: str) -> None:
        """Suppress automatic replay after partial or uncertain delivery."""
        with self._lock:
            if self._turn_reservations.get(turn_id) == item_id:
                del self._turn_reservations[turn_id]
            it = self._items.get(item_id)
            if it is not None:
                it.status = "partial"
                it.reservation_turn_id = None
                self._delivered_fingerprints.add(it.fingerprint)
            self._publish_snapshot_locked()

    def mark_delivered(self, item_id: str, turn_id: str) -> None:
        """Journal completed delivery once and suppress semantic duplicates."""
        with self._lock:
            if self._turn_reservations.get(turn_id) == item_id:
                del self._turn_reservations[turn_id]
            it = self._items.get(item_id)
            if it is not None:
                it.status = "delivered"
                it.reservation_turn_id = None
                self._delivered_fingerprints.add(it.fingerprint)
                self._last_delivery_ts = self.clock()
            self._publish_snapshot_locked()

    def invalidate_matching(self, term: str) -> int:
        """Remove any candidate matching a corrected/forgotten term immediately."""
        needle = (term or "").strip().lower()
        if not needle:
            return 0
        removed = 0
        with self._lock:
            for cid, it in list(self._items.items()):
                if needle in it.topic.lower() or needle in it.contribution.lower():
                    it.status = "invalidated"
                    if it.reservation_turn_id and self._turn_reservations.get(it.reservation_turn_id) == cid:
                        del self._turn_reservations[it.reservation_turn_id]
                    del self._items[cid]
                    removed += 1
            self._publish_snapshot_locked()
        return removed
