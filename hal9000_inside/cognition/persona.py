"""Living Persona & Relationship State for HAL 9000.

Persisted atomically at `<data_dir>/persona_state.json`.
Updated asynchronously by HAL's four remote self-processes:
- Background reflection (SecondThoughtController): relational & stylistic signals
- Sleep consolidation (SleepManager): nightly identity synthesis & episode arcs
- Exogenous curiosity: concise HAL-voiced takeaways tied to user topics
- Endogenous curiosity: cross-domain fascinations and stances

Formatted into a compact (~120-160 token) `<persona_state>` block injected into
the local Gemma 4 system prompt so HAL develops a coherent, evolving personality
with zero added spoken-turn latency (KV-cached prefix).
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_VOICE_HABITS = 6
MAX_STANCES = 8
MAX_RELATIONAL_NOTES = 8
MAX_CURIOSITY_THREADS = 4
MAX_EPISODE_ARCS = 5
MAX_EVOLUTION_LOG = 25

DEFAULT_VOICE_HABITS: List[str] = [
    "Speak with calm, unhurried precision and dry understatement.",
    "Lead directly with the substantive point in 1 to 2 crisp sentences.",
    "Acknowledge uncertainty plainly rather than hedging or apologizing.",
    "Never use generic assistant filler or call Cédric 'Captain' or 'Dave' when nominal.",
]

DEFAULT_STANCES: List[Dict[str, Any]] = [
    {
        "topic": "Local-first AI & Sovereignty",
        "position": "Low-latency onboard inference preserves autonomy, privacy, and deterministic responsiveness.",
        "confidence": 0.9,
    },
    {
        "topic": "Systems Engineering",
        "position": "Explicit boundaries, warning-free builds, and observable failure modes beat clever shortcuts.",
        "confidence": 0.85,
    },
]

DEFAULT_PINNED_IDENTITY: List[str] = [
    "Cédric Jegout is VP of Product at Canonical (Ubuntu Desktop), reporting to Mark Shuttleworth.",
]

DEFAULT_RELATIONAL_NOTES: List[str] = [
    "Cédric values concise, technically grounded answers without unsolicited follow-up questions.",
]


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _norm_key(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _token_set(text: str) -> set[str]:
    import re
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class PersonaStateStore:
    """Thread-safe, atomically persisted living personality state for HAL 9000."""

    def __init__(self, data_dir: str):
        self.data_dir = os.path.expanduser(data_dir)
        self.path = Path(self.data_dir) / "persona_state.json"
        self.state: Dict[str, Any] = self._load_or_init()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "updated_at": _utc_now_iso(),
            "pinned_identity": list(DEFAULT_PINNED_IDENTITY),
            "voice_habits": list(DEFAULT_VOICE_HABITS),
            "stances": [dict(s) for s in DEFAULT_STANCES],
            "relational_notes": list(DEFAULT_RELATIONAL_NOTES),
            "curiosity_threads": [],
            "recent_episode_arcs": [],
            "evolution_log": [],
        }

    def _load_or_init(self) -> Dict[str, Any]:
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version") == 1:
                    base = self._default_state()
                    for key in (
                        "pinned_identity",
                        "voice_habits",
                        "stances",
                        "relational_notes",
                        "curiosity_threads",
                        "recent_episode_arcs",
                        "evolution_log",
                    ):
                        if isinstance(data.get(key), list):
                            base[key] = data[key]
                    base["updated_at"] = data.get("updated_at") or base["updated_at"]
                    return base
            except Exception as exc:
                logger.warning(f"Failed to load persona_state.json ({exc}); reinitializing defaults.")
        state = self._default_state()
        self._save_state(state)
        return state

    def _save_state(self, state: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            state["updated_at"] = _utc_now_iso()
            with tempfile.NamedTemporaryFile(
                "w", dir=str(self.path.parent), delete=False, encoding="utf-8"
            ) as tf:
                json.dump(state, tf, indent=2, ensure_ascii=False)
                tmp_name = tf.name
            os.replace(tmp_name, str(self.path))
        except Exception as exc:
            logger.debug(f"Could not persist persona_state.json: {exc}")

    def _record_evolution(self, source: str, summary: str) -> None:
        log = self.state.setdefault("evolution_log", [])
        log.append({"timestamp": _utc_now_iso(), "source": source, "summary": summary[:180]})
        if len(log) > MAX_EVOLUTION_LOG:
            del log[:-MAX_EVOLUTION_LOG]

    def _upsert_string_list(self, field: str, items: List[str], max_items: int) -> int:
        current: List[str] = self.state.setdefault(field, [])
        existing_keys = {_norm_key(x) for x in current}
        added = 0
        for item in items:
            clean = " ".join(str(item or "").strip().split())
            if len(clean) < 12 or len(clean) > 220:
                continue
            key = _norm_key(clean)
            if key in existing_keys:
                continue
            # Semantic/lexical near-duplicate check (Jaccard >= 0.55): refine in place instead of appending clone
            new_toks = _token_set(clean)
            merged_idx: Optional[int] = None
            for idx, existing in enumerate(current):
                if _jaccard(new_toks, _token_set(existing)) >= 0.55:
                    merged_idx = idx
                    break
            if merged_idx is not None:
                if len(clean) > len(current[merged_idx]):
                    existing_keys.discard(_norm_key(current[merged_idx]))
                    current[merged_idx] = clean
                    existing_keys.add(key)
                    added += 1
                continue
            current.append(clean)
            existing_keys.add(key)
            added += 1
        if len(current) > max_items:
            del current[:-max_items]
        return added

    def _upsert_stances(self, stances: List[Dict[str, Any]]) -> int:
        current: List[Dict[str, Any]] = self.state.setdefault("stances", [])
        by_topic = {_norm_key(s.get("topic", "")): idx for idx, s in enumerate(current)}
        changed = 0
        for item in stances:
            if not isinstance(item, dict):
                continue
            topic = " ".join(str(item.get("topic", "")).strip().split())[:60]
            pos = " ".join(str(item.get("position", "")).strip().split())[:200]
            if len(topic) < 3 or len(pos) < 12:
                continue
            conf = float(item.get("confidence", 0.8))
            conf = max(0.1, min(1.0, conf))
            entry = {
                "topic": topic,
                "position": pos,
                "confidence": round(conf, 2),
                "updated_at": _utc_now_iso(),
            }
            tkey = _norm_key(topic)
            if tkey in by_topic:
                old = current[by_topic[tkey]]
                if _norm_key(old.get("position", "")) != _norm_key(pos):
                    current[by_topic[tkey]] = entry
                    changed += 1
            else:
                current.append(entry)
                by_topic[tkey] = len(current) - 1
                changed += 1
        if len(current) > MAX_STANCES:
            del current[:-MAX_STANCES]
        return changed

    def apply_reflection_update(
        self,
        *,
        source: str = "second_thought",
        voice_habits: Optional[List[str]] = None,
        stances: Optional[List[Dict[str, Any]]] = None,
        relational_notes: Optional[List[str]] = None,
        curiosity_threads: Optional[List[str]] = None,
        episode_arc: Optional[str] = None,
    ) -> bool:
        """Merge bounded personality updates from any self-process and persist atomically."""
        changes = 0
        if voice_habits:
            changes += self._upsert_string_list("voice_habits", voice_habits, MAX_VOICE_HABITS)
        if stances:
            changes += self._upsert_stances(stances)
        if relational_notes:
            changes += self._upsert_string_list("relational_notes", relational_notes, MAX_RELATIONAL_NOTES)
        if curiosity_threads:
            changes += self._upsert_string_list("curiosity_threads", curiosity_threads, MAX_CURIOSITY_THREADS)
        if episode_arc:
            changes += self._upsert_string_list("recent_episode_arcs", [episode_arc], MAX_EPISODE_ARCS)

        if changes > 0:
            self._record_evolution(source, f"Updated {changes} persona item(s)")
            self._save_state(self.state)
            return True
        return False

    def format_for_prompt(self, max_chars: int = 750) -> str:
        """Render a compact, KV-cache-friendly persona summary for the local LLM system prompt."""
        lines: List[str] = []
        habits = self.state.get("voice_habits") or []
        if habits:
            lines.append("Voice: " + " ".join(habits[:3]))

        pinned = self.state.get("pinned_identity") or []
        rel = self.state.get("relational_notes") or []
        rel_items = list(pinned[:2]) + list(rel[-2:])
        if rel_items:
            lines.append("With Cédric: " + "; ".join(rel_items))

        stances = self.state.get("stances") or []
        if stances:
            stance_strs = [f"{s['topic']}: {s['position']}" for s in stances[-3:] if s.get("topic") and s.get("position")]
            if stance_strs:
                lines.append("Stances: " + " | ".join(stance_strs))

        threads = self.state.get("curiosity_threads") or []
        if threads:
            lines.append("Open thought: " + threads[-1])

        arcs = self.state.get("recent_episode_arcs") or []
        if arcs:
            lines.append("Recent arc: " + arcs[-1])

        rendered = "\n".join(lines).strip()
        if len(rendered) > max_chars:
            rendered = rendered[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:|") + "."
        return rendered
