"""Compact NumPy multi-label linear classifiers on frozen E5 + dialogue features (Run F).

- Trained offline or during bounded sleep phases on frozen 384-d E5 vectors + 8 compact features (392-d total).
- Calibrated sigmoid outputs with validation-only threshold tuning.
- Strict SHA-256 weight/schema fingerprint validation with automatic fallback to Run E deterministic rules.
- Immediate quarantine and rollback when any source memory is permanently erased.
- Disabled by default (ENABLE_LEARNED_GUIDANCE_DEFAULT = False) until all Gate F criteria pass.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hal9000_inside.cognition.reasoning import (
    MEMORY_LABELS,
    REASONING_LABELS,
    MemoryContext,
    ReasoningContext,
    analyze_reasoning_and_memory,
    detect_language,
)

logger = logging.getLogger(__name__)

ALL_LABELS: Tuple[str, ...] = REASONING_LABELS + MEMORY_LABELS
FEATURE_DIM: int = 384 + 8  # 384-d frozen E5 + 8 lightweight dialogue/language features
ENABLE_LEARNED_GUIDANCE_DEFAULT: bool = False  # Gate F policy: disabled until blind E2E & loopback pass


def extract_feature_vector(
    utterance: str,
    embedding_384: Sequence[float],
    *,
    intent: str = "general",
    mode: str = "vocal",
) -> np.ndarray:
    """Build a 392-d feature vector from a frozen 384-d E5 vector plus 8 compact dialogue features."""
    emb = np.asarray(embedding_384, dtype=np.float32)
    if emb.shape != (384,):
        raise ValueError(f"Expected 384-d embedding, got {emb.shape}")
    text = (utterance or "").strip()
    low = text.lower()
    lang_fr = 1.0 if detect_language(text) == "fr" else 0.0
    words = text.split()
    aux = np.array(
        [
            lang_fr,
            min(len(words) / 30.0, 1.0),
            1.0 if "?" in text else 0.0,
            1.0 if any(c.isdigit() for c in text) else 0.0,
            1.0 if "%" in text else 0.0,
            1.0 if mode == "silent_chat" else 0.0,
            1.0 if (intent or "").lower() == "social" else 0.0,
            1.0 if (intent or "").lower() == "diagnosis" else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([emb, aux], axis=0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_weights_fingerprint(W: np.ndarray, b: np.ndarray, thresholds: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(W.astype(np.float32).tobytes())
    h.update(b.astype(np.float32).tobytes())
    h.update(thresholds.astype(np.float32).tobytes())
    h.update("|".join(ALL_LABELS).encode("utf-8"))
    return h.hexdigest()


@dataclass
class StrategyClassifier:
    """Calibrated multi-label linear classifier head over frozen E5 + dialogue features."""

    W: np.ndarray  # shape (392, 24)
    b: np.ndarray  # shape (24,)
    thresholds: np.ndarray  # shape (24,)
    version: str = "v0.10.0-linear-1"
    embedder_id: str = "multilingual-e5-small-384"
    fingerprint: str = ""
    source_memory_ids: List[str] = field(default_factory=list)
    quarantined: bool = False
    created_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def __post_init__(self) -> None:
        self.W = np.asarray(self.W, dtype=np.float32)
        self.b = np.asarray(self.b, dtype=np.float32)
        self.thresholds = np.asarray(self.thresholds, dtype=np.float32)
        if not self.fingerprint:
            self.fingerprint = compute_weights_fingerprint(self.W, self.b, self.thresholds)

    def validate(self) -> bool:
        """Verify shape integrity, finite weights, quarantine flag, and SHA-256 fingerprint."""
        if self.quarantined:
            return False
        if self.W.shape != (FEATURE_DIM, len(ALL_LABELS)):
            return False
        if self.b.shape != (len(ALL_LABELS),):
            return False
        if self.thresholds.shape != (len(ALL_LABELS),):
            return False
        if not (np.isfinite(self.W).all() and np.isfinite(self.b).all() and np.isfinite(self.thresholds).all()):
            return False
        expected = compute_weights_fingerprint(self.W, self.b, self.thresholds)
        return self.fingerprint == expected

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        logits = x.astype(np.float32) @ self.W + self.b
        return _sigmoid(logits)

    def predict_labels(self, x: np.ndarray) -> Tuple[List[str], List[str], Dict[str, float]]:
        probs = self.predict_probs(x)
        prob_map = {lbl: float(probs[i]) for i, lbl in enumerate(ALL_LABELS)}
        active = [lbl for i, lbl in enumerate(ALL_LABELS) if probs[i] >= self.thresholds[i]]
        r_labels = [lbl for lbl in REASONING_LABELS if lbl in active]
        m_labels = [lbl for lbl in MEMORY_LABELS if lbl in active]
        return r_labels, m_labels, prob_map

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / f"{self.version}.npz"
        meta_path = directory / f"{self.version}.json"
        np.savez(npz_path, W=self.W, b=self.b, thresholds=self.thresholds)
        meta = {
            "version": self.version,
            "embedder_id": self.embedder_id,
            "fingerprint": self.fingerprint,
            "labels": list(ALL_LABELS),
            "source_memory_ids": list(self.source_memory_ids),
            "quarantined": self.quarantined,
            "created_at": self.created_at,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, directory: Path, version: str) -> Optional["StrategyClassifier"]:
        npz_path = directory / f"{version}.npz"
        meta_path = directory / f"{version}.json"
        if not npz_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if list(meta.get("labels", [])) != list(ALL_LABELS):
                return None
            arr = np.load(npz_path)
            model = cls(
                W=arr["W"],
                b=arr["b"],
                thresholds=arr["thresholds"],
                version=str(meta["version"]),
                embedder_id=str(meta.get("embedder_id", "")),
                fingerprint=str(meta.get("fingerprint", "")),
                source_memory_ids=list(meta.get("source_memory_ids", [])),
                quarantined=bool(meta.get("quarantined", False)),
                created_at=str(meta.get("created_at", "")),
            )
            if not model.validate():
                logger.warning("StrategyClassifier %s failed integrity validation; falling back to rules.", version)
                return None
            return model
        except Exception as exc:
            logger.warning("Failed to load StrategyClassifier %s: %s", version, exc)
            return None


def train_linear_classifier(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    version: str = "v0.10.0-linear-1",
    lr: float = 0.8,
    l2: float = 1e-3,
    epochs: int = 350,
    source_memory_ids: Optional[List[str]] = None,
) -> StrategyClassifier:
    """Train L2-regularized multi-label logistic regression on train split and tune thresholds on val split ONLY."""
    X_tr = np.asarray(X_train, dtype=np.float32)
    Y_tr = np.asarray(Y_train, dtype=np.float32)
    n, d = X_tr.shape
    l_cnt = Y_tr.shape[1]

    W = np.zeros((d, l_cnt), dtype=np.float32)
    b = np.zeros((l_cnt,), dtype=np.float32)

    for _ in range(epochs):
        preds = _sigmoid(X_tr @ W + b)
        err = (preds - Y_tr) / float(max(1, n))
        grad_W = X_tr.T @ err + l2 * W
        grad_b = np.sum(err, axis=0)
        W -= lr * grad_W
        b -= lr * grad_b

    # Tune thresholds on validation split ONLY (never touching sealed test split)
    thresholds = np.full((l_cnt,), 0.5, dtype=np.float32)
    if len(X_val) > 0:
        val_probs = _sigmoid(np.asarray(X_val, dtype=np.float32) @ W + b)
        Y_v = np.asarray(Y_val, dtype=np.float32)
        grid = np.linspace(0.25, 0.75, 11)
        for j in range(l_cnt):
            best_t = 0.5
            best_f1 = -1.0
            y_true = Y_v[:, j]
            for t in grid:
                y_pred = (val_probs[:, j] >= t).astype(np.float32)
                tp = float(np.sum((y_true == 1) & (y_pred == 1)))
                fp = float(np.sum((y_true == 0) & (y_pred == 1)))
                fn = float(np.sum((y_true == 1) & (y_pred == 0)))
                f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(t)
            thresholds[j] = best_t

    return StrategyClassifier(
        W=W,
        b=b,
        thresholds=thresholds,
        version=version,
        source_memory_ids=list(source_memory_ids or []),
    )


class ClassifierRegistry:
    """Manages active StrategyClassifier, fallback to Run E rules, and immediate erasure quarantine/rollback."""

    def __init__(
        self,
        model_dir: Path,
        *,
        enable_learned_guidance: bool = ENABLE_LEARNED_GUIDANCE_DEFAULT,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.enable_learned_guidance = enable_learned_guidance
        self._versions: List[StrategyClassifier] = []
        self.active: Optional[StrategyClassifier] = None
        self.quarantined_versions: List[str] = []
        self.rebuild_queued: bool = False

    def register(self, model: StrategyClassifier) -> bool:
        if not model.validate():
            return False
        model.save(self.model_dir)
        self._versions.append(model)
        self.active = model
        return True

    def quarantine_for_erased_memory(self, memory_id: str) -> Dict[str, Any]:
        """Immediately quarantine any classifier trained on an erased memory and roll back to last clean version."""
        newly_quarantined: List[str] = []
        for m in self._versions:
            if not m.quarantined and memory_id in m.source_memory_ids:
                m.quarantined = True
                m.save(self.model_dir)
                newly_quarantined.append(m.version)
                if m.version not in self.quarantined_versions:
                    self.quarantined_versions.append(m.version)

        # Roll back active pointer to the latest non-quarantined valid version (or None -> Run E rules)
        clean_candidates = [m for m in self._versions if m.validate()]
        self.active = clean_candidates[-1] if clean_candidates else None
        if newly_quarantined:
            self.rebuild_queued = True
        return {
            "quarantined": newly_quarantined,
            "active_version": self.active.version if self.active else None,
            "fallback_to_rules": self.active is None,
            "rebuild_queued": self.rebuild_queued,
        }

    def attach_to_memory_store(self, store: Any) -> None:
        """Subscribe to MemoryStore permanent erasure events for automatic quarantine."""
        def _on_mutation(action: str, mem_id: str, old_text: Optional[str], new_text: Optional[str]) -> None:
            if action == "forget":
                self.quarantine_for_erased_memory(mem_id)
        if hasattr(store, "register_mutation_callback"):
            store.register_mutation_callback(_on_mutation)

    def infer(
        self,
        utterance: str,
        embedding_384: Sequence[float],
        *,
        intent: str = "general",
        mode: str = "vocal",
    ) -> Tuple[ReasoningContext, MemoryContext]:
        """Infer reasoning and memory contexts; falls back to Run E rules if disabled, absent, or invalid."""
        rule_r, rule_m = analyze_reasoning_and_memory(utterance, intent=intent, mode=mode)
        if not self.enable_learned_guidance or self.active is None or not self.active.validate():
            return rule_r, rule_m
        try:
            x = extract_feature_vector(utterance, embedding_384, intent=intent, mode=mode)
            r_labels, m_labels, _ = self.active.predict_labels(x)
            if not r_labels:
                r_labels = rule_r.labels
            if not m_labels:
                m_labels = rule_m.labels
            return (
                ReasoningContext(labels=r_labels, language=rule_r.language, guidance=rule_r.guidance, source="learned"),
                MemoryContext(
                    labels=m_labels,
                    retrieval_ceiling=0 if "skip_memory_injection" in m_labels else rule_m.retrieval_ceiling,
                    should_retrieve=("skip_memory_injection" not in m_labels and rule_m.retrieval_ceiling > 0),
                    should_search_procedures=("recall_procedure" in m_labels),
                    source="learned",
                ),
            )
        except Exception as exc:
            logger.warning("Learned classifier inference failed (%s); falling back to Run E rules.", exc)
            return rule_r, rule_m
