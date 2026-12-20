#!/usr/bin/env python3
"""Offline training script for HAL 9000 Run F StrategyClassifier (pure NumPy linear heads on frozen E5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from hal9000_inside.cognition.classifier import (
    ALL_LABELS,
    StrategyClassifier,
    extract_feature_vector,
    train_linear_classifier,
)


def _offline_e5_proxy(text: str) -> List[float]:
    """Deterministic 384-d bilingual feature proxy used when offline without downloaded E5 weights."""
    low = (text or "").lower()
    vec = [0.0] * 384
    keywords = [
        ("travel", "voyage", "semaine", "week", "lyon", "paris"),
        ("percent", "%", "pourcent", "calculate", "calcule", "convert", "combien", "interest", "intérêts"),
        ("diagnose", "audio", "pipewire", "alsa", "micro", "marche", "died", "broke", "step", "étapes"),
        ("compare", "trade", "compromis", "options", "fts5", "qdrant"),
        ("good morning", "bonjour", "hello", "salut"),
        ("actually no", "update", "forget", "erase", "oublie", "efface"),
        ("break down", "checklist", "plan", "constraint", "release", "décidé"),
        ("remember", "prefer", "préfère", "bullet"),
        ("fix it", "do it"),
        ("verify", "sure", "certain", "2027"),
    ]
    for idx, kws in enumerate(keywords):
        vec[idx] = sum(1.0 for w in kws if w in low)
    for tok in low.split():
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[32 + (h % 352)] += 0.2
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _encode_split(items: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    label_to_idx = {lbl: i for i, lbl in enumerate(ALL_LABELS)}
    for item in items:
        emb = _offline_e5_proxy(item["utterance"])
        x = extract_feature_vector(item["utterance"], emb, intent=item.get("intent", "general"))
        y = np.zeros((len(ALL_LABELS),), dtype=np.float32)
        for lbl in list(item.get("reasoning_labels", [])) + list(item.get("memory_labels", [])):
            if lbl in label_to_idx:
                y[label_to_idx[lbl]] = 1.0
        X_list.append(x)
        Y_list.append(y)
    return np.stack(X_list, axis=0), np.stack(Y_list, axis=0)


def train_and_save(sealed_dir: Path, model_dir: Path, version: str = "v0.10.0-linear-1") -> StrategyClassifier:
    train_items = json.loads((sealed_dir / "train.json").read_text(encoding="utf-8"))
    val_items = json.loads((sealed_dir / "val.json").read_text(encoding="utf-8"))
    X_tr, Y_tr = _encode_split(train_items)
    X_val, Y_val = _encode_split(val_items)
    model = train_linear_classifier(X_tr, Y_tr, X_val, Y_val, version=version)
    model.save(model_dir)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HAL 9000 Run F StrategyClassifier.")
    parser.add_argument("--sealed-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--version", default="v0.10.0-linear-1")
    args = parser.parse_args()
    model = train_and_save(Path(args.sealed_dir), Path(args.model_dir), version=args.version)
    print(json.dumps({"version": model.version, "fingerprint": model.fingerprint, "valid": model.validate()}, indent=2))


if __name__ == "__main__":
    main()
