#!/usr/bin/env python3
"""Run Gate F classification benchmark, latency check, power calculation, and blind judge gate check."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from hal9000_inside.cognition.classifier import (
    ALL_LABELS,
    ENABLE_LEARNED_GUIDANCE_DEFAULT,
    StrategyClassifier,
    extract_feature_vector,
)
from scripts.train_strategy_classifier import _offline_e5_proxy, train_and_save


def _item_f1(true_labels: set, pred_labels: set) -> float:
    tp = len(true_labels & pred_labels)
    fp = len(pred_labels - true_labels)
    fn = len(true_labels - pred_labels)
    return (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) else 1.0


def run_gate_f_evaluation(
    sealed_dir: Path,
    model_dir: Path,
    *,
    allow_remote_judge: bool = False,
) -> Dict[str, Any]:
    manifest = json.loads((sealed_dir / "manifest.sha256.json").read_text(encoding="utf-8"))
    val_items = json.loads((sealed_dir / "val.json").read_text(encoding="utf-8"))
    test_items = json.loads((sealed_dir / "test.json").read_text(encoding="utf-8"))

    model = train_and_save(sealed_dir, model_dir, version="v0.10.0-linear-1")
    loaded = StrategyClassifier.load(model_dir, "v0.10.0-linear-1")
    assert loaded is not None and loaded.validate()

    # 1. Pilot power calculation from validation split
    val_f1s: List[float] = []
    for item in val_items:
        x = extract_feature_vector(item["utterance"], _offline_e5_proxy(item["utterance"]), intent=item.get("intent", "general"))
        r_p, m_p, _ = loaded.predict_labels(x)
        truth = set(item.get("reasoning_labels", [])) | set(item.get("memory_labels", []))
        val_f1s.append(_item_f1(truth, set(r_p) | set(m_p)))
    pilot_sigma = float(np.std(val_f1s, ddof=1)) if len(val_f1s) > 1 else 0.5
    sigma_for_power = max(pilot_sigma, 0.35)  # conservative floor for 0-5 rubric paired diff SD
    delta_min = 0.25
    delta_expected = 0.40
    z_alpha = 1.96
    z_beta = 0.84
    n_required_min = int(math.ceil((((z_alpha + z_beta) * sigma_for_power) / delta_min) ** 2))
    n_required_exp = int(math.ceil((((z_alpha + z_beta) * sigma_for_power) / delta_expected) ** 2))

    # 2. Sealed test classification metrics + per-language + style-different slice
    en_f1s: List[float] = []
    fr_f1s: List[float] = []
    style_f1s: List[float] = []
    all_f1s: List[float] = []
    for item in test_items:
        x = extract_feature_vector(item["utterance"], _offline_e5_proxy(item["utterance"]), intent=item.get("intent", "general"))
        r_p, m_p, _ = loaded.predict_labels(x)
        truth = set(item.get("reasoning_labels", [])) | set(item.get("memory_labels", []))
        f1 = _item_f1(truth, set(r_p) | set(m_p))
        all_f1s.append(f1)
        if item.get("lang") == "en":
            en_f1s.append(f1)
        elif item.get("lang") == "fr":
            fr_f1s.append(f1)
        if item.get("style") == "style_different":
            style_f1s.append(f1)

    # 3. Inference latency benchmark (200 iterations on CPU)
    sample_x = extract_feature_vector(
        test_items[0]["utterance"],
        _offline_e5_proxy(test_items[0]["utterance"]),
        intent=test_items[0].get("intent", "general"),
    )
    latencies_ms: List[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        loaded.predict_labels(sample_x)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))

    # 4. Blinded 4-way A/B/C/D answer quality judge status
    blind_judge_status = "NOT PERFORMED" if not allow_remote_judge else "PENDING"
    learned_guidance_enabled_by_default = ENABLE_LEARNED_GUIDANCE_DEFAULT

    return {
        "protocol_version": manifest.get("protocol_version", "1.0"),
        "seal_mode": manifest.get("seal_mode", "procedural seal"),
        "model_version": loaded.version,
        "model_fingerprint": loaded.fingerprint,
        "power_plan": {
            "delta_min": delta_min,
            "delta_expected": delta_expected,
            "conservative_sigma_d": round(sigma_for_power, 4),
            "n_required_for_delta_min": n_required_min,
            "n_required_for_delta_expected": n_required_exp,
        },
        "classification_metrics": {
            "sealed_test_macro_f1": round(float(np.mean(all_f1s)), 4) if all_f1s else 0.0,
            "en_f1": round(float(np.mean(en_f1s)), 4) if en_f1s else 0.0,
            "fr_f1": round(float(np.mean(fr_f1s)), 4) if fr_f1s else 0.0,
            "style_different_f1": round(float(np.mean(style_f1s)), 4) if style_f1s else 0.0,
            "inference_p50_ms": round(p50_ms, 4),
            "inference_p95_ms": round(p95_ms, 4),
            "latency_target_met": p95_ms < 5.0,
        },
        "blind_4way_abcd_judge": {
            "allow_remote_judge": allow_remote_judge,
            "status": blind_judge_status,
            "reason": "eval.allow_remote_judge is false and no human blind ratings supplied; use scripts/rate_gate_f_blind.py",
        },
        "learned_guidance_enabled_by_default": learned_guidance_enabled_by_default,
        "gate_f_full_promotion_verdict": "BLOCKED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate F evaluation.")
    parser.add_argument("--sealed-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    res = run_gate_f_evaluation(Path(args.sealed_dir), Path(args.model_dir), allow_remote_judge=False)
    raw = json.dumps(res, indent=2)
    if args.output:
        Path(args.output).write_text(raw, encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
