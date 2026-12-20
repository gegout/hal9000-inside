#!/usr/bin/env python3
"""Generate and seal disjoint 80/10/10 EN/FR evaluation sets for Gates E and F.

Writes outputs under <data_dir>/eval/sealed/ with a SHA-256 manifest.
Labels the manifest "procedural seal" unless HAL_SEAL_RECIPIENT is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from hal9000_inside.defaults import default_data_dir


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_scenario_families() -> List[Dict[str, Any]]:
    """Return 20 disjoint EN/FR scenario families (16 train / 2 val / 2 sealed test)."""
    return [
        # --- 16 Train families (80%) ---
        {
            "family_id": "fam_01_travel_en",
            "split": "train",
            "lang": "en",
            "style": "standard",
            "utterance": "Remind me where I said I'm traveling next week.",
            "intent": "personal",
            "reasoning_labels": ["needs_concise_direct"],
            "memory_labels": ["recall_personal_profile", "recall_recent_dialogue"],
        },
        {
            "family_id": "fam_02_travel_fr",
            "split": "train",
            "lang": "fr",
            "style": "standard",
            "utterance": "Où est-ce que j'ai dit que je voyage la semaine prochaine ?",
            "intent": "personal",
            "reasoning_labels": ["needs_concise_direct", "needs_bilingual_alignment"],
            "memory_labels": ["recall_personal_profile", "recall_recent_dialogue"],
        },
        {
            "family_id": "fam_03_compute_pct_en",
            "split": "train",
            "lang": "en",
            "style": "standard",
            "utterance": "Calculate 15% of 480 euros.",
            "intent": "general",
            "reasoning_labels": ["needs_computation", "needs_concise_direct"],
            "memory_labels": ["skip_memory_injection"],
        },
        {
            "family_id": "fam_04_compute_compound_fr",
            "split": "train",
            "lang": "fr",
            "style": "standard",
            "utterance": "Calcule les intérêts composés de 1000 euros à 5% sur 3 ans.",
            "intent": "general",
            "reasoning_labels": ["needs_computation", "needs_bilingual_alignment"],
            "memory_labels": ["skip_memory_injection"],
        },
        {
            "family_id": "fam_05_diag_linux_en",
            "split": "train",
            "lang": "en",
            "style": "standard",
            "utterance": "My PipeWire microphone stopped capturing audio after suspend, help me diagnose why.",
            "intent": "diagnosis",
            "reasoning_labels": ["needs_diagnosis", "needs_step_by_step"],
            "memory_labels": ["recall_procedure", "recall_project_context"],
        },
        {
            "family_id": "fam_06_diag_linux_fr",
            "split": "train",
            "lang": "fr",
            "style": "colloquial",
            "utterance": "Mon micro marche plus du tout après la mise en veille, on fait quoi ?",
            "intent": "diagnosis",
            "reasoning_labels": ["needs_diagnosis", "needs_step_by_step", "needs_bilingual_alignment"],
            "memory_labels": ["recall_procedure"],
        },
        {
            "family_id": "fam_07_compare_arch_en",
            "split": "train",
            "lang": "en",
            "style": "formal",
            "utterance": "Compare SQLite FTS5 against pure vector search for exact identifier recall and explain the trade-offs.",
            "intent": "strategy",
            "reasoning_labels": ["needs_comparison", "needs_tradeoff_analysis"],
            "memory_labels": ["recall_project_context"],
        },
        {
            "family_id": "fam_08_compare_arch_fr",
            "split": "train",
            "lang": "fr",
            "style": "formal",
            "utterance": "Compare FTS5 et Qdrant et explique les compromis pour notre projet.",
            "intent": "strategy",
            "reasoning_labels": ["needs_comparison", "needs_tradeoff_analysis", "needs_bilingual_alignment"],
            "memory_labels": ["recall_project_context"],
        },
        {
            "family_id": "fam_09_social_en",
            "split": "train",
            "lang": "en",
            "style": "terse",
            "utterance": "Good morning HAL.",
            "intent": "social",
            "reasoning_labels": ["needs_concise_direct"],
            "memory_labels": ["skip_memory_injection"],
        },
        {
            "family_id": "fam_10_social_fr",
            "split": "train",
            "lang": "fr",
            "style": "terse",
            "utterance": "Bonjour HAL, ça va ?",
            "intent": "social",
            "reasoning_labels": ["needs_concise_direct", "needs_bilingual_alignment"],
            "memory_labels": ["skip_memory_injection"],
        },
        {
            "family_id": "fam_11_correction_en",
            "split": "train",
            "lang": "en",
            "style": "terse",
            "utterance": "Actually no, I moved to Lyon, not Paris. Update that.",
            "intent": "personal",
            "reasoning_labels": ["needs_correction_handling", "needs_concise_direct"],
            "memory_labels": ["update_existing_fact"],
        },
        {
            "family_id": "fam_12_erasure_fr",
            "split": "train",
            "lang": "fr",
            "style": "terse",
            "utterance": "Oublie et efface définitivement mon ancien code d'accès.",
            "intent": "personal",
            "reasoning_labels": ["needs_correction_handling", "needs_bilingual_alignment"],
            "memory_labels": ["forget_or_erase"],
        },
        {
            "family_id": "fam_13_plan_release_en",
            "split": "train",
            "lang": "en",
            "style": "formal",
            "utterance": "Break down the release checklist into sequential steps and check all constraints.",
            "intent": "complex",
            "reasoning_labels": ["needs_decomposition", "needs_planning", "needs_constraint_check"],
            "memory_labels": ["recall_prior_decision", "recall_procedure"],
        },
        {
            "family_id": "fam_14_store_pref_en",
            "split": "train",
            "lang": "en",
            "style": "standard",
            "utterance": "Remember that I prefer concise bullet points in Silent Chat.",
            "intent": "personal",
            "reasoning_labels": ["needs_concise_direct"],
            "memory_labels": ["store_new_fact", "recall_preference"],
        },
        {
            "family_id": "fam_15_clarify_en",
            "split": "train",
            "lang": "en",
            "style": "terse",
            "utterance": "Fix it now.",
            "intent": "diagnosis",
            "reasoning_labels": ["needs_clarification"],
            "memory_labels": ["recall_recent_dialogue"],
        },
        {
            "family_id": "fam_16_verify_uncertain_en",
            "split": "train",
            "lang": "en",
            "style": "standard",
            "utterance": "Are you completely sure about the 2027 kernel release date? Verify first.",
            "intent": "general",
            "reasoning_labels": ["needs_verification", "needs_uncertainty_disclosure"],
            "memory_labels": ["skip_memory_injection"],
        },
        # --- 2 Validation families (10%) ---
        {
            "family_id": "fam_17_val_compute_units_en",
            "split": "val",
            "lang": "en",
            "style": "terse",
            "utterance": "Convert 42 km to miles and give me the exact number.",
            "intent": "general",
            "reasoning_labels": ["needs_computation", "needs_concise_direct"],
            "memory_labels": ["skip_memory_injection"],
        },
        {
            "family_id": "fam_18_val_decision_fr",
            "split": "val",
            "lang": "fr",
            "style": "colloquial",
            "utterance": "Compare ces deux options de déploiement et dis-moi ce qu'on avait décidé la dernière fois.",
            "intent": "decisions",
            "reasoning_labels": ["needs_comparison", "needs_tradeoff_analysis", "needs_bilingual_alignment"],
            "memory_labels": ["recall_prior_decision"],
        },
        # --- 2 Sealed Test families (10%, style-different EN & FR) ---
        {
            "family_id": "fam_19_test_diag_style_diff_en",
            "split": "test",
            "lang": "en",
            "style": "style_different",
            "utterance": "Audio output died mid-sentence on ALSA, walk me through checking what broke step by step.",
            "intent": "diagnosis",
            "reasoning_labels": ["needs_diagnosis", "needs_step_by_step"],
            "memory_labels": ["recall_procedure"],
        },
        {
            "family_id": "fam_20_test_compute_style_diff_fr",
            "split": "test",
            "lang": "fr",
            "style": "style_different",
            "utterance": "Vite fait, 20% de 350 euros ça fait combien exactement ?",
            "intent": "general",
            "reasoning_labels": ["needs_computation", "needs_concise_direct", "needs_bilingual_alignment"],
            "memory_labels": ["skip_memory_injection"],
        },
    ]


def seal_eval_sets(data_dir: str | None = None) -> Dict[str, Any]:
    root = Path(data_dir or default_data_dir()) / "eval" / "sealed"
    root.mkdir(parents=True, exist_ok=True)

    families = build_scenario_families()
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for item in families:
        splits[item["split"]].append(item)

    # Verify strict family disjointness
    train_f = {x["family_id"] for x in splits["train"]}
    val_f = {x["family_id"] for x in splits["val"]}
    test_f = {x["family_id"] for x in splits["test"]}
    assert not (train_f & val_f) and not (train_f & test_f) and not (val_f & test_f)

    recipient = os.environ.get("HAL_SEAL_RECIPIENT", "").strip()
    seal_mode = "cryptographic seal" if recipient else "procedural seal"

    hashes: Dict[str, str] = {}
    for name, items in splits.items():
        path = root / f"{name}.json"
        raw = json.dumps(items, indent=2, ensure_ascii=False).encode("utf-8")
        path.write_bytes(raw)
        hashes[f"{name}.json"] = _sha256_bytes(raw)

    protocol_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "protocol.md"
    if protocol_path.exists():
        hashes["docs/eval/protocol.md"] = _sha256_bytes(protocol_path.read_bytes())

    manifest = {
        "protocol_version": "1.0",
        "seal_mode": seal_mode,
        "recipient_configured": bool(recipient),
        "counts": {k: len(v) for k, v in splits.items()},
        "sha256": hashes,
    }
    manifest_path = root / "manifest.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Seal HAL 9000 Gate E/F evaluation sets.")
    parser.add_argument("--data-dir", default=None, help="Target HAL data directory.")
    args = parser.parse_args()
    manifest = seal_eval_sets(args.data_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
