"""Run F tests: linear classifiers on frozen E5, fingerprint fallback, erasure quarantine, experiences, and 7-phase sleep."""

import json
import time
import numpy as np

from hal9000_inside.cognition.classifier import (
    ALL_LABELS,
    ENABLE_LEARNED_GUIDANCE_DEFAULT,
    ClassifierRegistry,
    StrategyClassifier,
    extract_feature_vector,
    train_linear_classifier,
)
from hal9000_inside.cognition.sleep import SleepBudget, SleepManager
from hal9000_inside.memory.store import MemoryStore


class _SimpleEmbedder:
    def encode_query(self, text: str):
        v = [0.0] * 384
        v[0] = 1.0 if "compute" in text.lower() else 0.0
        v[1] = 1.0 if "diagnose" in text.lower() else 0.0
        return v

    def encode_passage(self, text: str):
        return self.encode_query(text)


def test_learned_guidance_disabled_by_default():
    assert ENABLE_LEARNED_GUIDANCE_DEFAULT is False


def test_classifier_train_save_load_corruption_fallback_and_latency(tmp_path):
    rng = np.random.default_rng(123)
    X_tr = rng.normal(0.0, 0.2, size=(12, 392)).astype(np.float32)
    Y_tr = (rng.random((12, len(ALL_LABELS))) > 0.7).astype(np.float32)
    X_val = rng.normal(0.0, 0.2, size=(4, 392)).astype(np.float32)
    Y_val = (rng.random((4, len(ALL_LABELS))) > 0.7).astype(np.float32)

    model = train_linear_classifier(X_tr, Y_tr, X_val, Y_val, version="v1-clean", epochs=50)
    assert model.validate() is True
    meta_path = model.save(tmp_path)

    loaded = StrategyClassifier.load(tmp_path, "v1-clean")
    assert loaded is not None and loaded.validate() is True

    # Latency p95 must be well under 5.0 ms on CPU
    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        loaded.predict_labels(X_val[0])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(latencies, 95)) < 5.0

    # Corrupt fingerprint -> load returns None (forces fallback to Run E rules)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert StrategyClassifier.load(tmp_path, "v1-clean") is None


def test_permanent_erasure_immediately_quarantines_and_rolls_back(tmp_path):
    store = MemoryStore(data_dir=str(tmp_path / "mem"), embedder=_SimpleEmbedder())
    registry = ClassifierRegistry(tmp_path / "models", enable_learned_guidance=True)
    registry.attach_to_memory_store(store)
    try:
        m_keep = store.remember("Keep this non-sensitive preference.", category="preference")
        m_secret = store.remember("Erase this sensitive record immediately.", category="fact")
        store.record_experience(
            "Help me with my sensitive record",
            "personal",
            ["needs_concise_direct"],
            ["recall_personal_profile"],
            source_memory_ids=[m_secret],
        )
        assert len(store.list_experiences()) == 1

        X = np.zeros((4, 392), dtype=np.float32)
        Y = np.zeros((4, len(ALL_LABELS)), dtype=np.float32)
        v1_clean = train_linear_classifier(X, Y, X[:2], Y[:2], version="v1-clean", epochs=5, source_memory_ids=[m_keep])
        v2_tainted = train_linear_classifier(X, Y, X[:2], Y[:2], version="v2-tainted", epochs=5, source_memory_ids=[m_keep, m_secret])
        registry.register(v1_clean)
        registry.register(v2_tainted)
        assert registry.active.version == "v2-tainted"

        # Permanently erasing m_secret must immediately quarantine v2-tainted, roll back to v1-clean,
        # queue a clean rebuild, and delete linked experiences!
        store.erase_permanently(m_secret)
        assert "v2-tainted" in registry.quarantined_versions
        assert registry.active is not None and registry.active.version == "v1-clean"
        assert registry.rebuild_queued is True
        assert len(store.list_experiences()) == 0
    finally:
        store.close()


def test_sleep_manager_7_bounded_resumable_phases(tmp_path):
    store = MemoryStore(data_dir=str(tmp_path / "mem"), embedder=_SimpleEmbedder())
    registry = ClassifierRegistry(tmp_path / "models")
    registry.rebuild_queued = True
    try:
        sm = SleepManager(memory_store=store, budget=SleepBudget())
        assert len(sm.SLEEP_PHASES) == 7

        part1 = sm.run_bounded_sleep_phases(max_phases=3, resume_from=0, classifier_registry=registry)
        assert len(part1["executed_phases"]) == 3
        assert part1["next_phase_index"] == 3
        assert part1["completed_all"] is False

        part2 = sm.run_bounded_sleep_phases(max_phases=10, resume_from=part1["next_phase_index"], classifier_registry=registry)
        assert len(part2["executed_phases"]) == 4
        assert part2["completed_all"] is True
        assert registry.rebuild_queued is False
    finally:
        store.close()
