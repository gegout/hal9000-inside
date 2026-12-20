"""Run E tests: FTS5+E5 RRF hybrid retrieval, MMR, procedures, reasoning/memory rules, and safe local compute."""

import pytest

from hal9000_inside.cognition.compute import (
    compute_compound_interest,
    compute_days_between,
    compute_percentage,
    compute_stats,
    convert_timezone_time,
    convert_units,
    safe_eval_ast,
    try_local_compute,
)
from hal9000_inside.cognition.reasoning import (
    MEMORY_LABELS,
    REASONING_LABELS,
    analyze_reasoning_and_memory,
)
from hal9000_inside.llm.prompts import (
    DEFAULT_HAL_PERSONA_INSTRUCTIONS,
    format_authoritative_memories_message,
)
from hal9000_inside.memory.store import INTENT_RETRIEVAL_CEILINGS, MemoryStore


class _DummyEmbedder:
    def encode_query(self, text: str):
        return [0.05] * 384

    def encode_passage(self, text: str):
        return [0.05] * 384


def test_hybrid_rrf_mmr_ceilings_and_procedures(tmp_path):
    store = MemoryStore(data_dir=str(tmp_path), embedder=_DummyEmbedder())
    try:
        m1 = store.remember("Error code ERR_PIPEWIRE_42 indicates suspended ALSA sink.", category="fact")
        store.remember("Error code ERR_PIPEWIRE_42 indicates suspended ALSA sink on reboot.", category="fact")
        store.remember("Ubuntu kernel 6.14 runs smoothly on ThinkPad.", category="fact")

        # Social intent must return strictly 0 candidates
        assert INTENT_RETRIEVAL_CEILINGS["social"] == 0
        assert store.search_hybrid("Good morning", intent="social", score_threshold=0.0) == []

        # Exact identifier ERR_PIPEWIRE_42 surfaced via FTS5 + E5 RRF
        hits = store.search_hybrid("ERR_PIPEWIRE_42", intent="diagnosis", score_threshold=0.0)
        assert len(hits) >= 1
        assert any(h["id"] == m1 and "fts5" in h.get("sources", []) for h in hits)

        # Permanent erasure leaves zero trace in both FTS5 and Qdrant
        store.erase_permanently(m1)
        after_erase = store.search_hybrid("ERR_PIPEWIRE_42", intent="complex", score_threshold=0.0)
        assert all(h["id"] != m1 for h in after_erase)

        # Trusted procedures storage & retrieval
        proc_id = store.save_procedure(
            "Reset PipeWire Audio",
            ["pipewire", "audio", "microphone", "alsa"],
            ["systemctl --user restart pipewire", "pactl list short sources"],
            lang="en",
        )
        procs = store.search_procedures("My PipeWire microphone stopped working")
        assert len(procs) == 1
        assert procs[0]["id"] == proc_id
    finally:
        store.close()


def test_prompts_removed_blanket_authoritative_wording():
    assert "authoritative" not in DEFAULT_HAL_PERSONA_INSTRUCTIONS.lower()
    msg = format_authoritative_memories_message([{"text": "User prefers tea."}])
    assert msg is not None
    assert "authoritative" not in msg["content"].lower()


def test_reasoning_and_memory_labels_complete_and_bilingual():
    assert len(REASONING_LABELS) == 14
    assert len(MEMORY_LABELS) == 10

    r_fr, m_fr = analyze_reasoning_and_memory(
        "Compare FTS5 et Qdrant et explique les compromis pour notre projet.",
        intent="strategy",
    )
    assert "needs_comparison" in r_fr.labels
    assert "needs_tradeoff_analysis" in r_fr.labels
    assert "needs_bilingual_alignment" in r_fr.labels
    assert "recall_project_context" in m_fr.labels
    assert len(r_fr.guidance.split()) <= 45

    r_soc, m_soc = analyze_reasoning_and_memory("Good morning HAL.", intent="social")
    assert "needs_concise_direct" in r_soc.labels
    assert "skip_memory_injection" in m_soc.labels
    assert m_soc.should_retrieve is False
    assert m_soc.retrieval_ceiling == 0


def test_local_compute_safe_bounded_and_accurate():
    assert compute_percentage(15, 480).value == 72.0
    assert compute_compound_interest(1000, 5, 3).value == 1157.63
    assert abs(convert_units(42, "km", "miles").value - 26.0976) < 1e-2
    assert convert_units(100, "C", "F").value == 212.0
    assert compute_days_between("2026-01-01", "2026-03-01").value == 59
    assert "14:00" in convert_timezone_time("2026-06-15T12:00:00", "UTC", "Europe/Paris").formatted
    assert compute_stats("mean", [10, 20, 30]).value == 20.0
    assert try_local_compute("Vite fait, 20% de 350 euros ?").value == 70.0

    # Security: forbid eval/import/attribute access and huge exponents
    with pytest.raises(ValueError):
        safe_eval_ast("__import__('os').system('id')")
    with pytest.raises(ValueError):
        safe_eval_ast("2 ** 5000")
