from __future__ import annotations

import json
from pathlib import Path

from hal9000_inside.llm.intent import classify_turn_intent
from hal9000_inside.llm.prompts import build_local_smollm3_messages
from hal9000_inside.llm.turn_context import build_turn_context
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.speech_norm import (
    detect_instruction_leakage,
    detect_invented_identity,
    validate_substantive_local_answer,
)
from hal9000_inside.task_ledger import TaskLedger
from tests.fakes.fake_embedder import FakeEmbedder

CORPUS_PATH = Path(__file__).parent / "fixtures" / "cedric_synthetic_corpus.json"


def test_cedric_synthetic_corpus_splits_and_domains() -> None:
    """Verify the personalized Cédric synthetic corpus has separated dev, validation, and held-out splits
    and covers all recurring domains."""
    assert CORPUS_PATH.is_file()
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))

    assert corpus["profile"]["name"] == "Cédric"
    splits = corpus["splits"]
    assert set(splits.keys()) == {"development", "validation", "held_out"}

    dev_ids = {s["id"] for s in splits["development"]}
    val_ids = {s["id"] for s in splits["validation"]}
    ho_ids = {s["id"] for s in splits["held_out"]}

    # Strictly disjoint scenario IDs across splits
    assert dev_ids.isdisjoint(val_ids)
    assert dev_ids.isdisjoint(ho_ids)
    assert val_ids.isdisjoint(ho_ids)

    all_scenarios = splits["development"] + splits["validation"] + splits["held_out"]
    covered_domains = {s["domain"] for s in all_scenarios}
    for required_domain in (
        "infrastructure",
        "robotics",
        "ai_memory",
        "science",
        "meditation",
        "wingfoil",
        "travel_diving",
        "product_leadership",
    ):
        assert required_domain in covered_domains


def test_cedric_corpus_prompt_and_intent_contracts(tmp_path: Path) -> None:
    """Verify every scenario in the Cédric corpus builds a valid SmolLM3 non-reasoning prompt,
    distinguishes disclosure vs request, and enforces truthful task status and substantive validation."""
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    try:
        for split_name, scenarios in corpus["splits"].items():
            for item in scenarios:
                seeded = item.get("seeded_memories", [])
                memories = []
                for sm in seeded:
                    mid = store.remember(
                        sm["text"],
                        category=sm.get("category", "fact"),
                        provenance=sm.get("provenance", "user"),
                    )
                    memories.append(
                        {
                            "id": mid,
                            "text": sm["text"],
                            "provenance": sm.get("provenance", "user"),
                            "created_at": "2026-10-15T10:00:00Z",
                        }
                    )

                utterance = item["utterance"]
                tctx = build_turn_context(
                    utterance=utterance,
                    recent_dialogue=[],
                    confirmed_memories=memories,
                    recent_openings=[],
                )
                if "expected_intent" in item:
                    assert tctx.purpose == item["expected_intent"], f"Mismatch on {item['id']}: got {tctx.purpose}"
                if "needs_research" in item:
                    assert tctx.needs_research is item["needs_research"], f"Research mismatch on {item['id']}"

                # Verify prompt assembly follows Stage 5 contract
                msgs = build_local_smollm3_messages(
                    remote_context="Active topic: Cédric profile.",
                    local_context="Style: concise.",
                    persona_instructions="You are HAL 9000.",
                    retrieved_memories=memories,
                    recent_turns=[],
                    user_utterance=utterance,
                )
                assert msgs[0]["content"].splitlines()[2] == "/no_think"
                assert msgs[-1] == {"role": "user", "content": utterance}

                if item.get("must_not_be_solitary_filler"):
                    assert validate_substantive_local_answer("Affirmative.", user_utterance=utterance) is None

                if item.get("must_report_truthfully"):
                    ledger = TaskLedger()
                    task = ledger.create_task("turn-1", utterance, "CycloneDDS vs Zenoh")
                    ledger.record_execution_start(task.task_id)
                    ledger.add_evidence(
                        task.task_id,
                        "knowledge_search",
                        {"query": "CycloneDDS vs Zenoh"},
                        None,
                        error=RuntimeError("HTTP 429 quota exceeded"),
                    )
                    ledger.complete_task(task.task_id, limitations="Provider rate limit exceeded")
                    status_str = ledger.describe_truthful_status(task.task_id)
                    assert "quota_error" in status_str
                    assert not detect_instruction_leakage(status_str)
                    assert not detect_invented_identity(status_str)
    finally:
        store.close()
