"""Executable specification tests for Runs B–F (D01-D18, K01-K16, M01-M20, V01-V18, R01-R20, L01-L10)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import pytest

from hal9000_inside.cognition.initiative_pool import (
    DeletionLedger,
    InitiativeCandidate,
    InitiativePool,
    MAX_GUIDANCE_TOKENS,
    estimate_token_count,
    fit_guidance_within_budget,
)
from hal9000_inside.llm.prompts import (
    DEFAULT_HAL_PERSONA_INSTRUCTIONS,
    DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS,
    build_conversation_messages,
)


# ---------------------------------------------------------------------------
# Run B — Dialogue Policy & Prompt Consistency (D01-D18)
# ---------------------------------------------------------------------------

def test_dialogue_policy_consistent_across_voice_and_silent_chat():
    for prompt in (DEFAULT_HAL_PERSONA_INSTRUCTIONS, DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS):
        low = prompt.lower()
        assert "decision order" in low
        assert "privacy" in low
        assert "corrections" in low
        assert "tact" in low
        assert "at most one" in low
        assert "false premise" in low
        assert "dreams" in low


def test_voice_and_silent_chat_preserve_channel_constraints():
    assert "under 50 words" in DEFAULT_HAL_PERSONA_INSTRUCTIONS.lower()
    assert "without markdown" in DEFAULT_HAL_PERSONA_INSTRUCTIONS.lower()
    assert "no artificial word-count limit" in DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS.lower()
    assert "markdown" in DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS.lower()


def test_kv_cache_friendly_prefix_places_static_instructions_first():
    msgs = build_conversation_messages(
        user_question="Explain Raft.",
        remote_context="Topic: distributed systems.",
        local_context="Topic: Raft.",
        kv_cache_friendly=True,
    )
    sys_msg = msgs[0]["content"]
    assert sys_msg.startswith("/no_think\nYou are HAL 9000")
    assert sys_msg.index("You are HAL 9000") < sys_msg.index("<remote_context>")


# ---------------------------------------------------------------------------
# Run C — Bounded Initiative Pool, Safe Delivery & Privacy (K01-K16, V05-V08, M04-M07)
# ---------------------------------------------------------------------------

def test_initiative_pool_single_owner_and_at_most_one_per_turn():
    now = [1000.0]
    pool = InitiativePool(max_items=4, max_bytes=2048, cooldown_seconds=10.0, clock=lambda: now[0])
    assert pool.add(InitiativeCandidate(id="c1", owner="st", scope="shared", topic="ubuntu", contribution="Ubuntu LTS offers 5 years standard support.", kind="fact", relevance=0.9, confidence=0.9, novelty=0.8, created_at=1000.0, expires_at=2000.0))
    assert pool.add(InitiativeCandidate(id="c2", owner="st", scope="shared", topic="ubuntu", contribution="Livepatch reduces kernel reboots.", kind="observation", relevance=0.8, confidence=0.8, novelty=0.8, created_at=1000.0, expires_at=2000.0))

    # First reservation succeeds; second reservation for same turn is rejected (K08)
    r1 = pool.try_reserve("turn-1", topic_tokens=["ubuntu"])
    assert r1 is not None and r1.id == "c1"
    assert pool.try_reserve("turn-1", topic_tokens=["ubuntu"]) is None

    # Unused release requeues c1 (V05)
    assert pool.release_unused("c1", "turn-1") is True
    r2 = pool.try_reserve("turn-2", topic_tokens=["ubuntu"])
    assert r2 is not None and r2.id == "c1"

    # Partial delivery suppresses automatic replay (V07 / V08)
    pool.mark_partial("c1", "turn-2")
    assert pool.try_reserve("turn-3", topic_tokens=["ubuntu"]).id == "c2"


def test_initiative_pool_deduplicates_and_enforces_bounds_without_evicting_reserved():
    now = [1000.0]
    pool = InitiativePool(max_items=2, max_bytes=1024, cooldown_seconds=0.0, clock=lambda: now[0])
    c1 = InitiativeCandidate(id="c1", owner="st", scope="shared", topic="k8s", contribution="Cluster uses Cilium.", kind="fact", relevance=0.5, created_at=1000.0, expires_at=2000.0)
    c1_dup = InitiativeCandidate(id="c1b", owner="st", scope="shared", topic="k8s", contribution="Cluster uses Cilium!", kind="fact", relevance=0.5, source_revision=2, created_at=1001.0, expires_at=2000.0)
    assert pool.add(c1) is True
    assert pool.add(c1_dup) is True
    assert len(pool.get_ready_snapshot()) == 1  # K03 deduplicated

    # Reserve c1b, then saturate pool: c1b must NOT be evicted (K11)
    assert pool.try_reserve("t1", topic_tokens=["cilium"]) is not None
    pool.add(InitiativeCandidate(id="c2", owner="st", scope="shared", topic="a", contribution="Item A", kind="fact", relevance=0.9, created_at=1002.0, expires_at=2000.0))
    pool.add(InitiativeCandidate(id="c3", owner="st", scope="shared", topic="b", contribution="Item B", kind="fact", relevance=0.95, created_at=1003.0, expires_at=2000.0))
    assert "c1b" in pool._items


def test_initiative_pool_expiry_cooldown_disable_and_invalidation():
    now = [1000.0]
    pool = InitiativePool(cooldown_seconds=30.0, clock=lambda: now[0])
    pool.add(InitiativeCandidate(id="c1", owner="st", scope="local_only", topic="lantern", contribution="Blue meadow canary.", kind="fact", relevance=0.9, created_at=1000.0, expires_at=1050.0))

    # M07: local_only blocked when allow_local_only=False
    assert pool.try_reserve("t1", allow_local_only=False) is None

    # K09: disabling initiative immediately clears snapshot & blocks reservation
    pool.set_enabled(False)
    assert pool.get_ready_snapshot() == ()
    assert pool.try_reserve("t1", allow_local_only=True) is None
    pool.set_enabled(True)

    # M04/M05: invalidation removes matching candidate immediately
    assert pool.invalidate_matching("blue meadow") == 1
    assert pool.get_ready_snapshot() == ()

    # K12: expiry boundary
    pool.add(InitiativeCandidate(id="c2", owner="st", scope="shared", topic="t", contribution="Fresh item.", kind="fact", relevance=0.9, created_at=1000.0, expires_at=1010.0))
    now[0] = 1010.0
    assert pool.try_reserve("t2") is None


def test_deletion_ledger_is_content_free_and_prevents_resurrection(tmp_path: Path):
    ledger_path = tmp_path / "deletions.json"
    ledger = DeletionLedger(ledger_path)
    canary = "synthetic-canary-blue-meadow-991"
    h = ledger.record_deletion(canary)
    assert ledger.is_deleted(canary) is True
    raw = ledger_path.read_text(encoding="utf-8")
    assert canary not in raw  # Content-free tombstone (M06)
    assert h in raw

    # Reload after simulated restart / snapshot restore
    reloaded = DeletionLedger(ledger_path)
    assert reloaded.is_deleted(canary) is True


# ---------------------------------------------------------------------------
# Run D — 80-Token Guidance Budget & Lock-Contention Fallback (R01-R02)
# ---------------------------------------------------------------------------

def test_guidance_budget_enforces_80_tokens_including_unicode():
    short = "Note from Second Thought: Cilium eBPF avoids iptables overhead in large clusters."
    assert fit_guidance_within_budget(short, max_tokens=MAX_GUIDANCE_TOKENS) == short

    overflow = " ".join(["épreuve"] * 85)
    assert estimate_token_count(overflow) > MAX_GUIDANCE_TOKENS
    assert fit_guidance_within_budget(overflow, max_tokens=MAX_GUIDANCE_TOKENS) is None


def test_nonblocking_reservation_falls_back_immediately_on_lock_contention():
    pool = InitiativePool()
    pool.add(InitiativeCandidate(id="c1", owner="st", scope="shared", topic="x", contribution="Fact X.", kind="fact", relevance=0.9))
    with pool._lock:
        t0 = time.monotonic()
        res = pool.try_reserve("t1")
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert res is None
        assert elapsed_ms < 5.0  # Immediate nonblocking fallback (R01)
