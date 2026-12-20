"""Run B contract, truthfulness, stop-speaking IPC, defaults, and memory integrity tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from hal9000_inside.cognition.context_summaries import ContextSummaryManager
from hal9000_inside.cognition.sleep import SleepBudget, SleepManager
from hal9000_inside.config import DEFAULT_CONFIG_TOML, get_default_config
from hal9000_inside.defaults import (
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    get_model_capabilities,
    resolve_data_dir,
)
from hal9000_inside.ipc.protocol import IpcMessage, MessageType
from hal9000_inside.llm.turn_context import find_grounded_answer
from hal9000_inside.memory.store import MemoryStore
from tests.fakes import FakeEmbedder


def test_defaults_and_model_capabilities():
    cfg = get_default_config()
    assert cfg["engine"]["llm"]["local_base_url"] == DEFAULT_LOCAL_BASE_URL
    assert cfg["engine"]["llm"]["local_model"] == DEFAULT_LOCAL_MODEL
    assert DEFAULT_CONFIG_TOML.strip() != ""

    gemma_caps = get_model_capabilities("gemma4-e4b", is_local=True)
    assert gemma_caps.family == "gemma4"
    assert gemma_caps.supports_cache_prompt is True

    gemini_caps = get_model_capabilities("gemini-4-neon", is_local=False)
    assert gemini_caps.is_gemini is True
    assert gemini_caps.supports_cache_prompt is False


def test_resolve_data_dir_respects_snap_and_explicit(tmp_path, monkeypatch):
    explicit = resolve_data_dir(str(tmp_path / "custom"))
    assert explicit == (tmp_path / "custom").resolve()
    monkeypatch.setenv("SNAP_USER_COMMON", str(tmp_path / "snap_common"))
    assert resolve_data_dir() == tmp_path / "snap_common"


def test_find_grounded_answer_quotes_actual_user_text_without_hardcoded_fixture():
    recent = [{"role": "user", "content": "I am flying to Lisbon next Monday."}]
    ev, ans = find_grounded_answer("Did I say I'm flying to Lisbon?", recent, [])
    assert ev is not None and ans is not None
    assert "Lisbon" in ans

    ev_missing, ans_missing = find_grounded_answer("Did I mention Antarctica?", recent, [])
    assert ans_missing is not None
    assert "no record" in ans_missing.lower()


@pytest.mark.asyncio
async def test_consolidation_preserves_short_decisions_and_distinct_versions(tmp_path):
    """Run B regression tests for two known consolidation bugs:
    (a) Short decision 'Use Gemma' must NOT be deleted as low-access/short.
    (b) Otherwise identical Ubuntu 24.04 and Ubuntu 26.04 records must NOT be merged.
    """
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    try:
        store.remember("Use Gemma", category="decision", provenance="user", salience=0.3)
        store.remember(
            "Our production workstation standard runs Ubuntu 24.04 LTS with Wayland enabled.",
            category="fact",
            provenance="user",
        )
        store.remember(
            "Our production workstation standard runs Ubuntu 26.04 LTS with Wayland enabled.",
            category="fact",
            provenance="user",
        )

        mgr = SleepManager(memory_store=store, budget=SleepBudget(max_minutes=1.0), data_dir=str(tmp_path))
        await mgr._consolidate_memories("ep_test")

        texts = [m["text"] for m in store.inspect_all()]
        assert "Use Gemma" in texts
        assert any("24.04" in t for t in texts)
        assert any("26.04" in t for t in texts)
    finally:
        store.close()


def test_memory_relations_outbox_drift_repair_and_permanent_erasure(tmp_path):
    store = MemoryStore(data_dir=str(tmp_path), embedder=FakeEmbedder())
    ctx = ContextSummaryManager(memory_store=store)
    try:
        m1 = store.remember("Primary GPU is Intel Arc", category="fact", provenance="user")
        m2 = store.remember("Vulkan runtime runs on Intel Arc", category="fact", provenance="user")
        m3 = store.remember("Local inference uses Vulkan runtime", category="fact", provenance="user")
        store.add_relation(m1, "enables", m2)
        store.add_relation(m2, "used_by", m3)

        hop1 = store.get_related_memories(m1, max_hops=1)
        hop2 = store.get_related_memories(m1, max_hops=2)
        assert {x["id"] for x in hop1} == {m2}
        assert {x["id"] for x in hop2} == {m2, m3}

        # Outbox + drift repair
        store.enqueue_outbox(m1, "upsert")
        repaired = store.repair_index_drift()
        assert repaired["reindexed"] == 3

        # Permanent erasure removes from SQLite, Qdrant, relations, and context snapshots
        ctx.update_local_context("Primary GPU is Intel Arc.", source_turn_id="t1")
        res = store.erase_permanently(m1)
        assert res["erased"] is True
        assert all(x["id"] != m1 for x in store.inspect_all())
        assert "Primary GPU is Intel Arc" not in ctx.local_context
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cmd_stop_speaking_aborts_active_speech_via_ipc(tmp_path):
    from hal9000_inside.assistant import Hal9000Assistant
    from hal9000_inside.audio.meter import PlaybackEnvelopeMeter
    from hal9000_inside.indicator_state import IndicatorStateResolver
    from hal9000_inside.silent_chat import SilentChatController

    aborted = {"reason": None}
    a = Hal9000Assistant.__new__(Hal9000Assistant)
    a.silent_chat = SilentChatController()
    a.indicator_resolver = IndicatorStateResolver(enabled=True, mic_capturing=True)
    a.indicator_resolver.set_speaking(True, turn_id=1)
    a.playback_meter = PlaybackEnvelopeMeter()
    a.ipc_server = None
    a.abort_active_speech = lambda reason="user": (aborted.__setitem__("reason", reason) or 12345)
    a._emit_indicator_status = lambda: None

    res = await a._handle_ipc_command(IpcMessage(MessageType.CMD_STOP_SPEAKING, {}))
    assert res["status"] == "stopped"
    assert aborted["reason"] == "manual_stop_speaking"
    assert a.indicator_resolver.speaking is False
