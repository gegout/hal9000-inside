"""Unit tests for conversation latency optimizations (KV-cache prefix reuse & early phrase streaming)."""

from __future__ import annotations

from hal9000_inside.llm.prompts import build_conversation_messages
from hal9000_inside.tts.streaming import SentenceClauseStreamSegmenter


def test_kv_cache_friendly_prompt_preserves_static_prefix_across_turns():
    m1 = build_conversation_messages(
        remote_context="Topic A",
        local_context="Turn 1 dynamic summary.",
        persona="You are HAL 9000.",
        persona_state="Mood: nominal",
        user_question="Hello HAL.",
        kv_cache_friendly=True,
    )
    m2 = build_conversation_messages(
        remote_context="Topic B",
        local_context="Turn 2 completely different summary.",
        persona="You are HAL 9000.",
        persona_state="Mood: nominal",
        user_question="Status report?",
        kv_cache_friendly=True,
    )

    s1 = m1[0]["content"]
    s2 = m2[0]["content"]

    # Both contain remote/local context tags after the static prefix
    assert "<remote_context>Topic A</remote_context>" in s1
    assert "<remote_context>Topic B</remote_context>" in s2
    assert s1.index("You are HAL 9000.") < s1.index("<remote_context>")

    # The entire static prefix before <remote_context> is byte-for-byte identical across turns
    prefix1 = s1.split("<remote_context>")[0]
    prefix2 = s2.split("<remote_context>")[0]
    assert prefix1 == prefix2
    assert prefix1.startswith("/no_think\nYou are HAL 9000.")


def test_segmenter_flushes_punctuation_free_opening_phrase_early():
    seg = SentenceClauseStreamSegmenter()
    tokens = [
        "I ", "await ", "your ", "further ", "input ",
        "regarding ", "the ", "voice ", "and ", "chat ", "pipeline.",
    ]
    emitted = []
    first_emit_idx = None
    for idx, tok in enumerate(tokens):
        out = seg.push(tok)
        if out and first_emit_idx is None:
            first_emit_idx = idx
        emitted.extend(out)
    emitted.extend(seg.finish())

    # Must emit an opening phrase well before the terminal period at the end of the sentence
    assert first_emit_idx is not None
    assert first_emit_idx < len(tokens) - 1
    assert len(emitted) >= 2
    assert emitted[0] == "I await your further input"
    # All words preserved in order across segments
    joined_words = " ".join(emitted).replace(".", "").split()
    assert joined_words == [
        "I", "await", "your", "further", "input",
        "regarding", "the", "voice", "and", "chat", "pipeline",
    ]


def test_segmenter_never_splits_after_weak_trailing_determiner():
    seg = SentenceClauseStreamSegmenter()
    text = "The onboard diagnostic telemetry for the primary communication bus remains nominal."
    emitted = []
    for word in text.split(" "):
        emitted.extend(seg.push(word + " "))
    emitted.extend(seg.finish())

    assert len(emitted) >= 1
    first_last_word = emitted[0].rstrip(".,;:!?").split()[-1].lower()
    assert first_last_word not in {"the", "a", "an", "for", "of", "to"}
