"""Tests for speech normalization, word counting, and substantive sentence finalization rules."""

import pytest
from hal9000_inside.speech_norm import (
    count_spoken_words,
    extract_spoken_words,
    finalize_complete_sentences,
    normalize_spoken_text,
    validate_substantive_local_answer,
)


def test_normalize_spoken_text():
    raw = "**Hello** Dave! `code snippet` [HAL](http://example.com) *calmly*."
    norm = normalize_spoken_text(raw)
    assert norm == "Hello Dave! HAL calmly."


def test_count_spoken_words():
    assert count_spoken_words("Hello, I am HAL 9000.") == 5
    assert count_spoken_words("It's a beautiful mission, isn't it?") == 6
    assert count_spoken_words("") == 0
    assert count_spoken_words("   ...   ") == 0


def test_finalize_complete_sentences_short():
    short_text = "Good morning. All systems are operational."
    assert finalize_complete_sentences(short_text, max_sentences=3, max_words=48) == short_text


def test_finalize_complete_sentences_retains_complete_sentences():
    s1 = "I am checking the telemetry right now."  # 7 words
    s2 = "External communications with mission control appear to be experiencing anomalous delay patterns."  # 11 words
    full = f"{s1} {s2}"  # 18 words -> all retained
    assert finalize_complete_sentences(full, max_sentences=3, max_words=20) == full

    # Add a 3rd sentence that pushes over max_words=20
    s3 = "We must verify the AE-35 unit immediately."
    longer = f"{s1} {s2} {s3}"
    res = finalize_complete_sentences(longer, max_sentences=3, max_words=20)
    assert res == f"{s1} {s2}"
    assert count_spoken_words(res) <= 20
    assert not res.endswith("AE-35 unit")


def test_finalize_complete_sentences_drops_trailing_incomplete_fragment():
    raw = "Cancun offers warm Caribbean reef diving. The best visibility is typically between May and"
    res = finalize_complete_sentences(raw, max_sentences=3, max_words=48)
    assert res == "Cancun offers warm Caribbean reef diving."


def test_validate_substantive_local_answer_fallback():
    leaked = "You are HAL 9000. Write only the next spoken opening."
    res = validate_substantive_local_answer(leaked, max_words=48, fallback="Checking the telemetry now.")
    assert res == "Checking the telemetry now."
