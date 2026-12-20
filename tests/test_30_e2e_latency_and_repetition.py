"""30 End-to-End Campaign Tests for Latency (< 2.5s), Non-Repetition, Meaningful Responses, and Model Error Reporting.

Criteria verified:
1. Time between request of user and first word spoken < 2.5 seconds.
2. Responses are NOT repetitive across consecutive or multi-turn queries.
3. Responses are meaningful each time (substantive, answering the query).
4. If an error occurs in model execution (local or remote), HAL explicitly indicates it.
"""

import asyncio
import os
import re
import time
from typing import List, Optional
import pytest

pytestmark = [pytest.mark.requires_models, pytest.mark.requires_secrets]

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from hal9000_inside.llm.client import LLMClient, load_openrouter_api_key
from hal9000_inside.tts.hal_piper import HalPiperTTS


class MockUI:
    def __init__(self):
        self.state = "IDLE"
        self.replies: List[str] = []
        self.infos: List[str] = []
        self.errors: List[str] = []
        self.committed_users: List[str] = []

    def set_state(self, state: str):
        self.state = state

    def show_committed_user(self, text: str):
        self.committed_users.append(text)

    def show_hal_reply(self, reply: str):
        self.replies.append(reply)

    def show_info(self, info: str):
        self.infos.append(info)

    def show_error(self, err: str):
        self.errors.append(err)


class MockAudioController:
    def __init__(self):
        self.playback_active = False

    def notify_playback_started(self):
        self.playback_active = True

    def notify_playback_stopped(self):
        self.playback_active = False


class DirectPlayback:
    def __init__(self):
        self.played_chunks: List[bytes] = []

    def play_pcm(self, pcm_bytes: bytes):
        if pcm_bytes:
            self.played_chunks.append(pcm_bytes)


@pytest.fixture
def test_assistant():
    """Create a configured test Hal9000Assistant instance."""
    cfg = load_config()
    assistant = Hal9000Assistant(
        config=cfg,
        local_only=False,
    )
    mock_ui = MockUI()
    assistant.ui = mock_ui
    assistant.audio_ctrl = MockAudioController()
    assistant.playback = DirectPlayback()
    # Warm up TTS and Embeddings
    if hasattr(assistant.tts, "load"):
        assistant.tts.load()
    if hasattr(assistant.memory, "search"):
        assistant.memory.search("warmup", 1)
    return assistant


TEST_QUERIES = [
    # 1-10: General knowledge, science, and space
    "Hal, can you hear me?",
    "What is your primary function?",
    "What is the status of the ship's telemetry?",
    "What is the distance between the Earth and the Moon?",
    "Can you explain what quantum computing is in simple terms?",
    "What is the theory of general relativity?",
    "How does a neural network process visual data?",
    "What is the capital of France?",
    "Who was Alan Turing?",
    "What is the speed of light in vacuum?",

    # 11-20: AI, frontier tech, and programming
    "What are frontier technologies in artificial intelligence?",
    "Can you elaborate on transformer architecture?",
    "What is the role of attention mechanisms in language models?",
    "How do autonomous spacecraft navigate deep space?",
    "What is nuclear fusion and why is it challenging?",
    "What is the Doppler effect?",
    "Explain what an operating system kernel does.",
    "What is the difference between CPU and GPU architectures?",
    "How do reinforcement learning algorithms work?",
    "What is the purpose of the Turing test?",

    # 21-30: Interactive conversation & mission queries
    "Are all navigational subsystems operating normally?",
    "Can you monitor the life support system status?",
    "What would happen if communications with Earth are interrupted?",
    "Tell me about the history of the Apollo missions.",
    "What is the estimated travel time to Mars using current propulsion?",
    "Explain the concept of entropy in thermodynamics.",
    "What is machine learning interpretability?",
    "How does radar telemetry measure velocity?",
    "What is the significance of the James Webb Space Telescope?",
    "Hal, summarize our operational readiness."
]


@pytest.mark.asyncio
async def test_30_e2e_campaign_latency_and_meaningfulness(test_assistant):
    """Run 30 distinct queries and verify latency < 2.5s, non-repetition, and meaningfulness."""
    assert len(TEST_QUERIES) == 30

    delivered_responses = []
    latencies_to_first_audio_ms = []

    canned_phrases = [
        "not sure i understand your comment",
        "could you please rephrase",
        "clarify your request",
    ]

    for idx, query in enumerate(TEST_QUERIES, 1):
        test_assistant.ui.replies.clear()
        test_assistant.playback.played_chunks.clear()

        # Simulate user speech end at current monotonic clock
        speech_end_ns = time.monotonic_ns()

        t_call_start = time.perf_counter()
        await test_assistant._handle_turn(query, user_speech_end_ns=speech_end_ns)
        total_turn_elapsed_s = time.perf_counter() - t_call_start

        # Retrieve delivery report and timings
        rep = test_assistant.last_turn_delivery_report
        assert rep is not None, f"Turn {idx} ({query}) produced no delivery report."

        # Measure time from user speech end to first audio submitted
        t_dict = rep.timings.to_dict()
        first_audio_ms = float(t_dict.get("speech_end_to_first_audio_submitted_ms") or 0.0)

        # Fallback to software measurement if timestamp was not populated
        if first_audio_ms <= 0.0 and rep.timings.first_audio_submitted_ns:
            first_audio_ms = (rep.timings.first_audio_submitted_ns - speech_end_ns) / 1_000_000.0

        latencies_to_first_audio_ms.append(first_audio_ms)

        # Get reply text
        reply = rep.delivered_text or rep.delivered_Or_partial_text_for_context() or rep.generated_full_text
        reply = reply.strip()

        print(f"[{idx}/30] Query: {query!r}")
        print(f"       Reply: {reply!r}")
        print(f"       First audio latency: {first_audio_ms:.1f}ms | Total turn: {total_turn_elapsed_s:.2f}s")

        # Criterion 1: First spoken word audio latency MUST be < 2500ms
        assert first_audio_ms < 2500.0, (
            f"Turn {idx} latency {first_audio_ms:.1f}ms exceeded 2500ms budget for query: {query}"
        )

        # Criterion 2: Must NOT be a canned apology
        reply_lower = reply.lower()
        for canned in canned_phrases:
            assert canned not in reply_lower, (
                f"Turn {idx} produced canned unhelpful response: {reply}"
            )

        # Criterion 2b: Must not repeat recent responses verbatim
        if delivered_responses:
            assert reply_lower != delivered_responses[-1].lower(), (
                f"Turn {idx} repeated previous turn's response verbatim: {reply}"
            )

        # Criterion 3: Must be meaningful (at least 3 words, substantive)
        words = reply.split()
        assert len(words) >= 3, f"Turn {idx} response was too short/empty: {reply!r}"

        delivered_responses.append(reply)

    # Global campaign stats
    avg_latency = sum(latencies_to_first_audio_ms) / len(latencies_to_first_audio_ms)
    max_latency = max(latencies_to_first_audio_ms)
    min_latency = min(latencies_to_first_audio_ms)
    print(f"\n30-Turn Campaign Summary:")
    print(f"Average latency to first word: {avg_latency:.1f}ms")
    print(f"Min latency: {min_latency:.1f}ms | Max latency: {max_latency:.1f}ms")
    assert avg_latency < 2000.0, f"Average latency {avg_latency:.1f}ms was above 2000ms"
    assert max_latency < 2500.0, f"Peak latency {max_latency:.1f}ms exceeded 2500ms limit"


@pytest.mark.asyncio
async def test_model_error_explicit_indication(test_assistant):
    """Verify Criterion 4: If an error occurs in model execution (local or remote), HAL explicitly indicates it."""
    # Sabotage router clients to simulate combined local and remote failure
    bad_client = LLMClient(api_key="bad_key", base_url="http://127.0.0.1:9999/v1", model="invalid-model")
    test_assistant.router.remote_client = bad_client
    test_assistant.router.local_client = bad_client

    test_assistant.ui.replies.clear()
    test_assistant.ui.errors.clear()

    await test_assistant._handle_turn("Hal, what is the status of the auxiliary reactor?")

    # HAL must have caught the error and delivered an explicit verbal diagnostic
    assert len(test_assistant.ui.replies) > 0, "No reply was delivered on model execution error"
    combined_replies = " ".join(test_assistant.ui.replies).lower()

    print(f"Model error responses from HAL: {test_assistant.ui.replies}")
    # Verify explicit failure indication
    error_keywords = ["offline", "unreachable", "error", "fault", "failed", "processing", "databanks"]
    assert any(kw in combined_replies for kw in error_keywords), (
        f"HAL failed to explicitly indicate model execution error: {test_assistant.ui.replies}"
    )
