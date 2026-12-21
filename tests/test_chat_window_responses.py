"""Regression tests for chat window responses and auto-scroll reliability."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.ipc_handlers import process_silent_chat_turn, process_text_turn


def _make_fake_assistant(stream_chunks=None, generate_reply="Fallback reply", sleeping=False):
    events = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, **_kwargs):
            events.append((event_type, payload))

    class FakeRouter:
        async def stream_response(self, messages, **_kwargs):
            if isinstance(stream_chunks, Exception):
                raise stream_chunks
            for ch in (stream_chunks or []):
                yield ch

        async def generate(self, messages, **_kwargs):
            return {"content": generate_reply}, None, None

    assistant = SimpleNamespace(
        _turn_sequence=0,
        _active_chat_cancel_scope=None,
        _turn_active=False,
        is_sleeping=sleeping,
        current_episode_id="ep1",
        retrieval_deadline_ms=200,
        system_prompt="",
        indicator_resolver=MagicMock(),
        _emit_indicator_status=MagicMock(),
        sleep_manager=MagicMock(),
        wake_from_sleep=AsyncMock(),
        scheduler=MagicMock(),
        silent_chat=SimpleNamespace(active=True),
        memory=MagicMock(
            start_episode=MagicMock(return_value="ep1"),
            record_turn=MagicMock(),
            search=MagicMock(return_value=[]),
            get_recent_turns=MagicMock(return_value=[]),
        ),
        context_manager=SimpleNamespace(remote_context="", local_context=""),
        persona_store=MagicMock(format_for_prompt=MagicMock(return_value="")),
        router=FakeRouter(),
        ipc_server=FakeIpc(),
        ui=MagicMock(),
        tts=MagicMock(),
        playback=MagicMock(),
    )
    return assistant, events


def test_process_silent_chat_turn_streams_and_completes():
    assistant, events = _make_fake_assistant(stream_chunks=["Hello ", "Cédric."])
    asyncio.run(process_silent_chat_turn(assistant, "Hi HAL", "msg_1"))

    chunks = [p["chunk"] for t, p in events if t == MessageType.EVT_CHAT_CHUNK]
    done = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert "".join(chunks) == "Hello Cédric."
    assert len(done) == 1
    assert done[0]["message_id"] == "msg_1"
    assert done[0]["text"] == "Hello Cédric."


def test_process_silent_chat_turn_falls_back_when_stream_is_empty():
    assistant, events = _make_fake_assistant(stream_chunks=[], generate_reply="Recovered answer.")
    asyncio.run(process_silent_chat_turn(assistant, "Are you there?", "msg_2"))

    done = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert done[0]["text"] == "Recovered answer."


def test_process_silent_chat_turn_always_emits_done_on_error():
    assistant, events = _make_fake_assistant(stream_chunks=RuntimeError("backend down"))
    asyncio.run(process_silent_chat_turn(assistant, "Test error", "msg_3"))

    done = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert done[0]["message_id"] == "msg_3"
    assert "interruption" in done[0]["text"].lower()


def test_process_text_turn_uses_stream_response_and_wakes_hal():
    assistant, events = _make_fake_assistant(stream_chunks=["I hear you ", "in dialogue."], sleeping=True)
    asyncio.run(process_text_turn(assistant, "Hello from dialogue view"))

    assistant.wake_from_sleep.assert_awaited_once()
    assistant_turns = [p for t, p in events if t == "EVT_DIALOGUE" and p.get("role") == "assistant"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0]["text"] == "I hear you in dialogue."
