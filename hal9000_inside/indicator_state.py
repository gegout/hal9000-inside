"""Deterministic 7-state indicator resolver for HAL 9000 GNOME top-bar integration.

Enforces the authoritative state priority order and monotonic turn/task revision
guards so obsolete or background events never override foreground state:

Priority (highest first):
    DISABLED -> SLEEPING -> SPEAKING -> LISTENING (active user speech)
    -> RESEARCHING -> THINKING -> LISTENING (armed) -> IDLE
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Dict, Optional


class IndicatorState(str, enum.Enum):
    DISABLED = "disabled"
    SLEEPING = "sleeping"
    SPEAKING = "speaking"
    LISTENING = "listening"
    RESEARCHING = "researching"
    THINKING = "thinking"
    SILENT_CHAT = "silent_chat"
    IDLE = "idle"


@dataclass
class IndicatorSnapshot:
    state: IndicatorState
    enabled: bool
    sleeping: bool
    speaking: bool
    user_speech_active: bool
    mic_capturing: bool
    ptt_ready: bool
    foreground_thinking: bool
    foreground_researching: bool
    silent_chat_active: bool
    chat_streaming: bool
    turn_id: int
    task_revision: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "indicator_state": self.state.value,
            "enabled": self.enabled,
            "is_sleeping": self.sleeping,
            "is_speaking": self.speaking,
            "user_speech_active": self.user_speech_active,
            "mic_capturing": self.mic_capturing,
            "ptt_ready": self.ptt_ready,
            "is_thinking": self.foreground_thinking,
            "is_researching": self.foreground_researching,
            "silent_chat_active": self.silent_chat_active,
            "chat_streaming": self.chat_streaming,
            "turn_id": self.turn_id,
            "task_revision": self.task_revision,
        }


class IndicatorStateResolver:
    """Single deterministic state machine driven by authoritative HAL events."""

    def __init__(self, *, enabled: bool = True, mic_capturing: bool = True) -> None:
        self.enabled: bool = bool(enabled)
        self.sleeping: bool = False
        self.speaking: bool = False
        self.user_speech_active: bool = False
        self.mic_capturing: bool = bool(mic_capturing)
        self.ptt_ready: bool = False
        self.foreground_thinking: bool = False
        self.foreground_researching: bool = False
        self.silent_chat_active: bool = False
        self.chat_streaming: bool = False
        self.turn_id: int = 0
        self.task_revision: int = 0
        self._active_research_turn: Optional[int] = None

    def resolve(self) -> IndicatorState:
        """Compute the exact indicator state according to the strict priority table."""
        if not self.enabled:
            return IndicatorState.DISABLED
        if self.sleeping:
            return IndicatorState.SLEEPING
        if self.silent_chat_active:
            # Never display speaking or listening activity during Silent Chat
            if self.foreground_researching:
                return IndicatorState.RESEARCHING
            if self.foreground_thinking:
                return IndicatorState.THINKING
            return IndicatorState.SILENT_CHAT
        if self.speaking:
            return IndicatorState.SPEAKING
        if self.user_speech_active and self.mic_capturing:
            return IndicatorState.LISTENING
        if self.foreground_researching:
            return IndicatorState.RESEARCHING
        if self.foreground_thinking:
            return IndicatorState.THINKING
        if self.mic_capturing:
            return IndicatorState.LISTENING
        return IndicatorState.IDLE

    def snapshot(self) -> IndicatorSnapshot:
        return IndicatorSnapshot(
            state=self.resolve(),
            enabled=self.enabled,
            sleeping=self.sleeping,
            speaking=self.speaking,
            user_speech_active=self.user_speech_active,
            mic_capturing=self.mic_capturing,
            ptt_ready=self.ptt_ready,
            foreground_thinking=self.foreground_thinking,
            foreground_researching=self.foreground_researching,
            silent_chat_active=self.silent_chat_active,
            chat_streaming=self.chat_streaming,
            turn_id=self.turn_id,
            task_revision=self.task_revision,
        )

    def set_silent_chat(self, active: bool) -> IndicatorState:
        self.silent_chat_active = bool(active)
        if self.silent_chat_active:
            self.speaking = False
            self.user_speech_active = False
            self.mic_capturing = False
            self.ptt_ready = False
        else:
            self.chat_streaming = False
        return self.resolve()

    def set_chat_streaming(self, streaming: bool) -> IndicatorState:
        self.chat_streaming = bool(streaming) and self.silent_chat_active and self.enabled and not self.sleeping
        if self.chat_streaming:
            self.foreground_thinking = False
        return self.resolve()

    # --- Authoritative state transitions ---

    def set_enabled(self, enabled: bool) -> IndicatorState:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.speaking = False
            self.user_speech_active = False
            self.foreground_thinking = False
            self.foreground_researching = False
        return self.resolve()

    def set_sleeping(self, sleeping: bool) -> IndicatorState:
        self.sleeping = bool(sleeping)
        if self.sleeping:
            self.speaking = False
            self.user_speech_active = False
            self.foreground_thinking = False
            self.foreground_researching = False
        return self.resolve()

    def set_mic_state(self, *, capturing: bool, ptt_ready: bool = False) -> IndicatorState:
        self.mic_capturing = bool(capturing)
        self.ptt_ready = bool(ptt_ready)
        if not self.mic_capturing:
            self.user_speech_active = False
        return self.resolve()

    def set_user_speech(self, active: bool) -> IndicatorState:
        self.user_speech_active = bool(active) and self.enabled and not self.sleeping and self.mic_capturing
        return self.resolve()

    def start_thinking(self, turn_id: int) -> bool:
        """Accept a completed user utterance; reject obsolete turn IDs."""
        if turn_id < self.turn_id:
            return False
        self.turn_id = turn_id
        self.user_speech_active = False
        if self.enabled and not self.sleeping:
            self.foreground_thinking = True
        return True

    def end_thinking(self, turn_id: int) -> bool:
        """Clear thinking when playback starts or request terminates; reject obsolete turn IDs."""
        if turn_id < self.turn_id:
            return False
        self.foreground_thinking = False
        if self._active_research_turn is not None and self._active_research_turn <= turn_id:
            self.foreground_researching = False
            self._active_research_turn = None
        return True

    def start_research(self, task_revision: int, *, foreground: bool = True, turn_id: Optional[int] = None) -> bool:
        """Activate RESEARCHING only for foreground research/tools with monotonic revision.

        Unrelated background research (`foreground=False`) never overrides foreground thinking.
        """
        if not foreground:
            return False
        if task_revision < self.task_revision:
            return False
        if turn_id is not None and turn_id < self.turn_id:
            return False
        self.task_revision = task_revision
        if turn_id is not None:
            self.turn_id = max(self.turn_id, turn_id)
            self._active_research_turn = turn_id
        if self.enabled and not self.sleeping:
            self.foreground_researching = True
        return True

    def end_research(self, task_revision: int) -> bool:
        """Restore appropriate state when research completes, fails, or is cancelled."""
        if task_revision < self.task_revision:
            return False
        self.foreground_researching = False
        self._active_research_turn = None
        return True

    def set_speaking(self, speaking: bool, turn_id: Optional[int] = None) -> bool:
        """Activate or stop SPEAKING immediately based on actual TTS playback."""
        if turn_id is not None and turn_id < self.turn_id:
            return False
        if turn_id is not None:
            self.turn_id = max(self.turn_id, turn_id)
        self.speaking = bool(speaking) and self.enabled and not self.sleeping
        if self.speaking:
            # Spec: THINKING ends when playback starts
            self.foreground_thinking = False
            self.foreground_researching = False
        return True
