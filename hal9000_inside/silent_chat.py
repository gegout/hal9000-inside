"""Authoritative Silent Chat communication mode controller for HAL 9000.

Silent Chat is owned by HAL itself (not GUI toggles):
- Preserves prior audio configuration (muted, mic_enabled, ptt_active).
- Locks speaker muted=True, microphone=False, push-to-talk=False while active.
- Invalidates stale playback commands via a monotonic generation counter.
- Restores prior audio configuration cleanly on explicit exit while respecting
  current enabled/sleeping state and any newer intentional overrides.
- Tracks explicit delivery channels (voice | text | partial | not_delivered)
  so answers are never duplicated across channels.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Dict, Optional


class DeliveryChannel(str, enum.Enum):
    VOICE = "voice"
    TEXT = "text"
    PARTIAL = "partial"
    NOT_DELIVERED = "not_delivered"


@dataclass(frozen=True)
class SavedAudioState:
    muted: bool
    mic_enabled: bool
    ptt_active: bool


class SilentChatController:
    """Single authoritative owner of Silent Chat mode inside HAL 9000."""

    def __init__(self, *, start_active: bool = False) -> None:
        self._active: bool = bool(start_active)
        self._generation_id: int = 1 if start_active else 0
        self._saved: Optional[SavedAudioState] = (
            SavedAudioState(muted=False, mic_enabled=True, ptt_active=False) if start_active else None
        )
        self._overrides: Dict[str, bool] = {}

    @property
    def active(self) -> bool:
        return self._active

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def saved_audio_state(self) -> Optional[SavedAudioState]:
        return self._saved

    def is_audio_locked(self) -> bool:
        return self._active

    def is_playback_generation_valid(self, gen_id: int) -> bool:
        return (not self._active) and (gen_id == self._generation_id)

    def enter(self, *, muted: bool, mic_enabled: bool, ptt_active: bool) -> Dict[str, Any]:
        """Enter Silent Chat, preserving the previous audio configuration once."""
        if not self._active:
            self._saved = SavedAudioState(
                muted=bool(muted),
                mic_enabled=bool(mic_enabled),
                ptt_active=bool(ptt_active),
            )
            self._overrides.clear()
            self._active = True
            self._generation_id += 1
        return {
            "silent_chat_active": True,
            "audio_disabled": True,
            "generation_id": self._generation_id,
        }

    def record_intentional_override(self, key: str, value: bool) -> None:
        """Record an explicit settings change made while in Silent Chat for restore."""
        if key in ("muted", "mic_enabled", "ptt_active"):
            self._overrides[key] = bool(value)

    def exit(self, *, enabled: bool = True, sleeping: bool = False) -> Dict[str, Any]:
        """Exit Silent Chat and compute the restored audio configuration.

        Never triggers replay of text responses or undelivered speech.
        """
        if not self._active:
            return {
                "silent_chat_active": False,
                "restored": None,
                "generation_id": self._generation_id,
            }

        saved = self._saved or SavedAudioState(muted=False, mic_enabled=True, ptt_active=False)
        restored_muted = self._overrides.get("muted", saved.muted)
        restored_mic = self._overrides.get("mic_enabled", saved.mic_enabled)
        restored_ptt = self._overrides.get("ptt_active", saved.ptt_active)

        # Respect current disabled or sleeping state (never unexpectedly re-arm audio)
        if not enabled or sleeping:
            restored_ptt = False

        self._active = False
        self._saved = None
        self._overrides.clear()
        self._generation_id += 1

        return {
            "silent_chat_active": False,
            "restored": {
                "muted": restored_muted,
                "mic_enabled": restored_mic,
                "ptt_active": restored_ptt,
            },
            "generation_id": self._generation_id,
        }
