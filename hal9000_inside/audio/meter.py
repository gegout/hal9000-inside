"""Normalized, smoothed microphone & playback amplitude meters for HAL 9000.

Publishes separate, bounded envelopes (never raw audio) capped at <= 20 Hz:
- VoiceMeterNormalizer: live microphone RMS with fast attack (40 ms) and smooth release (180 ms).
- PlaybackEnvelopeMeter: live TTS playback RMS from MeteredAudioSink, stopping immediately on end/cancel.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict


class VoiceMeterNormalizer:
    """Computes a smooth [0.0, 1.0] envelope and 5-bar quantized level from mic RMS."""

    def __init__(
        self,
        sensitivity: float = 1.0,
        refresh_hz: float = 20.0,
        attack_ms: float = 40.0,
        release_ms: float = 180.0,
        stale_after_ms: int = 1200,
    ) -> None:
        self.sensitivity = max(0.25, min(4.0, float(sensitivity)))
        self.refresh_hz = max(5.0, min(20.0, float(refresh_hz)))
        self.attack_ms = max(5.0, float(attack_ms))
        self.release_ms = max(20.0, float(release_ms))
        self.stale_after_ms = max(400, int(stale_after_ms))
        self._envelope: float = 0.0
        self._last_update_ts: float = 0.0
        self._last_emit_ts: float = 0.0

    @property
    def min_interval_seconds(self) -> float:
        return 1.0 / self.refresh_hz

    @property
    def envelope(self) -> float:
        return self._envelope

    def configure(self, *, sensitivity: float | None = None, refresh_hz: float | None = None) -> None:
        if sensitivity is not None:
            self.sensitivity = max(0.25, min(4.0, float(sensitivity)))
        if refresh_hz is not None:
            self.refresh_hz = max(5.0, min(20.0, float(refresh_hz)))

    def reset(self) -> Dict[str, Any]:
        """Reset envelope immediately when capture stops, HAL is disabled, or sleeping."""
        self._envelope = 0.0
        self._last_update_ts = 0.0
        return {
            "level": 0.0,
            "bars": 0,
            "signal": 0.0,
            "noise_floor": 0.0,
            "is_speaking": False,
            "capturing": False,
            "ptt_ready": False,
            "speech_detected": False,
            "stale_after_ms": self.stale_after_ms,
        }

    def update(
        self,
        *,
        rms: float,
        noise_floor: float,
        capturing: bool,
        ptt_ready: bool,
        speech_detected: bool,
        now: float | None = None,
    ) -> Dict[str, Any] | None:
        """Update envelope with a new microphone RMS frame (40 ms attack / 180 ms release)."""
        ts = time.monotonic() if now is None else float(now)
        dt_ms = (ts - self._last_update_ts) * 1000.0 if self._last_update_ts > 0.0 else 30.0
        dt_ms = max(1.0, min(250.0, dt_ms))
        self._last_update_ts = ts

        if not capturing:
            was_nonzero = self._envelope > 0.005
            self._envelope = 0.0
            if was_nonzero or (ts - self._last_emit_ts) >= self.min_interval_seconds:
                self._last_emit_ts = ts
                payload = self.reset()
                payload["ptt_ready"] = bool(ptt_ready)
                return payload
            return None

        floor = max(float(noise_floor), 8.0)
        above_floor = max(0.0, float(rms) - floor * 0.9)
        snr = (above_floor / max(floor * 1.5, 12.0)) * self.sensitivity
        target = min(1.0, math.log1p(snr * 3.0) / math.log1p(12.0)) if snr > 0.02 else 0.0

        tau_ms = self.attack_ms if target >= self._envelope else self.release_ms
        alpha = 1.0 - math.exp(-dt_ms / tau_ms)
        self._envelope = (alpha * target) + ((1.0 - alpha) * self._envelope)
        if self._envelope < 0.01:
            self._envelope = 0.0

        if (ts - self._last_emit_ts) < self.min_interval_seconds:
            return None
        self._last_emit_ts = ts

        bars = 0
        if self._envelope > 0.04:
            bars = min(5, max(1, int(math.ceil(self._envelope * 5.0))))

        return {
            "level": round(self._envelope, 3),
            "bars": bars,
            "signal": float(rms),
            "noise_floor": float(noise_floor),
            "is_speaking": bool(speech_detected),
            "capturing": True,
            "ptt_ready": bool(ptt_ready),
            "speech_detected": bool(speech_detected),
            "stale_after_ms": self.stale_after_ms,
        }


class PlaybackEnvelopeMeter:
    """Normalizes and throttles actual TTS playback RMS amplitude (<= 20 Hz)."""

    def __init__(self, refresh_hz: float = 20.0, attack_ms: float = 30.0, release_ms: float = 120.0) -> None:
        self.refresh_hz = max(5.0, min(20.0, float(refresh_hz)))
        self.attack_ms = max(5.0, float(attack_ms))
        self.release_ms = max(15.0, float(release_ms))
        self._envelope: float = 0.0
        self._last_update_ts: float = 0.0
        self._last_emit_ts: float = 0.0

    @property
    def min_interval_seconds(self) -> float:
        return 1.0 / self.refresh_hz

    def reset(self) -> Dict[str, Any]:
        self._envelope = 0.0
        self._last_update_ts = 0.0
        self._last_emit_ts = 0.0
        return {"level": 0.0, "playing": False}

    def update(self, amp: float, *, playing: bool, now: float | None = None) -> Dict[str, Any] | None:
        ts = time.monotonic() if now is None else float(now)
        dt_ms = (ts - self._last_update_ts) * 1000.0 if self._last_update_ts > 0.0 else 40.0
        dt_ms = max(1.0, min(250.0, dt_ms))
        self._last_update_ts = ts

        if not playing:
            was_nonzero = self._envelope > 0.005
            self._envelope = 0.0
            if was_nonzero:
                self._last_emit_ts = ts
                return {"level": 0.0, "playing": False}
            return None

        target = max(0.0, min(1.0, float(amp)))
        tau_ms = self.attack_ms if target >= self._envelope else self.release_ms
        alpha = 1.0 - math.exp(-dt_ms / tau_ms)
        self._envelope = (alpha * target) + ((1.0 - alpha) * self._envelope)

        if (ts - self._last_emit_ts) < self.min_interval_seconds:
            return None
        self._last_emit_ts = ts
        return {"level": round(self._envelope, 3), "playing": True}
