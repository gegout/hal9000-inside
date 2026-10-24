"""Full-duplex barge-in capability resolution, echo calibration, physical validation, and acoustic detector."""

from __future__ import annotations

import asyncio
import collections
import datetime
import enum
import hashlib
import hmac
import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from hal9000_inside.audio.manager import SimpleVAD, resample_pcm

logger = logging.getLogger(__name__)

_PROFILE_HMAC_SECRET = b"hal9000-inside-barge-in-profile-signature-v1"


class BargeInMode(str, enum.Enum):
    AUTO = "auto"
    ON = "on"
    OFF = "off"


@dataclass
class BargeInEventTimestamps:
    """Separated monotonic nanosecond timestamps for barge-in latency analysis."""

    user_acoustic_onset_ns: int = 0
    detector_decision_ns: int = 0
    playback_abort_ns: int = 0
    last_audible_sample_ns: int = 0

    @property
    def onset_to_decision_ms(self) -> float:
        if self.user_acoustic_onset_ns > 0 and self.detector_decision_ns >= self.user_acoustic_onset_ns:
            return (self.detector_decision_ns - self.user_acoustic_onset_ns) / 1_000_000.0
        return 0.0

    @property
    def onset_to_abort_ms(self) -> float:
        if self.user_acoustic_onset_ns > 0 and self.playback_abort_ns >= self.user_acoustic_onset_ns:
            return (self.playback_abort_ns - self.user_acoustic_onset_ns) / 1_000_000.0
        return 0.0

    @property
    def onset_to_audible_stop_ms(self) -> float:
        end_ns = self.last_audible_sample_ns or self.playback_abort_ns
        if self.user_acoustic_onset_ns > 0 and end_ns >= self.user_acoustic_onset_ns:
            return (end_ns - self.user_acoustic_onset_ns) / 1_000_000.0
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_acoustic_onset_ns": self.user_acoustic_onset_ns,
            "detector_decision_ns": self.detector_decision_ns,
            "playback_abort_ns": self.playback_abort_ns,
            "last_audible_sample_ns": self.last_audible_sample_ns,
            "onset_to_decision_ms": round(self.onset_to_decision_ms, 2),
            "onset_to_abort_ms": round(self.onset_to_abort_ms, 2),
            "onset_to_audible_stop_ms": round(self.onset_to_audible_stop_ms, 2),
        }


@dataclass
class HostAecStatus:
    available: bool
    backend: str  # "pipewire", "pulseaudio", "none"
    aec_sink_name: Optional[str] = None
    aec_source_name: Optional[str] = None
    snap_confined: bool = False
    snap_audio_access_ok: bool = True
    reason: str = ""


@dataclass
class BargeInCalibrationProfile:
    """Persisted acoustic echo calibration profile tied to a configuration fingerprint."""

    device_fingerprint: str
    input_device: str
    output_device: str
    routing_backend: str
    capture_sample_rate: int
    playback_sample_rate: int
    measured_noise_floor_rms: float
    measured_echo_bleed_rms: float
    attenuation_ratio: float
    estimated_delay_ms: float
    echo_correlation_peak: float
    low_bleed_profile: bool
    calibrated_at_utc: str
    signature: str = ""

    def compute_signature(self) -> str:
        payload = {
            "device_fingerprint": self.device_fingerprint,
            "input_device": self.input_device,
            "output_device": self.output_device,
            "routing_backend": self.routing_backend,
            "capture_sample_rate": self.capture_sample_rate,
            "playback_sample_rate": self.playback_sample_rate,
            "attenuation_ratio": round(self.attenuation_ratio, 5),
            "estimated_delay_ms": round(self.estimated_delay_ms, 2),
            "low_bleed_profile": self.low_bleed_profile,
            "calibrated_at_utc": self.calibrated_at_utc,
        }
        canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hmac.new(_PROFILE_HMAC_SECRET, canonical, hashlib.sha256).hexdigest()

    def verify_signature(self, expected_fingerprint: Optional[str] = None) -> bool:
        if not self.signature:
            return False
        if expected_fingerprint is not None and self.device_fingerprint != expected_fingerprint:
            return False
        return hmac.compare_digest(self.signature, self.compute_signature())


@dataclass
class BargeInValidationRecord:
    """Signed physical barge-in validation record."""

    device_fingerprint: str
    validated_at_utc: str
    silence_phase_false_triggers: int
    prompted_interruptions_total: int
    prompted_interruptions_detected: int
    recall: float
    median_onset_to_stop_ms: float
    max_onset_to_stop_ms: float
    passed: bool
    reason: str
    signature: str = ""

    def compute_signature(self) -> str:
        payload = {
            "device_fingerprint": self.device_fingerprint,
            "validated_at_utc": self.validated_at_utc,
            "silence_phase_false_triggers": self.silence_phase_false_triggers,
            "prompted_interruptions_total": self.prompted_interruptions_total,
            "prompted_interruptions_detected": self.prompted_interruptions_detected,
            "recall": round(self.recall, 4),
            "median_onset_to_stop_ms": round(self.median_onset_to_stop_ms, 2),
            "passed": self.passed,
        }
        canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hmac.new(_PROFILE_HMAC_SECRET, canonical, hashlib.sha256).hexdigest()

    def verify_signature(self, expected_fingerprint: Optional[str] = None) -> bool:
        if not self.signature:
            return False
        if expected_fingerprint is not None and self.device_fingerprint != expected_fingerprint:
            return False
        return hmac.compare_digest(self.signature, self.compute_signature())


@dataclass
class BargeInCapabilityResolution:
    requested_mode: BargeInMode
    effective_mode: BargeInMode  # BargeInMode.ON or BargeInMode.OFF
    supported: bool
    active_strategy: str  # "host_aec", "calibrated_low_bleed", "half_duplex_off"
    reason: str
    device_fingerprint: str
    host_aec: HostAecStatus
    calibration: Optional[BargeInCalibrationProfile] = None
    validation: Optional[BargeInValidationRecord] = None


def compute_audio_config_fingerprint(
    input_device: Optional[str] = None,
    output_device: Optional[str] = None,
    capture_sample_rate: int = 16000,
    playback_sample_rate: int = 22050,
    extra_routing_info: Optional[str] = None,
) -> str:
    """Compute a deterministic fingerprint of the current audio device pair, routing, and sample rates."""
    in_dev = (input_device or "default").strip()
    out_dev = (output_device or "default").strip()
    routing = extra_routing_info
    if routing is None:
        # Query default PipeWire/ALSA sink+source names when available without blocking
        routing = _probe_default_routing_summary()
    raw = f"in={in_dev}|out={out_dev}|sr_in={capture_sample_rate}|sr_out={playback_sample_rate}|route={routing}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _probe_default_routing_summary() -> str:
    if shutil.which("wpctl"):
        try:
            out = subprocess.check_output(
                ["wpctl", "status"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            default_lines = []
            for line in out.splitlines():
                if "*" in line and ("vol:" in line or "Audio" in line):
                    # Strip dynamic volume level so minor volume adjustments don't corrupt identity unless device changes,
                    # or include coarse gain bucket
                    clean = line.split("[vol:")[0].strip()
                    default_lines.append(clean)
            if default_lines:
                return ";".join(default_lines[:2])
        except Exception:
            pass
    return "alsa-default"


def detect_host_aec_support() -> HostAecStatus:
    """Inspect PipeWire / PulseAudio and Snap confinement for an active echo-cancel sink+source pair."""
    snap_name = os.environ.get("SNAP_NAME", "")
    snap_confined = bool(snap_name)
    snap_access_ok = True

    if snap_confined:
        # Check whether pulseaudio / audio-record / audio-playback runtime sockets are accessible
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        pw_sock = Path(xdg_runtime) / "pipewire-0"
        pulse_sock = Path(xdg_runtime) / "pulse" / "native"
        if not pw_sock.exists() and not pulse_sock.exists():
            snap_access_ok = False

    # 1. Check PipeWire via pw-dump or wpctl for echo-cancel nodes
    if shutil.which("pw-dump"):
        try:
            raw = subprocess.check_output(
                ["pw-dump"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            nodes = json.loads(raw)
            aec_sink: Optional[str] = None
            aec_source: Optional[str] = None
            for obj in nodes:
                if not isinstance(obj, dict):
                    continue
                props = obj.get("info", {}).get("props", {})
                if not isinstance(props, dict):
                    continue
                node_name = str(props.get("node.name", ""))
                media_class = str(props.get("media.class", ""))
                desc = str(props.get("node.description", "")).lower()
                if "echo-cancel" in node_name.lower() or "echo cancel" in desc or "aec" in node_name.lower():
                    if "sink" in media_class.lower() or "sink" in node_name.lower() or "playback" in node_name.lower():
                        aec_sink = node_name
                    if "source" in media_class.lower() or "source" in node_name.lower() or "capture" in node_name.lower():
                        aec_source = node_name
            if aec_sink and aec_source:
                if not snap_access_ok:
                    return HostAecStatus(
                        available=False,
                        backend="pipewire",
                        aec_sink_name=aec_sink,
                        aec_source_name=aec_source,
                        snap_confined=snap_confined,
                        snap_audio_access_ok=False,
                        reason="PipeWire echo-cancel nodes exist on host but snap audio/pipewire socket access is blocked.",
                    )
                return HostAecStatus(
                    available=True,
                    backend="pipewire",
                    aec_sink_name=aec_sink,
                    aec_source_name=aec_source,
                    snap_confined=snap_confined,
                    snap_audio_access_ok=True,
                    reason=f"Verified PipeWire AEC routing (sink={aec_sink}, source={aec_source}).",
                )
        except Exception as exc:
            logger.debug("pw-dump inspection failed: %s", exc)

    # 2. Check PulseAudio pactl for module-echo-cancel
    if shutil.which("pactl"):
        try:
            out = subprocess.check_output(
                ["pactl", "list", "short", "modules"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            if "module-echo-cancel" in out:
                return HostAecStatus(
                    available=snap_access_ok,
                    backend="pulseaudio",
                    aec_sink_name="echoCancel_sink",
                    aec_source_name="echoCancel_source",
                    snap_confined=snap_confined,
                    snap_audio_access_ok=snap_access_ok,
                    reason=(
                        "Verified PulseAudio module-echo-cancel active."
                        if snap_access_ok
                        else "PulseAudio module-echo-cancel found but snap socket access is blocked."
                    ),
                )
        except Exception:
            pass

    return HostAecStatus(
        available=False,
        backend="none",
        snap_confined=snap_confined,
        snap_audio_access_ok=snap_access_ok,
        reason=(
            "No host PipeWire/PulseAudio echo-cancel sink+source module is loaded. "
            "Load PipeWire libpipewire-module-echo-cancel or run 'hal9000-inside calibrate-echo' "
            "and 'hal9000-inside validate-barge-in' with a low-bleed/headset profile."
        ),
    )


def save_barge_in_profile(
    profile_path: Path,
    calibration: Optional[BargeInCalibrationProfile] = None,
    validation: Optional[BargeInValidationRecord] = None,
) -> None:
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    if profile_path.exists():
        try:
            existing = json.loads(profile_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    if calibration is not None:
        calibration.signature = calibration.compute_signature()
        existing["calibration"] = asdict(calibration)
    if validation is not None:
        validation.signature = validation.compute_signature()
        existing["validation"] = asdict(validation)

    profile_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_barge_in_profile(
    profile_path: Path,
) -> Tuple[Optional[BargeInCalibrationProfile], Optional[BargeInValidationRecord]]:
    if not profile_path.exists():
        return None, None
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None

    cal_obj: Optional[BargeInCalibrationProfile] = None
    val_obj: Optional[BargeInValidationRecord] = None

    if isinstance(data.get("calibration"), dict):
        try:
            cal_obj = BargeInCalibrationProfile(**data["calibration"])
        except Exception:
            cal_obj = None
    if isinstance(data.get("validation"), dict):
        try:
            val_obj = BargeInValidationRecord(**data["validation"])
        except Exception:
            val_obj = None
    return cal_obj, val_obj


def resolve_barge_in_capability(
    requested_mode: str | BargeInMode = BargeInMode.AUTO,
    *,
    profile_path: Optional[Path] = None,
    input_device: Optional[str] = None,
    output_device: Optional[str] = None,
    capture_sample_rate: int = 16000,
    playback_sample_rate: int = 22050,
    host_aec_override: Optional[HostAecStatus] = None,
    device_fingerprint_override: Optional[str] = None,
) -> BargeInCapabilityResolution:
    """Resolve effective barge-in capability mode ('on' or 'off') and diagnostic reason."""
    try:
        req = BargeInMode(str(requested_mode).lower().strip())
    except ValueError:
        req = BargeInMode.AUTO

    fingerprint = device_fingerprint_override or compute_audio_config_fingerprint(
        input_device=input_device,
        output_device=output_device,
        capture_sample_rate=capture_sample_rate,
        playback_sample_rate=playback_sample_rate,
    )
    host_aec = host_aec_override or detect_host_aec_support()
    cal, val = load_barge_in_profile(profile_path) if profile_path else (None, None)

    if req == BargeInMode.OFF:
        return BargeInCapabilityResolution(
            requested_mode=req,
            effective_mode=BargeInMode.OFF,
            supported=False,
            active_strategy="half_duplex_off",
            reason="Explicitly disabled (--barge-in off); using half-duplex gating and push-to-talk interruption.",
            device_fingerprint=fingerprint,
            host_aec=host_aec,
            calibration=cal,
            validation=val,
        )

    # Check if host AEC is available
    if host_aec.available:
        return BargeInCapabilityResolution(
            requested_mode=req,
            effective_mode=BargeInMode.ON,
            supported=True,
            active_strategy="host_aec",
            reason=host_aec.reason,
            device_fingerprint=fingerprint,
            host_aec=host_aec,
            calibration=cal,
            validation=val,
        )

    # Otherwise check if a signed, fingerprint-matching low-bleed calibration + validation profile exists
    cal_valid = cal is not None and cal.verify_signature(expected_fingerprint=fingerprint)
    val_valid = val is not None and val.verify_signature(expected_fingerprint=fingerprint)

    if cal is not None and not cal_valid:
        reason = (
            f"Saved echo calibration profile invalidated because audio device/routing fingerprint changed "
            f"(profile={cal.device_fingerprint}, current={fingerprint}). Re-run 'hal9000-inside calibrate-echo' "
            f"and 'hal9000-inside validate-barge-in'."
        )
    elif cal_valid and not cal.low_bleed_profile:
        reason = (
            f"Calibrated speaker-to-mic bleed is too high without host AEC "
            f"(attenuation={cal.attenuation_ratio:.2f}, bleed_rms={cal.measured_echo_bleed_rms:.1f}). "
            f"Enable PipeWire/PulseAudio echo-cancel or use a headset."
        )
    elif cal_valid and not val_valid:
        reason = (
            "Echo calibration profile is valid, but physical barge-in validation is missing or invalidated. "
            "Run 'hal9000-inside validate-barge-in'."
        )
    elif cal_valid and val_valid and not val.passed:
        reason = f"Physical barge-in validation did not pass ({val.reason})."
    elif cal_valid and val_valid and val.passed and cal.low_bleed_profile:
        return BargeInCapabilityResolution(
            requested_mode=req,
            effective_mode=BargeInMode.ON,
            supported=True,
            active_strategy="calibrated_low_bleed",
            reason=(
                f"Validated low-bleed profile active (fingerprint={fingerprint[:8]}, "
                f"recall={val.recall:.0%}, median_stop={val.median_onset_to_stop_ms:.0f}ms)."
            ),
            device_fingerprint=fingerprint,
            host_aec=host_aec,
            calibration=cal,
            validation=val,
        )
    else:
        reason = host_aec.reason

    # Neither host AEC nor a validated low-bleed profile is available
    return BargeInCapabilityResolution(
        requested_mode=req,
        effective_mode=BargeInMode.OFF,
        supported=False,
        active_strategy="half_duplex_off",
        reason=reason,
        device_fingerprint=fingerprint,
        host_aec=host_aec,
        calibration=cal,
        validation=val,
    )


class BargeInDetector:
    """Full-duplex interruption detector combining VAD, playback reference echo-residual suppression,
    configurable onset hysteresis, pre-roll retention, and runtime reliability monitoring.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        onset_hysteresis_frames: int = 3,
        pre_roll_ms: int = 450,
        echo_attenuation_ratio: float = 0.25,
        echo_delay_ms: float = 30.0,
        echo_correlation_suppress_threshold: float = 0.78,
        residual_speech_ratio_threshold: float = 0.72,
        min_user_rms_above_echo: float = 80.0,
        max_consecutive_echo_frames_before_unreliable: int = 180,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_samples = int(sample_rate * frame_duration_ms / 1000)
        self.onset_hysteresis_frames = max(1, int(onset_hysteresis_frames))
        self.pre_roll_frames = max(4, int(pre_roll_ms / frame_duration_ms))

        self.echo_attenuation_ratio = float(echo_attenuation_ratio)
        self.echo_delay_frames = max(0, int(round(echo_delay_ms / frame_duration_ms)))
        self.echo_correlation_suppress_threshold = float(echo_correlation_suppress_threshold)
        self.residual_speech_ratio_threshold = float(residual_speech_ratio_threshold)
        self.min_user_rms_above_echo = float(min_user_rms_above_echo)
        self.max_consecutive_echo_frames_before_unreliable = max_consecutive_echo_frames_before_unreliable

        self.vad = SimpleVAD(
            sample_rate=sample_rate,
            frame_duration_ms=frame_duration_ms,
            min_speech_duration_ms=frame_duration_ms * self.onset_hysteresis_frames,
        )
        # Complete initial noise floor calibration faster with conservative baseline
        self.vad._initial_calibration_frames = 3
        self.vad.noise_floor = 45.0

        self._pre_roll: Deque[bytes] = collections.deque(maxlen=self.pre_roll_frames)
        self._reference_history: Deque[np.ndarray] = collections.deque(maxlen=40)
        self._ref_byte_remainder = bytearray()

        self._candidate_onset_count: int = 0
        self._first_candidate_onset_ns: int = 0
        self._high_unexplained_bleed_frames: int = 0
        self.unreliable_reason: Optional[str] = None
        self.last_event_timestamps: Optional[BargeInEventTimestamps] = None

    def reset(self) -> None:
        self._candidate_onset_count = 0
        self._first_candidate_onset_ns = 0
        self._pre_roll.clear()
        self._reference_history.clear()
        self._ref_byte_remainder.clear()

    def feed_reference_pcm(self, pcm_bytes: bytes, playback_sample_rate: int = 22050) -> None:
        """Feed currently playing HAL TTS reference audio so detector can estimate acoustic echo."""
        if not pcm_bytes:
            return
        resampled = resample_pcm(pcm_bytes, playback_sample_rate, self.sample_rate)
        self._ref_byte_remainder.extend(resampled)
        frame_bytes_len = self.frame_samples * 2
        while len(self._ref_byte_remainder) >= frame_bytes_len:
            chunk = bytes(self._ref_byte_remainder[:frame_bytes_len])
            del self._ref_byte_remainder[:frame_bytes_len]
            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
            self._reference_history.append(arr)

    def get_pre_roll_frames(self) -> List[bytes]:
        return list(self._pre_roll)

    def _estimate_echo_and_correlation(self, mic_samples: np.ndarray) -> Tuple[float, float, float]:
        """Return (estimated_echo_rms, max_normalized_correlation, residual_rms) across plausible delay lags."""
        if not self._reference_history or len(mic_samples) == 0:
            mic_rms = float(np.std(mic_samples)) if len(mic_samples) else 0.0
            return 0.0, 0.0, mic_rms

        mic_centered = mic_samples - np.mean(mic_samples)
        mic_norm = float(np.linalg.norm(mic_centered))
        mic_rms = float(np.std(mic_centered))
        if mic_norm < 1e-6:
            return 0.0, 0.0, 0.0

        best_corr = 0.0
        best_ref_rms = 0.0
        best_residual_rms = mic_rms

        # Search across recent reference frames (accounting for acoustic delay and jitter)
        for ref_arr in self._reference_history:
            if len(ref_arr) != len(mic_centered):
                continue
            ref_centered = ref_arr - np.mean(ref_arr)
            ref_norm = float(np.linalg.norm(ref_centered))
            ref_rms = float(np.std(ref_centered))
            if ref_norm < 1e-3:
                continue

            # Check sub-frame shifts (-240..+240 in 40-sample / 2.5ms steps, plus fine shifts around 0)
            for shift in (-200, -160, -120, -80, -40, -16, 0, 16, 40, 80, 120, 160, 200):
                if shift == 0:
                    r_slice = ref_centered
                    m_slice = mic_centered
                elif shift > 0:
                    r_slice = ref_centered[:-shift]
                    m_slice = mic_centered[shift:]
                else:
                    s = -shift
                    r_slice = ref_centered[s:]
                    m_slice = mic_centered[:-s]

                denom = float(np.linalg.norm(r_slice) * np.linalg.norm(m_slice))
                if denom < 1e-6:
                    continue
                corr = abs(float(np.dot(r_slice, m_slice)) / denom)
                if corr > best_corr:
                    best_corr = corr
                    best_ref_rms = ref_rms
                    # Orthogonal projection residual: m_res = m_slice - alpha * r_slice
                    alpha = float(np.dot(r_slice, m_slice)) / float(np.dot(r_slice, r_slice) + 1e-6)
                    # Cap alpha to physical bleed range so loud user speech with weak coincidental correlation isn't erased
                    max_alpha = max(0.35, self.echo_attenuation_ratio * 1.45)
                    alpha_clamped = max(-max_alpha, min(max_alpha, alpha))
                    residual = m_slice - alpha_clamped * r_slice
                    best_residual_rms = float(np.std(residual))

        # Use local lag window around configured echo_delay_frames (4 frames = 120ms) for expected echo envelope
        recent_refs = list(self._reference_history)[-4:]
        local_ref_rms = float(np.percentile([float(np.std(r)) for r in recent_refs], 75)) if recent_refs else 0.0
        expected_echo_rms = max(best_ref_rms, local_ref_rms) * self.echo_attenuation_ratio

        return expected_echo_rms, best_corr, best_residual_rms

    def process_duplex_frame(
        self,
        frame_bytes: bytes,
        *,
        playback_active: bool = True,
        frame_timestamp_ns: Optional[int] = None,
    ) -> Tuple[bool, Optional[BargeInEventTimestamps]]:
        """Process one 16kHz PCM capture frame during playback.

        Returns `(barge_in_triggered, event_timestamps)`.
        """
        now_ns = frame_timestamp_ns if frame_timestamp_ns is not None else time.monotonic_ns()
        if len(frame_bytes) < self.frame_samples * 2:
            return False, None

        frame = frame_bytes[: self.frame_samples * 2]
        self._pre_roll.append(frame)

        if self.unreliable_reason is not None:
            return False, None

        # High-pass filter via VAD to remove DC/hum
        filtered = self.vad.hpf.process(frame)
        mic_samples = np.frombuffer(filtered, dtype=np.int16).astype(np.float64)
        mic_rms = float(np.std(mic_samples))

        # Base VAD threshold
        vad_thresh = max(85.0, self.vad.noise_floor * self.vad.threshold_factor)
        if mic_rms <= vad_thresh:
            # Quiet frame: update noise floor when playback is not active
            if not playback_active:
                self.vad.noise_floor = self.vad.noise_floor * 0.95 + mic_rms * 0.05
            self._candidate_onset_count = 0
            self._first_candidate_onset_ns = 0
            self._high_unexplained_bleed_frames = max(0, self._high_unexplained_bleed_frames - 1)
            return False, None

        is_genuine_user_speech = False
        if not playback_active or not self._reference_history:
            is_genuine_user_speech = mic_rms > vad_thresh
        else:
            expected_echo_rms, corr, residual_rms = self._estimate_echo_and_correlation(mic_samples)

            # Case 1: High correlation with reference playback AND residual energy is modest -> pure echo
            if corr >= self.echo_correlation_suppress_threshold and residual_rms < max(
                self.min_user_rms_above_echo * 1.4, expected_echo_rms * self.residual_speech_ratio_threshold
            ):
                is_genuine_user_speech = False
                # Track if raw mic bleed is saturating near full scale (unreliable acoustic isolation)
                if mic_rms > 6500.0:
                    self._high_unexplained_bleed_frames += 1
                    if self._high_unexplained_bleed_frames >= self.max_consecutive_echo_frames_before_unreliable:
                        self.unreliable_reason = (
                            "Acoustic echo bleed saturated microphone input during playback; "
                            "disabling hands-free barge-in for safety."
                        )
            else:
                # Case 2: Check whether residual energy after echo projection
                # significantly exceeds both expected echo bleed residual and noise floor
                required_rms = max(
                    vad_thresh * 1.25,
                    expected_echo_rms * self.residual_speech_ratio_threshold + self.min_user_rms_above_echo,
                )
                effective_energy = residual_rms if corr >= 0.35 else mic_rms
                if effective_energy >= required_rms:
                    is_genuine_user_speech = True
                else:
                    is_genuine_user_speech = False

        if is_genuine_user_speech:
            if self._candidate_onset_count == 0:
                self._first_candidate_onset_ns = now_ns
            self._candidate_onset_count += 1

            if self._candidate_onset_count >= self.onset_hysteresis_frames:
                decision_ns = time.monotonic_ns() if frame_timestamp_ns is None else now_ns
                ev = BargeInEventTimestamps(
                    user_acoustic_onset_ns=self._first_candidate_onset_ns,
                    detector_decision_ns=decision_ns,
                )
                self.last_event_timestamps = ev
                self._candidate_onset_count = 0
                self._first_candidate_onset_ns = 0
                return True, ev
        else:
            self._candidate_onset_count = 0
            self._first_candidate_onset_ns = 0

        return False, None


async def run_echo_calibration(
    *,
    audio_source: Any,
    audio_sink: Any,
    tts_engine: Optional[Any] = None,
    profile_path: Path,
    input_device: Optional[str] = None,
    output_device: Optional[str] = None,
    capture_sample_rate: int = 16000,
    playback_sample_rate: int = 22050,
) -> BargeInCalibrationProfile:
    """Measure ambient noise floor and speaker-to-mic acoustic bleed, and persist a signed calibration profile."""
    fingerprint = compute_audio_config_fingerprint(
        input_device=input_device,
        output_device=output_device,
        capture_sample_rate=capture_sample_rate,
        playback_sample_rate=playback_sample_rate,
    )

    frame_samples = int(capture_sample_rate * 0.03)  # 30ms
    # Generate a known deterministic 1.2s multi-tone + speech probe at playback_sample_rate
    duration_s = 1.2
    t = np.linspace(0.0, duration_s, int(playback_sample_rate * duration_s), endpoint=False)
    probe_wave = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 550.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 1100.0 * t)
    )
    # Apply envelope modulation so delay cross-correlation has a sharp peak
    env = np.where((t >= 0.15) & (t <= 0.95), 1.0, 0.0)
    probe_pcm_int16 = (probe_wave * env * 12000.0).astype(np.int16)
    probe_pcm_bytes = probe_pcm_int16.tobytes()

    ambient_rms_values: List[float] = []
    playback_rms_values: List[float] = []
    captured_playback_frames: List[np.ndarray] = []

    stream_gen = audio_source.stream_frames(frame_samples=frame_samples)
    try:
        # Phase 1: Measure ambient silence (15 frames = 450ms)
        for _ in range(15):
            try:
                frame = await asyncio.wait_for(stream_gen.__anext__(), timeout=1.0)
            except (StopAsyncIteration, asyncio.TimeoutError):
                break
            arr = np.frombuffer(frame[: frame_samples * 2], dtype=np.int16).astype(np.float64)
            if len(arr):
                ambient_rms_values.append(float(np.std(arr)))

        # Phase 2: Play probe while capturing 40 frames (1.2s)
        loop = asyncio.get_running_loop()
        play_future = loop.run_in_executor(None, audio_sink.play_pcm, probe_pcm_bytes)
        for _ in range(40):
            try:
                frame = await asyncio.wait_for(stream_gen.__anext__(), timeout=1.0)
            except (StopAsyncIteration, asyncio.TimeoutError):
                break
            arr = np.frombuffer(frame[: frame_samples * 2], dtype=np.int16).astype(np.float64)
            if len(arr):
                playback_rms_values.append(float(np.std(arr)))
                captured_playback_frames.append(arr)
        try:
            await asyncio.wait_for(play_future, timeout=2.0)
        except Exception:
            pass
    finally:
        try:
            await stream_gen.aclose()
        except Exception:
            pass
        audio_source.stop()

    noise_rms = float(np.median(ambient_rms_values)) if ambient_rms_values else 45.0
    bleed_rms = float(np.percentile(playback_rms_values, 85)) if playback_rms_values else noise_rms
    probe_ref_16k = np.frombuffer(
        resample_pcm(probe_pcm_bytes, playback_sample_rate, capture_sample_rate),
        dtype=np.int16,
    ).astype(np.float64)
    ref_rms = float(np.std(probe_ref_16k)) if len(probe_ref_16k) else 5000.0
    attenuation = max(0.0, (bleed_rms - noise_rms) / max(ref_rms, 1.0))

    # Estimate delay and peak normalized cross-correlation
    est_delay_ms = 30.0
    peak_corr = 0.0
    if captured_playback_frames and len(probe_ref_16k) > 0:
        cap_concat = np.concatenate(captured_playback_frames)
        max_lag_samples = min(int(0.25 * capture_sample_rate), len(cap_concat) - 100)
        ref_seg = probe_ref_16k[: min(len(probe_ref_16k), len(cap_concat) - max(0, max_lag_samples))]
        ref_norm = float(np.linalg.norm(ref_seg))
        if ref_norm > 1e-3 and len(ref_seg) > 100:
            for lag in range(0, max(1, max_lag_samples), 80):
                seg = cap_concat[lag : lag + len(ref_seg)]
                if len(seg) < len(ref_seg):
                    break
                seg_norm = float(np.linalg.norm(seg))
                if seg_norm > 1e-3:
                    c = abs(float(np.dot(ref_seg, seg)) / (ref_norm * seg_norm))
                    if c > peak_corr:
                        peak_corr = c
                        est_delay_ms = (lag / capture_sample_rate) * 1000.0

    # A profile qualifies as low-bleed if attenuation ratio <= 0.35 and bleed_rms < 1800
    low_bleed = bool(attenuation <= 0.35 and bleed_rms < 1800.0)
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    profile = BargeInCalibrationProfile(
        device_fingerprint=fingerprint,
        input_device=input_device or "default",
        output_device=output_device or "default",
        routing_backend=_probe_default_routing_summary(),
        capture_sample_rate=capture_sample_rate,
        playback_sample_rate=playback_sample_rate,
        measured_noise_floor_rms=round(noise_rms, 2),
        measured_echo_bleed_rms=round(bleed_rms, 2),
        attenuation_ratio=round(attenuation, 5),
        estimated_delay_ms=round(est_delay_ms, 2),
        echo_correlation_peak=round(peak_corr, 4),
        low_bleed_profile=low_bleed,
        calibrated_at_utc=now_utc,
    )
    profile.signature = profile.compute_signature()
    save_barge_in_profile(profile_path, calibration=profile)
    return profile


async def run_guided_barge_in_validation(
    *,
    audio_source: Any,
    audio_sink: Any,
    tts_engine: Optional[Any],
    profile_path: Path,
    input_device: Optional[str] = None,
    output_device: Optional[str] = None,
    capture_sample_rate: int = 16000,
    playback_sample_rate: int = 22050,
    prompt_trials: int = 2,
    silence_frames: int = 35,
    trial_frames: int = 45,
    print_fn: Callable[[str], None] = print,
) -> BargeInValidationRecord:
    """Run a guided physical barge-in test:
    1. Plays HAL speech while asking the user to remain silent (measures false triggers).
    2. Plays HAL speech while prompting the user to interrupt (measures recall and onset-to-stop latency).
    Persists a signed validation record tied to the current device fingerprint.
    """
    fingerprint = compute_audio_config_fingerprint(
        input_device=input_device,
        output_device=output_device,
        capture_sample_rate=capture_sample_rate,
        playback_sample_rate=playback_sample_rate,
    )
    cal, _ = load_barge_in_profile(profile_path)
    attenuation = cal.attenuation_ratio if (cal and cal.device_fingerprint == fingerprint) else 0.22
    delay_ms = cal.estimated_delay_ms if (cal and cal.device_fingerprint == fingerprint) else 30.0

    detector = BargeInDetector(
        sample_rate=capture_sample_rate,
        echo_attenuation_ratio=max(0.08, attenuation),
        echo_delay_ms=delay_ms,
    )

    def _synth_or_tone(text: str, duration_s: float = 1.5) -> bytes:
        if tts_engine is not None:
            try:
                pcm = tts_engine.synthesize(text)
                if pcm:
                    return pcm
            except Exception:
                pass
        t = np.linspace(0.0, duration_s, int(playback_sample_rate * duration_s), endpoint=False)
        sig = (0.3 * np.sin(2.0 * np.pi * 240.0 * t) + 0.2 * np.sin(2.0 * np.pi * 480.0 * t)) * 9000.0
        return sig.astype(np.int16).tobytes()

    frame_samples = int(capture_sample_rate * 0.03)
    false_triggers = 0
    detected_interruptions = 0
    latencies_ms: List[float] = []

    stream_gen = audio_source.stream_frames(frame_samples=frame_samples)
    try:
        print_fn("[Phase 1/2] Playing HAL reference speech. Please remain completely SILENT...")
        silence_Check_pcm = _synth_or_tone(
            "Calibration check phase one. Please remain silent while I speak this test sentence."
        )
        detector.feed_reference_pcm(silence_Check_pcm, playback_sample_rate=playback_sample_rate)
        loop = asyncio.get_running_loop()
        play_fut = loop.run_in_executor(None, audio_sink.play_pcm, silence_Check_pcm)

        for _ in range(silence_frames):
            try:
                frame = await asyncio.wait_for(stream_gen.__anext__(), timeout=1.0)
            except (StopAsyncIteration, asyncio.TimeoutError):
                break
            trig, _ = detector.process_duplex_frame(frame, playback_active=True)
            if trig:
                false_triggers += 1
        audio_sink.stop()
        try:
            await asyncio.wait_for(play_fut, timeout=1.0)
        except Exception:
            pass

        # Phase 2: Prompted interruptions
        for trial_idx in range(1, prompt_trials + 1):
            print_fn(f"[Phase 2/2 - Trial {trial_idx}/{prompt_trials}] Please INTERRUPT me now by speaking clearly...")
            detector.reset()
            trial_pcm = _synth_or_tone(
                "Please interrupt me now by saying stop or hello while this sentence is still playing."
            )
            detector.feed_reference_pcm(trial_pcm, playback_sample_rate=playback_sample_rate)
            play_fut = loop.run_in_executor(None, audio_sink.play_pcm, trial_pcm)
            trial_triggered = False

            for _ in range(trial_frames):
                try:
                    frame = await asyncio.wait_for(stream_gen.__anext__(), timeout=1.0)
                except (StopAsyncIteration, asyncio.TimeoutError):
                    break
                trig, ev = detector.process_duplex_frame(frame, playback_active=True)
                if trig and ev is not None:
                    audio_sink.stop()
                    stop_ns = time.monotonic_ns()
                    ev.playback_abort_ns = stop_ns
                    ev.last_audible_sample_ns = stop_ns
                    detected_interruptions += 1
                    latencies_ms.append(ev.onset_to_audible_stop_ms)
                    trial_triggered = True
                    break
            audio_sink.stop()
            try:
                await asyncio.wait_for(play_fut, timeout=1.0)
            except Exception:
                pass
            if not trial_triggered:
                print_fn(f"  Trial {trial_idx}: no interruption detected.")
    finally:
        try:
            await stream_gen.aclose()
        except Exception:
            pass
        audio_source.stop()

    recall = detected_interruptions / max(1, prompt_trials)
    med_lat = float(np.median(latencies_ms)) if latencies_ms else 0.0
    max_lat = float(np.max(latencies_ms)) if latencies_ms else 0.0
    passed = bool(
        false_triggers == 0
        and detected_interruptions > 0
        and recall >= 0.90
        and med_lat <= 300.0
    )
    if passed:
        reason = (
            f"Validation passed: 0 false triggers, recall={recall:.0%} "
            f"({detected_interruptions}/{prompt_trials}), median stop={med_lat:.1f}ms."
        )
    else:
        reason = (
            f"Validation failed: false_triggers={false_triggers}, "
            f"recall={recall:.0%} ({detected_interruptions}/{prompt_trials}), "
            f"median_stop={med_lat:.1f}ms (target: 0 false triggers, >=90% recall, <=300ms stop)."
        )

    record = BargeInValidationRecord(
        device_fingerprint=fingerprint,
        validated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        silence_phase_false_triggers=false_triggers,
        prompted_interruptions_total=prompt_trials,
        prompted_interruptions_detected=detected_interruptions,
        recall=round(recall, 4),
        median_onset_to_stop_ms=round(med_lat, 2),
        max_onset_to_stop_ms=round(max_lat, 2),
        passed=passed,
        reason=reason,
    )
    record.signature = record.compute_signature()
    save_barge_in_profile(profile_path, validation=record)
    return record


__all__ = [
    "BargeInMode",
    "BargeInEventTimestamps",
    "HostAecStatus",
    "BargeInCalibrationProfile",
    "BargeInValidationRecord",
    "BargeInCapabilityResolution",
    "BargeInDetector",
    "AcousticCorpusCase",
    "AcousticCorpusEvaluation",
    "compute_audio_config_fingerprint",
    "detect_host_aec_support",
    "save_barge_in_profile",
    "load_barge_in_profile",
    "resolve_barge_in_capability",
    "run_echo_calibration",
    "run_guided_barge_in_validation",
    "evaluate_barge_in_corpus",
]


@dataclass
class AcousticCorpusCase:
    """One labelled full-duplex acoustic test case (negative echo-only or positive interruption)."""

    case_id: str
    is_positive_interruption: bool
    reference_pcm_22k: bytes
    captured_mic_pcm_16k: bytes
    attenuation_ratio: float
    delay_ms: float
    onset_frame_index: int = 0
    description: str = ""
    provenance: str = "real_piper_hal_voice_plus_synthesized_room_channel"


@dataclass
class AcousticCorpusEvaluation:
    """Results of running the BargeInDetector over a labelled acoustic corpus."""

    negative_cases_total: int
    false_triggers: int
    positive_cases_total: int
    detected_interruptions: int
    recall: float
    median_onset_to_decision_ms: float
    max_onset_to_decision_ms: float
    passed: bool
    failure_reasons: List[str] = field(default_factory=list)


def evaluate_barge_in_corpus(
    cases: List[AcousticCorpusCase],
    *,
    detector_factory: Optional[Callable[[AcousticCorpusCase], BargeInDetector]] = None,
    min_recall: float = 0.90,
    max_false_triggers: int = 0,
) -> AcousticCorpusEvaluation:
    """Evaluate a labelled acoustic corpus for both false triggers and interruption recall.

    Explicitly fails if:
    - Any negative case triggers (`false_triggers > max_false_triggers`)
    - There are 0 positive cases or the detector misses all interruptions (`detected_interruptions == 0`)
    - Detection recall on positive cases is below `min_recall` (default 90%)
    """
    neg_total = 0
    false_triggers = 0
    pos_total = 0
    pos_detected = 0
    decision_latencies_ms: List[float] = []
    reasons: List[str] = []

    for case in cases:
        det = (
            detector_factory(case)
            if detector_factory is not None
            else BargeInDetector(
                sample_rate=16000,
                echo_attenuation_ratio=max(0.08, case.attenuation_ratio),
                echo_delay_ms=case.delay_ms,
            )
        )
        ref_16k_bytes = resample_pcm(case.reference_pcm_22k, 22050, 16000)
        frame_bytes = det.frame_samples * 2
        mic_bytes = case.captured_mic_pcm_16k
        total_frames = len(mic_bytes) // frame_bytes

        triggered_at_frame: Optional[int] = None
        trig_ev: Optional[BargeInEventTimestamps] = None
        for f_idx in range(total_frames):
            ref_chunk = ref_16k_bytes[f_idx * frame_bytes : (f_idx + 1) * frame_bytes]
            if ref_chunk:
                det.feed_reference_pcm(ref_chunk, playback_sample_rate=16000)
            chunk = mic_bytes[f_idx * frame_bytes : (f_idx + 1) * frame_bytes]
            sim_ns = (f_idx + 1) * det.frame_duration_ms * 1_000_000
            trig, ev = det.process_duplex_frame(chunk, playback_active=True, frame_timestamp_ns=sim_ns)
            if trig:
                triggered_at_frame = f_idx
                trig_ev = ev
                break

        if case.is_positive_interruption:
            pos_total += 1
            if triggered_at_frame is not None and triggered_at_frame >= max(0, case.onset_frame_index - 1):
                pos_detected += 1
                if trig_ev is not None:
                    decision_latencies_ms.append(trig_ev.onset_to_decision_ms)
            else:
                reasons.append(f"Missed positive interruption case '{case.case_id}' ({case.description})")
        else:
            neg_total += 1
            if triggered_at_frame is not None:
                false_triggers += 1
                reasons.append(
                    f"False trigger on negative echo case '{case.case_id}' at frame {triggered_at_frame}"
                )

    recall = float(pos_detected) / float(pos_total) if pos_total > 0 else 0.0
    if pos_total == 0 or pos_detected == 0:
        reasons.append("Detector detected 0 positive interruptions (0% recall).")
    elif recall < min_recall:
        reasons.append(f"Detection recall {recall:.1%} is below required minimum {min_recall:.1%}.")
    if false_triggers > max_false_triggers:
        reasons.append(f"False triggers ({false_triggers}) exceeded maximum allowed ({max_false_triggers}).")

    passed = (
        neg_total > 0
        and pos_total > 0
        and false_triggers <= max_false_triggers
        and pos_detected > 0
        and recall >= min_recall
    )
    med_ms = float(np.median(decision_latencies_ms)) if decision_latencies_ms else 0.0
    max_ms = float(np.max(decision_latencies_ms)) if decision_latencies_ms else 0.0

    return AcousticCorpusEvaluation(
        negative_cases_total=neg_total,
        false_triggers=false_triggers,
        positive_cases_total=pos_total,
        detected_interruptions=pos_detected,
        recall=round(recall, 4),
        median_onset_to_decision_ms=round(med_ms, 2),
        max_onset_to_decision_ms=round(max_ms, 2),
        passed=passed,
        failure_reasons=reasons,
    )
