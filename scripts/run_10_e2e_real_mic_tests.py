#!/usr/bin/env python3
"""10 End-to-End Real Voice Tests (2 minutes each) over Physical Speaker -> Microphone.

Each test launches the real `hal9000-inside run` process (listening on the default
physical microphone via ALSA/PipeWire, transcribing with Parakeet TDT ONNX, replying
first via local `gemma4-e4b` at http://localhost:8336/v1 with thinking disabled, and
speaking out loud via Piper TTS).

User utterances are synthesized with Piper (with per-scenario pitch/rate variations)
and played out loud via `pw-play` so HAL 9000 hears them through the real microphone.
Real-time IPC events (`EVT_STATUS`, `EVT_DIALOGUE`) and session logs are captured to
measure end-to-end acoustic latency, LLM latency, TTS latency, STT accuracy, and
reply quality.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hal9000_inside.ipc.client import IpcClient
from hal9000_inside.ipc.protocol import MessageType

HAL_SAY_BIN = "/home/cgegout/.local/bin/hal-say"

SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "name": "Linux & GPU Systems",
        "semitones": -3.0,
        "turns": [
            "Good evening HAL. Can you explain how PipeWire manages audio routing on Ubuntu?",
            "What is the main advantage of running local language models on a dedicated GPU?",
            "How does Linux memory paging behave when VRAM fills up during inference?",
            "What command can I use to inspect active GPU processes on NVIDIA hardware?",
            "Why is INT4 or Q4 quantization popular for local models?",
            "How does a high-pass filter help clean up microphone input?",
            "What is the difference between a systemd user service and a system service?",
            "Can you summarize two quick habits for keeping a Linux workstation responsive?",
            "How do Unix domain sockets compare to TCP for local IPC?",
            "Thank you HAL, that concludes our systems check.",
        ],
    },
    {
        "id": 2,
        "name": "Spacecraft & Orbital Mechanics",
        "semitones": +2.0,
        "turns": [
            "HAL, explain what a Hohmann transfer orbit is in simple terms.",
            "Why do spacecraft use gravity assists around Jupiter or Venus?",
            "What makes the Earth-Sun L2 Lagrange point useful for space telescopes?",
            "How does the Oberth effect help rockets save propellant?",
            "What is the main challenge of thermal management in the vacuum of space?",
            "Why do low Earth orbit satellites experience atmospheric drag?",
            "How do reaction wheels orient a spacecraft without firing thrusters?",
            "What is the difference between apogee and perigee?",
            "How long does a radio signal take to travel from Earth to Mars on average?",
            "Thank you HAL, mission parameters confirmed.",
        ],
    },
    {
        "id": 3,
        "name": "Wingfoiling & Hydrodynamics",
        "semitones": +3.5,
        "turns": [
            "HAL, how does a hydrofoil generate lift underwater compared to an airplane wing?",
            "What happens when you choose a higher aspect ratio front wing for wingfoiling?",
            "Why does ventilation occur when the foil breaches the water surface?",
            "How should I adjust the mast position if the board feels too nose heavy?",
            "What wind speed is typically needed to get on foil with a large front wing?",
            "Why are carbon masts preferred over aluminum masts for carving?",
            "What is the key to keeping speed during a foil jibe?",
            "How does swell period affect downwind foiling glide?",
            "What basic safety gear should every wingfoiler wear offshore?",
            "Great advice HAL, thanks for the hydrodynamics briefing.",
        ],
    },
    {
        "id": 4,
        "name": "Robotics & ROS 2",
        "semitones": -1.5,
        "turns": [
            "HAL, what problem does ROS 2 solve compared to writing raw sockets for robots?",
            "How does DDS publish-subscribe messaging help multi-robot teams?",
            "What is the role of a lifecycle node in a safety-critical robot?",
            "Why do mobile robots combine wheel odometry with an IMU?",
            "What is the difference between 2D LiDAR SLAM and visual odometry?",
            "How does a hardware watchdog timer protect an autonomous robot?",
            "Why does real-time motor control care about kernel jitter?",
            "What is zero-copy shared memory transport used for in robotics?",
            "How do you prevent camera frames from backing up in an object detection pipeline?",
            "Thanks HAL, that covers our robotics architecture review.",
        ],
    },
    {
        "id": 5,
        "name": "Physics & Optics",
        "semitones": +1.0,
        "turns": [
            "Good evening HAL, can you explain why the sky looks blue using Rayleigh scattering?",
            "Why do sunsets often appear orange or red near the horizon?",
            "What is the difference between reflection and refraction of light?",
            "How does a fiber optic cable keep light trapped inside the glass core?",
            "Why do astronauts float in orbit even though Earth's gravity is still strong there?",
            "What is the difference between heat and temperature in physics?",
            "How does a laser produce coherent light compared to an ordinary lamp?",
            "Why does sound travel faster in water than in air?",
            "What is the Doppler effect in simple terms?",
            "Thank you HAL, that was a clear physics briefing.",
            "Can you remind me what makes a superconductor different from a normal copper wire?",
            "Excellent, thank you HAL.",
        ],
    },
    {
        "id": 6,
        "name": "Rust & Software Architecture",
        "semitones": -4.0,
        "turns": [
            "HAL, why do systems engineers appreciate Rust's ownership and borrowing model?",
            "What is the core idea behind hexagonal architecture, also called ports and adapters?",
            "How does dependency inversion make business logic easier to test?",
            "What is the difference between concurrency and parallelism in async Rust?",
            "Why should compiler and Clippy warnings be fixed rather than silenced?",
            "When should you introduce a trait versus keeping a concrete type?",
            "How do simulated clocks help test timeout and retry logic?",
            "What makes an error type ergonomic at a module boundary?",
            "Why are small, focused commits easier to review and bisect?",
            "Thanks HAL, solid engineering principles.",
        ],
    },
    {
        "id": 7,
        "name": "Cognitive Architecture & AI Memory",
        "semitones": +2.5,
        "turns": [
            "HAL, how does episodic memory differ from semantic memory in an AI assistant?",
            "Why is cosine similarity commonly used for vector memory retrieval?",
            "What is the purpose of a bounded context summary in long conversations?",
            "How can a voice assistant avoid repeating the same canned apology?",
            "What does interoception mean for an artificial intelligence system?",
            "Why is offline memory consolidation during sleep cycles useful?",
            "How should an assistant handle conflicting facts retrieved from memory?",
            "Why is it important to keep internal reasoning separate from spoken output?",
            "What makes a voice response feel natural rather than robotic?",
            "Thank you HAL, interesting perspective on cognition.",
        ],
    },
    {
        "id": 8,
        "name": "Rapid Short-Turn Q&A",
        "semitones": +4.0,
        "turns": [
            "HAL, what is the speed of light in kilometers per second?",
            "What is twelve multiplied by fourteen?",
            "Which planet in our solar system has the most moons?",
            "What is the chemical symbol for tungsten?",
            "In what year did Apollo 11 land on the Moon?",
            "What is the capital of Iceland?",
            "How many bits are in a single byte?",
            "What is the freezing point of water in Kelvin?",
            "Which ocean is the deepest on Earth?",
            "What is the square root of two hundred fifty six?",
            "Which gas makes up most of Earth's atmosphere?",
            "Thank you HAL, rapid check complete.",
        ],
    },
    {
        "id": 9,
        "name": "Follow-ups & Corrections",
        "semitones": -2.0,
        "turns": [
            "HAL, tell me briefly about the planet Saturn.",
            "How many hours is a day on that planet?",
            "Sorry, I meant Jupiter instead of Saturn. How long is a day there?",
            "Keep your answers to one short sentence from now on, please.",
            "What is its largest moon called?",
            "Does that moon have a magnetic field?",
            "Now compare it briefly to Europa.",
            "Which spacecraft is currently studying Jupiter?",
            "Can you summarize what we just discussed in one sentence?",
            "Perfect, thank you HAL.",
        ],
    },
    {
        "id": 10,
        "name": "Daily Assistant & Debugging",
        "semitones": +0.5,
        "turns": [
            "HAL, give me a three-step checklist for debugging a flaky network service.",
            "What should I check first if a local HTTP server returns connection refused?",
            "How can I tell whether a latency spike comes from STT, the LLM, or TTS?",
            "What is a good way to prevent background tasks from blocking application startup?",
            "Why is atomic file replacement safer than overwriting a config file in place?",
            "How should I structure logs so post-mortem debugging is fast?",
            "What is the benefit of running a quick smoke test before a long test campaign?",
            "How do you know when a system is ready for production?",
            "Give me one final motivational remark in your classic style.",
            "Thank you HAL, end of campaign.",
        ],
    },
]

DIALOGUE_LOG_RE = re.compile(
    r"\[DIALOGUE\] HAL 9000: \"(.*?)\"\s+\[mood=([^,]+),\s*route=([^,]+),\s*model=([^,]+),\s*llm=([0-9.]+)ms,\s*tts=([0-9.]+)ms"
)


def render_scenario_wavs_with_hal_say(prompts: List[str], out_dir: Path) -> List[tuple[str, Path]]:
    """Pre-render all scenario user utterances using `hal-say --render-dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [HAL_SAY_BIN, "--render-dir", str(out_dir)],
        input=json.dumps(prompts),
        text=True,
        check=True,
    )
    return [(prompt, out_dir / f"{idx:02d}.wav") for idx, prompt in enumerate(prompts)]


def word_overlap_ratio(expected: str, actual: str) -> float:
    exp_words = set(re.findall(r"[a-zA-Z0-9àâäéèêëïîôöùûüç]+", expected.lower()))
    act_words = set(re.findall(r"[a-zA-Z0-9àâäéèêëïîôöùûüç]+", actual.lower()))
    if not exp_words:
        return 1.0
    return round(len(exp_words & act_words) / len(exp_words), 3)


class IpcObserver:
    """Observes HAL 9000 IPC events thread-safely for accurate real-time turn-taking & latency."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.connected = asyncio.Event()
        self.state: str = "idle"
        self.state_changed = asyncio.Event()
        self.speaking_started = asyncio.Event()
        self.speaking_start_ts: Optional[float] = None
        self.listening_again = asyncio.Event()
        self.last_user_text: str = ""
        self.last_hal_text: str = ""
        self.user_dialogue_ev = asyncio.Event()
        self.hal_dialogue_ev = asyncio.Event()
        self.status_payload: Dict[str, Any] = {}

    def reset_turn(self) -> None:
        self.speaking_started.clear()
        self.speaking_start_ts = None
        self.listening_again.clear()
        self.last_user_text = ""
        self.last_hal_text = ""
        self.user_dialogue_ev.clear()
        self.hal_dialogue_ev.clear()

    def on_connected(self) -> None:
        self._loop.call_soon_threadsafe(self.connected.set)

    def on_event(self, msg: Any) -> None:
        ts = time.monotonic()
        self._loop.call_soon_threadsafe(self._handle_event, msg, ts)

    def _handle_event(self, msg: Any, ts: float) -> None:
        mtype = getattr(msg, "type", None)
        payload = getattr(msg, "payload", {}) or {}
        if mtype == MessageType.EVT_STATUS:
            self.status_payload = payload
            new_state = str(payload.get("state", "")).lower()
            prev = self.state
            self.state = new_state
            self.state_changed.set()
            if new_state == "speaking" and not self.speaking_started.is_set():
                self.speaking_start_ts = ts
                self.speaking_started.set()
            if prev == "speaking" and new_state == "listening":
                self.listening_again.set()
        elif mtype == MessageType.EVT_DIALOGUE:
            role = payload.get("role")
            text = str(payload.get("text", "")).strip()
            if role == "user" and text:
                self.last_user_text = text
                self.user_dialogue_ev.set()
            elif role == "assistant" and text:
                self.last_hal_text = text
                self.hal_dialogue_ev.set()


def parse_new_dialogue_logs(log_path: Path, offset: int) -> tuple[List[Dict[str, Any]], int]:
    if not log_path.is_file():
        return [], offset
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    chunk = text[offset:]
    new_offset = len(text)
    entries = []
    for m in DIALOGUE_LOG_RE.finditer(chunk):
        entries.append(
            {
                "reply": m.group(1),
                "mood": m.group(2).strip(),
                "route": m.group(3).strip(),
                "model": m.group(4).strip(),
                "llm_ms": float(m.group(5)),
                "tts_ms": float(m.group(6)),
            }
        )
    return entries, new_offset


async def run_single_scenario(
    scenario: Dict[str, Any],
    duration_seconds: float,
    max_turns: Optional[int],
    tmp_dir: Path,
) -> Dict[str, Any]:
    sid = scenario["id"]
    name = scenario["name"]
    prompts = scenario["turns"]
    if max_turns is not None:
        prompts = prompts[:max_turns]

    print(f"\n=== TEST {sid}/10: {name} (target {duration_seconds:.0f}s) ===", flush=True)

    # Pre-render user WAVs via `hal-say --render-dir` so playback has zero generation jitter
    wav_paths = render_scenario_wavs_with_hal_say(prompts, tmp_dir / f"scenario_{sid:02d}")

    # Track newest log file created by this HAL session
    logs_dir = Path.home() / ".local" / "share" / "hal9000-inside" / "logs"
    before_logs = set(logs_dir.glob("hal900-inside_*.logs")) if logs_dir.is_dir() else set()

    spawn_log = tmp_dir / f"hal_proc_{sid}.log"
    lf = open(spawn_log, "w", encoding="utf-8")
    proc = await asyncio.create_subprocess_exec(
        "/home/cgegout/.local/bin/hal9000-inside",
        "run",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=lf,
        stderr=asyncio.subprocess.STDOUT,
    )

    obs = IpcObserver(asyncio.get_running_loop())
    client = IpcClient(on_event=obs.on_event, on_connected=obs.on_connected)
    client.start()

    turn_results: List[Dict[str, Any]] = []
    session_start = time.monotonic()
    log_path: Optional[Path] = None
    log_offset = 0

    try:
        # Wait for IPC connection and LISTENING state
        await asyncio.wait_for(obs.connected.wait(), timeout=20.0)
        t_wait_ready = time.monotonic()
        while obs.state != "listening" and (time.monotonic() - t_wait_ready) < 20.0:
            obs.state_changed.clear()
            try:
                await asyncio.wait_for(obs.state_changed.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
        # Allow mic baseline noise calibration to settle (~1.0s)
        await asyncio.sleep(1.0)

        after_logs = set(logs_dir.glob("hal900-inside_*.logs")) if logs_dir.is_dir() else set()
        new_logs = sorted(after_logs - before_logs, key=lambda p: p.stat().st_mtime)
        if new_logs:
            log_path = new_logs[-1]

        conv_start = time.monotonic()
        turn_idx = 0

        while True:
            elapsed = time.monotonic() - conv_start
            if elapsed >= duration_seconds and turn_idx > 0:
                break
            if turn_idx >= len(wav_paths):
                if duration_seconds <= 0 or elapsed >= duration_seconds:
                    break
                # Stop after exhausting unique prompts if close to target
                break

            prompt, wav_path = wav_paths[turn_idx]
            turn_idx += 1
            obs.reset_turn()

            # Play synthesized user voice out of physical speakers
            play_proc = await asyncio.create_subprocess_exec(
                "pw-play",
                str(wav_path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await play_proc.wait()
            t_user_end = time.monotonic()

            # Wait for HAL to start speaking (or produce a reply)
            heard_reply = False
            acoustic_latency_ms: Optional[float] = None
            try:
                await asyncio.wait_for(obs.speaking_started.wait(), timeout=15.0)
                if obs.speaking_start_ts is not None:
                    acoustic_latency_ms = round((obs.speaking_start_ts - t_user_end) * 1000.0, 1)
                heard_reply = True
            except asyncio.TimeoutError:
                heard_reply = obs.hal_dialogue_ev.is_set()

            # Wait for HAL to finish speaking and return to LISTENING
            if heard_reply:
                try:
                    await asyncio.wait_for(obs.listening_again.wait(), timeout=40.0)
                except asyncio.TimeoutError:
                    pass
                # Clean half-duplex cooldown margin so HAL unmutes and flushes logs before next turn
                await asyncio.sleep(1.2)
            else:
                await asyncio.sleep(0.8)

            # Parse HAL session log for exact LLM/TTS timings & route/model (retry briefly for flush)
            log_entry: Dict[str, Any] = {}
            if log_path is not None:
                for _ in range(10):
                    entries, log_offset = parse_new_dialogue_logs(log_path, log_offset)
                    if entries:
                        log_entry = entries[-1]
                        break
                    await asyncio.sleep(0.1)

            hal_reply = obs.last_hal_text or log_entry.get("reply", "")
            stt_text = obs.last_user_text
            overlap = word_overlap_ratio(prompt, stt_text) if stt_text else 0.0
            has_thinking_leak = bool(
                re.search(r"<think>|<\|thought\|>|/no_think|Thinking Process:", hal_reply, re.IGNORECASE)
            )

            rec = {
                "turn": turn_idx,
                "prompt": prompt,
                "stt_transcript": stt_text,
                "stt_word_overlap": overlap,
                "hal_reply": hal_reply,
                "acoustic_latency_ms": acoustic_latency_ms,
                "llm_ms": log_entry.get("llm_ms"),
                "tts_ms": log_entry.get("tts_ms"),
                "route": log_entry.get("route"),
                "model": log_entry.get("model"),
                "thinking_leak": has_thinking_leak,
                "heard_reply": heard_reply,
            }
            turn_results.append(rec)
            print(
                f"  [T{turn_idx:02d} +{time.monotonic()-conv_start:5.1f}s] "
                f"acoustic={acoustic_latency_ms}ms llm={rec['llm_ms']}ms tts={rec['tts_ms']}ms "
                f"model={rec['model']} overlap={overlap:.2f} | "
                f"STT={stt_text[:45]!r} -> HAL={hal_reply[:65]!r}",
                flush=True,
            )

            if max_turns is not None and turn_idx >= max_turns:
                break

        conv_elapsed = round(time.monotonic() - conv_start, 2)
    finally:
        # Cleanly shut down HAL via IPC then terminate process
        try:
            client.send_command(MessageType.CMD_SHUTDOWN, {})
        except Exception:
            pass
        await asyncio.sleep(0.5)
        try:
            client.stop()
        except Exception:
            pass
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        lf.close()

    latencies = [t["acoustic_latency_ms"] for t in turn_results if t["acoustic_latency_ms"] is not None]
    llm_times = [t["llm_ms"] for t in turn_results if t["llm_ms"] is not None]
    tts_times = [t["tts_ms"] for t in turn_results if t["tts_ms"] is not None]
    overlaps = [t["stt_word_overlap"] for t in turn_results if t["stt_transcript"]]
    replies_norm = [t["hal_reply"].strip().lower() for t in turn_results if t["hal_reply"]]
    unique_replies = len(set(replies_norm))

    summary = {
        "id": sid,
        "name": name,
        "conversation_seconds": conv_elapsed if "conv_elapsed" in locals() else round(time.monotonic() - session_start, 2),
        "turns_completed": len(turn_results),
        "turns_replied": sum(1 for t in turn_results if t["heard_reply"]),
        "unique_replies": unique_replies,
        "thinking_leaks": sum(1 for t in turn_results if t["thinking_leak"]),
        "models_used": sorted({t["model"] for t in turn_results if t["model"]}),
        "routes_used": sorted({t["route"] for t in turn_results if t["route"]}),
        "avg_acoustic_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "p95_acoustic_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "avg_llm_ms": round(sum(llm_times) / len(llm_times), 1) if llm_times else None,
        "avg_tts_ms": round(sum(tts_times) / len(tts_times), 1) if tts_times else None,
        "avg_stt_overlap": round(sum(overlaps) / len(overlaps), 3) if overlaps else None,
        "turns": turn_results,
    }
    print(
        f"  -> DONE Test {sid}: {summary['turns_replied']}/{summary['turns_completed']} replied, "
        f"avg_acoustic={summary['avg_acoustic_latency_ms']}ms, avg_llm={summary['avg_llm_ms']}ms, "
        f"avg_tts={summary['avg_tts_ms']}ms, stt_overlap={summary['avg_stt_overlap']}",
        flush=True,
    )
    return summary


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a quick 1-turn acoustic smoke check")
    parser.add_argument("--duration", type=float, default=120.0, help="Target conversation duration per test in seconds (default: 120)")
    parser.add_argument("--tests", type=int, default=10, help="Number of scenarios to run (default: 10)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "e2e_10x2m_report.json")
    args = parser.parse_args()

    scenarios = SCENARIOS[:1] if args.smoke else SCENARIOS[: args.tests]
    duration = 10.0 if args.smoke else args.duration
    max_turns = 1 if args.smoke else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    campaign_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="hal9000_e2e_mic_") as td:
        tmp_dir = Path(td)
        for sc in scenarios:
            res = await run_single_scenario(
                sc,
                duration_seconds=duration,
                max_turns=max_turns,
                tmp_dir=tmp_dir,
            )
            results.append(res)
            # Save incremental report after every scenario
            report = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "smoke" if args.smoke else "full_10x2m",
                "elapsed_seconds": round(time.monotonic() - campaign_start, 2),
                "scenarios": results,
            }
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    all_lat = [t["acoustic_latency_ms"] for r in results for t in r["turns"] if t["acoustic_latency_ms"] is not None]
    all_llm = [t["llm_ms"] for r in results for t in r["turns"] if t["llm_ms"] is not None]
    all_tts = [t["tts_ms"] for r in results for t in r["turns"] if t["tts_ms"] is not None]
    total_turns = sum(r["turns_completed"] for r in results)
    total_replied = sum(r["turns_replied"] for r in results)
    total_leaks = sum(r["thinking_leaks"] for r in results)

    print("\n================ CAMPAIGN SUMMARY ================")
    print(f"Scenarios: {len(results)} | Turns replied: {total_replied}/{total_turns} | Thinking leaks: {total_leaks}")
    if all_lat:
        print(
            f"Acoustic latency (user speech end -> HAL speaking): "
            f"avg={sum(all_lat)/len(all_lat):.1f}ms, median={float(np.median(all_lat)):.1f}ms, "
            f"p95={float(np.percentile(all_lat, 95)):.1f}ms, max={max(all_lat):.1f}ms"
        )
    if all_llm:
        print(f"LLM (gemma4-e4b): avg={sum(all_llm)/len(all_llm):.1f}ms, p95={float(np.percentile(all_llm, 95)):.1f}ms")
    if all_tts:
        print(f"TTS first-audio:  avg={sum(all_tts)/len(all_tts):.1f}ms, p95={float(np.percentile(all_tts, 95)):.1f}ms")
    print(f"Report saved to: {args.output}")
    return 0 if total_replied == total_turns and total_leaks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
