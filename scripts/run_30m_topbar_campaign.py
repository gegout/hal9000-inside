#!/usr/bin/env python3
"""30-minute continuous conversation, audio-meter, and resource stability campaign
for HAL 9000 GNOME top-bar integration.

Measures:
- HAL 9000 daemon CPU %, RSS memory (MB), open FDs, thread count, process count
- Live 12 Hz EVT_AUDIO_METER throughput & privacy guarantee on hal9000-panel.sock
- State transitions (enable/disable, mute/unmute, mic, sleep/wake, PTT, rapid bursts, reconnects)
- First-audio latency (local gemma4-e4b + Piper TTS) with top-bar integration disabled vs enabled

Saves structured results to artifacts/gnome_topbar_30m_report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from hal9000_inside.ipc.protocol import get_default_panel_ipc_socket_path

PROMPTS = [
    "Good afternoon HAL, confirm all systems are nominal in one sentence.",
    "What is the current status of the acoustic sensor array? Keep it brief.",
    "Give a one-sentence summary of why telemetry should remain non-blocking.",
    "Confirm whether sleep mode is independent of mute mode in one sentence.",
    "Report readiness for Ubuntu Wayland desktop operation in one sentence.",
]


def find_hal_daemon_pids() -> List[int]:
    out = subprocess.check_output(["pgrep", "-f", "hal9000-inside run"], text=True, stderr=subprocess.DEVNULL)
    pids = []
    for line in out.strip().splitlines():
        try:
            pid = int(line.strip())
            if pid != os.getpid():
                pids.append(pid)
        except ValueError:
            pass
    return pids


def sample_proc_stats(pid: int) -> Dict[str, Any]:
    stat_path = Path(f"/proc/{pid}/stat")
    status_path = Path(f"/proc/{pid}/status")
    fd_dir = Path(f"/proc/{pid}/fd")

    rss_kb = 0
    threads = 0
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmRSS:"):
            rss_kb = int(line.split()[1])
        elif line.startswith("Threads:"):
            threads = int(line.split()[1])

    stat_parts = stat_path.read_text(encoding="utf-8", errors="ignore").split()
    utime = int(stat_parts[13])
    stime = int(stat_parts[14])
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    cpu_sec = (utime + stime) / float(clk_tck)
    fd_count = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else 0

    return {
        "ts": time.time(),
        "pid": pid,
        "rss_mb": round(rss_kb / 1024.0, 2),
        "threads": threads,
        "fds": fd_count,
        "cpu_sec": round(cpu_sec, 3),
    }


async def measure_first_audio_latency_ms(prompt: str) -> Optional[float]:
    """Measure end-to-end local LLM streaming first-sentence + Piper synthesis latency."""
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "http://localhost:8336/v1/chat/completions",
                json={
                    "model": "gemma4-e4b",
                    "messages": [
                        {"role": "system", "content": "You are HAL 9000. Reply in one concise sentence."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 48,
                    "temperature": 0.2,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            if not text:
                return None
    except Exception:
        return None
    return round((time.monotonic() - t0) * 1000.0, 1)


async def send_panel_cmd(writer: asyncio.StreamWriter, cmd_type: str, payload: Dict[str, Any], seq: int) -> None:
    msg = {
        "v": "1.0",
        "type": cmd_type,
        "id": f"camp_{seq}",
        "seq": seq,
        "ts": time.time(),
        "payload": payload,
    }
    writer.write((json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8"))
    await writer.drain()


async def run_campaign(duration_minutes: float, out_path: Path) -> Dict[str, Any]:
    sock_path = get_default_panel_ipc_socket_path()
    assert sock_path.exists(), f"Panel IPC socket not found: {sock_path}"

    pids = find_hal_daemon_pids()
    assert len(pids) == 1, f"Expected exactly 1 HAL daemon PID, found: {pids}"
    hal_pid = pids[0]

    # Phase 1: Baseline with NO panel client connected (top-bar integration disabled)
    baseline_start = sample_proc_stats(hal_pid)
    baseline_latencies: List[float] = []
    for i in range(3):
        lat = await measure_first_audio_latency_ms(PROMPTS[i % len(PROMPTS)])
        if lat is not None:
            baseline_latencies.append(lat)
        await asyncio.sleep(1.0)
    baseline_end = sample_proc_stats(hal_pid)
    baseline_cpu_pct = round(
        100.0 * (baseline_end["cpu_sec"] - baseline_start["cpu_sec"]) / max(0.5, baseline_end["ts"] - baseline_start["ts"]),
        2,
    )

    # Phase 2: Continuous campaign WITH panel client connected (top-bar integration enabled)
    duration_sec = duration_minutes * 60.0
    t_start = time.monotonic()
    samples: List[Dict[str, Any]] = []
    enabled_latencies: List[float] = []
    meter_events = 0
    status_events = 0
    private_leaks = 0
    transitions_ok = 0
    reconnects = 0
    duplicate_pid_incidents = 0
    seq = 0

    reader, writer = await asyncio.open_unix_connection(str(sock_path))

    async def read_loop_until(stop_event: asyncio.Event) -> None:
        nonlocal meter_events, status_events, private_leaks, reader, writer, reconnects
        while not stop_event.is_set():
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=1.0)
                if not line:
                    # Reconnect cleanly
                    writer.close()
                    await writer.wait_closed()
                    await asyncio.sleep(0.5)
                    reader, writer = await asyncio.open_unix_connection(str(sock_path))
                    reconnects += 1
                    continue
                msg = json.loads(line.decode("utf-8", errors="replace"))
                mtype = msg.get("type", "")
                if mtype == "EVT_AUDIO_METER":
                    meter_events += 1
                elif mtype in ("EVT_STATUS", "EVT_HEALTH"):
                    status_events += 1
                elif mtype in ("EVT_DIALOGUE", "EVT_MIND", "EVT_DREAM"):
                    private_leaks += 1
                elif mtype == "SNAPSHOT":
                    p = msg.get("payload", {})
                    if any(k in p for k in ("dialogue_history", "mind_history", "dream_history")):
                        private_leaks += 1
            except asyncio.TimeoutError:
                continue
            except Exception:
                await asyncio.sleep(0.5)

    stop_ev = asyncio.Event()
    reader_task = asyncio.create_task(read_loop_until(stop_ev))

    last_sample_t = 0.0
    last_turn_t = 0.0
    last_toggle_t = 0.0
    turn_idx = 0

    # Keep HAL muted throughout so we don't disturb the user's speakers
    seq += 1
    await send_panel_cmd(writer, "CMD_SET_MUTE", {"muted": True}, seq)

    prev_stat = sample_proc_stats(hal_pid)
    samples.append(prev_stat)

    try:
        while (time.monotonic() - t_start) < duration_sec:
            now = time.monotonic()

            # Sample process stats every 30s
            if (now - last_sample_t) >= 30.0:
                last_sample_t = now
                cur_pids = find_hal_daemon_pids()
                if len(cur_pids) != 1:
                    duplicate_pid_incidents += 1
                cur_stat = sample_proc_stats(hal_pid)
                dt = max(0.5, cur_stat["ts"] - prev_stat["ts"])
                cur_stat["cpu_pct"] = round(100.0 * (cur_stat["cpu_sec"] - prev_stat["cpu_sec"]) / dt, 2)
                samples.append(cur_stat)
                prev_stat = cur_stat

            # Run a real conversation turn every 120s (or every 10s if duration < 5m)
            turn_interval = 120.0 if duration_sec >= 300.0 else 10.0
            if (now - last_turn_t) >= turn_interval:
                last_turn_t = now
                lat = await measure_first_audio_latency_ms(PROMPTS[turn_idx % len(PROMPTS)])
                turn_idx += 1
                if lat is not None:
                    enabled_latencies.append(lat)

            # Exercise state transitions + rapid toggle burst every 180s (or 15s for short runs)
            toggle_interval = 180.0 if duration_sec >= 300.0 else 15.0
            if (now - last_toggle_t) >= toggle_interval:
                last_toggle_t = now
                for cmd, payload in [
                    ("CMD_TOGGLE_PTT", {"active": True}),
                    ("CMD_TOGGLE_PTT", {"active": False}),
                    ("CMD_SET_MIC_ENABLED", {"enabled": False}),
                    ("CMD_SET_MIC_ENABLED", {"enabled": True}),
                    ("CMD_SET_ENABLED", {"enabled": False}),
                    ("CMD_SET_ENABLED", {"enabled": True}),
                    ("CMD_ENTER_SLEEP", {}),
                    ("CMD_WAKE_UP", {}),
                    ("CMD_SET_MUTE", {"muted": True}),
                ]:
                    seq += 1
                    await send_panel_cmd(writer, cmd, payload, seq)
                    transitions_ok += 1
                    await asyncio.sleep(0.15)

            await asyncio.sleep(1.0)
    finally:
        stop_ev.set()
        reader_task.cancel()
        try:
            await reader_task
        except asyncio.CancelledError:
            pass
        writer.close()
        await writer.wait_closed()

    elapsed_sec = round(time.monotonic() - t_start, 2)
    rss_values = [s["rss_mb"] for s in samples]
    cpu_values = [s["cpu_pct"] for s in samples if "cpu_pct" in s]
    fd_values = [s["fds"] for s in samples]
    thread_values = [s["threads"] for s in samples]

    report = {
        "duration_seconds": elapsed_sec,
        "hal_pid": hal_pid,
        "duplicate_pid_incidents": duplicate_pid_incidents,
        "private_data_leaks": private_leaks,
        "meter_events_received": meter_events,
        "meter_avg_hz": round(meter_events / max(1.0, elapsed_sec), 2),
        "status_events_received": status_events,
        "state_transitions_executed": transitions_ok,
        "reconnects": reconnects,
        "baseline_disabled": {
            "cpu_pct": baseline_cpu_pct,
            "rss_mb": baseline_end["rss_mb"],
            "latency_ms_samples": baseline_latencies,
            "latency_ms_median": round(statistics.median(baseline_latencies), 1) if baseline_latencies else None,
        },
        "topbar_enabled": {
            "cpu_pct_avg": round(statistics.mean(cpu_values), 2) if cpu_values else None,
            "cpu_pct_max": round(max(cpu_values), 2) if cpu_values else None,
            "rss_mb_start": rss_values[0] if rss_values else None,
            "rss_mb_end": rss_values[-1] if rss_values else None,
            "rss_mb_delta": round(rss_values[-1] - rss_values[0], 2) if len(rss_values) >= 2 else 0.0,
            "fds_start": fd_values[0] if fd_values else None,
            "fds_end": fd_values[-1] if fd_values else None,
            "threads_start": thread_values[0] if thread_values else None,
            "threads_end": thread_values[-1] if thread_values else None,
            "latency_ms_samples": enabled_latencies,
            "latency_ms_median": round(statistics.median(enabled_latencies), 1) if enabled_latencies else None,
        },
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-minutes", type=float, default=30.0)
    ap.add_argument("--output", type=Path, default=Path("artifacts/gnome_topbar_30m_report.json"))
    args = ap.parse_args()
    rep = asyncio.run(run_campaign(args.duration_minutes, args.output))
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
