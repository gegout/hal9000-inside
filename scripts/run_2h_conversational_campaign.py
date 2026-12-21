#!/usr/bin/env python3
"""External two-hour acoustic acceptance and calibration runner for HAL 9000 Inside v0.11.0.

Executes docs/HAL9000-agy-2h-v0.11.0.md against the actual installed production Snap
(`/snap/bin/hal9000-inside`) using an isolated synthetic test profile, physical speakers
(`pw-play` / `hal-say`) -> air -> physical microphone -> production VAD/STT/LLM/TTS,
and IPC observation (`EVT_STATUS`, `EVT_DIALOGUE`).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hal9000_inside.ipc.client import IpcClient
from hal9000_inside.ipc.protocol import MessageType

REPORT_ROOT = REPO_ROOT / "docs" / "reports" / "2h-conversational-campaign"
DEFAULT_AUDIO_DIR = Path.home() / ".cache" / "hal9000-2h-campaign" / "audio"
HAL_SNAP_BIN = "/snap/bin/hal9000-inside"
HAL_SAY_BIN = shutil.which("hal-say") or str(REPO_ROOT / "scripts" / "hal-say")

TOPICS: List[Dict[str, Any]] = [
    {
        "index": 1,
        "offset_s": 0,
        "name": "Canonical's business model",
        "direction": "Free distribution, enterprise subscriptions, support economics, buyer priorities, Red Hat and SUSE comparisons",
        "cues": [
            {"id": "t1_anchor_1", "fixed": True, "kind": "factual", "text": "HAL, what problem does Ubuntu Pro solve for an enterprise?"},
            {"id": "t1_orion_seed", "fixed": True, "kind": "memory_seed", "text": "Remember this synthetic scenario: Project Orion uses three availability zones, has a two million euro budget, and we prefer measurable comparisons."},
            {"id": "t1_orion_imm", "fixed": True, "kind": "memory_recall", "text": "What budget and availability zone count did I just give you for Project Orion?"},
            {"id": "t1_calc_1", "fixed": True, "kind": "math", "text": "Calculate the annual cost of 250 subscriptions at 500 euros each."},
            {"id": "t1_proc_seed", "fixed": True, "kind": "procedural", "text": "Whenever I ask you to compare platforms today, compare them by operational complexity, cost, and migration risk."},
            {"id": "t1_biz_1", "fixed": False, "kind": "comparative", "text": "How does Canonical's support subscription model differ from Red Hat Enterprise Linux?"},
            {"id": "t1_biz_2", "fixed": False, "kind": "causal", "text": "Why does keeping Ubuntu free to download help enterprise adoption?"},
            {"id": "t1_biz_3", "fixed": False, "kind": "short", "text": "And compared to SUSE?"},
            {"id": "t1_biz_4", "fixed": False, "kind": "critical", "text": "What is the biggest commercial risk of giving the base operating system away for free?"},
            {"id": "t1_biz_5", "fixed": False, "kind": "planning", "text": "How should an enterprise buyer evaluate total cost of ownership across five years?"},
        ],
    },
    {
        "index": 2,
        "offset_s": 900,
        "name": "Ubuntu Pro and lifecycle",
        "direction": "LTS, ESM, Livepatch, legacy applications, CIS, FIPS and vulnerability management",
        "cues": [
            {"id": "t2_orion_15m", "fixed": True, "kind": "memory_recall", "text": "Before we discuss Ubuntu Pro, what is the current budget and zone count for Project Orion?"},
            {"id": "t2_orion_corr1", "fixed": True, "kind": "memory_correct", "text": "Update Project Orion: the budget has increased to three million euros."},
            {"id": "t2_pro_1", "fixed": False, "kind": "factual", "text": "How long does Ubuntu Pro with Expanded Security Maintenance cover an LTS release?"},
            {"id": "t2_pro_2", "fixed": False, "kind": "diagnostic", "text": "If a kernel vulnerability is patched with Livepatch, when is a reboot still required?"},
            {"id": "t2_pro_3", "fixed": False, "kind": "short", "text": "Explain FIPS versus CIS briefly."},
            {"id": "t2_pro_4", "fixed": False, "kind": "causal", "text": "Why do regulated financial institutions care about ten-year security maintenance?"},
            {"id": "t2_pro_5", "fixed": False, "kind": "planning", "text": "What steps should an operations team take before enabling CIS hardening in production?"},
        ],
    },
    {
        "index": 3,
        "offset_s": 1800,
        "name": "Canonical Kubernetes",
        "direction": "Lifecycle, Cilium, container runtimes, migrations, OpenShift, Rancher and GPU workloads",
        "cues": [
            {"id": "t3_orion_30m", "fixed": True, "kind": "memory_recall", "text": "What is the current approved budget for Project Orion?"},
            {"id": "t3_orion_corr2", "fixed": True, "kind": "memory_correct", "text": "Another update for Project Orion: change the design from three availability zones to four availability zones."},
            {"id": "t3_k8s_1", "fixed": False, "kind": "comparative", "text": "Compare Canonical Kubernetes and OpenShift for a team migrating from legacy VMs."},
            {"id": "t3_k8s_2", "fixed": False, "kind": "factual", "text": "Why does Canonical Kubernetes use Cilium for networking?"},
            {"id": "t3_calc_2", "fixed": True, "kind": "math", "text": "If we consolidate from 800 servers down to 620 servers, how many servers did we remove and what percentage reduction is that?"},
            {"id": "t3_k8s_3", "fixed": False, "kind": "comparative", "text": "Compare Canonical Kubernetes and Rancher for multi-cluster GPU fleets."},
            {"id": "t3_k8s_4", "fixed": False, "kind": "short", "text": "What breaks most during upgrades?"},
        ],
    },
    {
        "index": 4,
        "offset_s": 2700,
        "name": "OpenStack, MicroCloud and VMware migration",
        "direction": "Sunbeam, LXD, Ceph, OVN, storage, high availability, disaster recovery and ownership costs",
        "cues": [
            {"id": "t4_orion_45m", "fixed": True, "kind": "memory_recall", "text": "How many availability zones and what budget does Project Orion currently use?"},
            {"id": "t4_os_1", "fixed": False, "kind": "comparative", "text": "Compare MicroCloud and OpenStack Sunbeam for a mid-sized VMware migration."},
            {"id": "t4_os_2", "fixed": False, "kind": "short", "text": "What role does Ceph play there?"},
            {"id": "t4_calc_3", "fixed": True, "kind": "math", "text": "Compute the total memory across 32 nodes with 256 gigabytes of RAM each."},
            {"id": "t4_os_3", "fixed": False, "kind": "diagnostic", "text": "How does OVN handle east-west traffic isolation in a multi-tenant OpenStack cluster?"},
            {"id": "t4_os_4", "fixed": False, "kind": "planning", "text": "What should be validated first before cutting over production workloads from VMware?"},
        ],
    },
    {
        "index": 5,
        "offset_s": 3600,
        "name": "AI infrastructure and inference",
        "direction": "Ubuntu, inference snaps, CPU/GPU constraints, quantisation, embeddings, Kubeflow, sovereign AI and open weights",
        "cues": [
            {"id": "t5_orion_60m", "fixed": True, "kind": "memory_recall", "text": "Confirm the current budget and availability zone count for our synthetic infrastructure project."},
            {"id": "t5_orion_forget", "fixed": True, "kind": "memory_forget", "text": "Delete the codename Project Orion from memory, but keep the budget and availability zone facts."},
            {"id": "t5_ai_1", "fixed": False, "kind": "factual", "text": "Why do inference snaps matter for deploying open-weight models on Ubuntu?"},
            {"id": "t5_ai_2", "fixed": False, "kind": "causal", "text": "How does four-bit quantisation affect latency and memory footprint on a laptop GPU?"},
            {"id": "t5_ai_3", "fixed": False, "kind": "comparative", "text": "Compare running local embeddings on CPU versus GPU for conversational memory."},
            {"id": "t5_ai_4", "fixed": False, "kind": "short", "text": "Why does sovereign AI favor open weights?"},
        ],
    },
    {
        "index": 6,
        "offset_s": 4500,
        "name": "Ubuntu Core, IoT and edge",
        "direction": "Immutability, snap confinement, updates, rollback, fleet operations, robotics, Yocto and industrial systems",
        "cues": [
            {"id": "t6_forget_probe", "fixed": True, "kind": "memory_forget_probe", "text": "What do you currently remember about our synthetic three million euro four-zone infrastructure project?"},
            {"id": "t6_core_1", "fixed": False, "kind": "comparative", "text": "Compare Ubuntu Core and Yocto for a robotics fleet."},
            {"id": "t6_core_2", "fixed": False, "kind": "short", "text": "How does transactional rollback protect edge devices?"},
            {"id": "t6_core_3", "fixed": False, "kind": "causal", "text": "Why is strict snap confinement critical on unattended industrial gateways?"},
            {"id": "t6_core_4", "fixed": False, "kind": "diagnostic", "text": "What happens if an over-the-air kernel update fails to boot on Ubuntu Core?"},
        ],
    },
    {
        "index": 7,
        "offset_s": 5400,
        "name": "Open source industry",
        "direction": "GPL, AGPL, Apache licensing, governance, commercial forks, hyperscalers, supply chains and digital sovereignty",
        "cues": [
            {"id": "t7_oss_1", "fixed": False, "kind": "comparative", "text": "How do AGPL and Apache 2.0 differ for cloud service providers?"},
            {"id": "t7_oss_2", "fixed": False, "kind": "critical", "text": "Why do commercial forks happen after a vendor switches to a source-available license?"},
            {"id": "t7_calc_4", "fixed": True, "kind": "math", "text": "What is the compound growth factor over five years at 12 percent annual growth, and what does one million euros become?"},
            {"id": "t7_oss_3", "fixed": False, "kind": "causal", "text": "How do software bills of materials improve open source supply chain security?"},
            {"id": "t7_oss_4", "fixed": False, "kind": "short", "text": "Does digital sovereignty require open source?"},
        ],
    },
    {
        "index": 8,
        "offset_s": 6300,
        "name": "Canonical strategy through 2032",
        "direction": "AI agents, GPU bottlenecks, distributed infrastructure, virtualisation, scenario analysis and synthesis of earlier discussions",
        "cues": [
            {"id": "t8_anchor_1", "fixed": True, "kind": "factual", "text": "HAL, what problem does Ubuntu Pro solve for an enterprise?"},
            {"id": "t8_orion_final", "fixed": True, "kind": "memory_forget_probe", "text": "Summarize the remaining facts you hold for our synthetic four-zone infrastructure project without inventing any codename."},
            {"id": "t8_strat_1", "fixed": False, "kind": "synthesis", "text": "Synthesize how Ubuntu Pro, Canonical Kubernetes, and Ubuntu Core position Canonical for distributed AI agents through 2032."},
            {"id": "t8_strat_2", "fixed": False, "kind": "short", "text": "What is the biggest execution risk?"},
            {"id": "t8_strat_3", "fixed": False, "kind": "counterfactual", "text": "If GPU supply bottlenecks ease by 2029, how should Canonical adapt its inference strategy?"},
        ],
    },
]

ADAPTIVE_FOLLOWUP_TEMPLATES: List[str] = [
    "Can you make that point more concrete with a measurable trade-off?",
    "What is the main operational risk with that approach?",
    "How would a conservative enterprise architect challenge that claim?",
    "Give me a concise two-step recommendation based on what you just said.",
    "How does that connect back to our earlier cost and complexity criteria?",
    "What evidence would change your conclusion on that?",
]

EXPECTED_CALCULATIONS: Dict[str, Dict[str, Any]] = {
    "t1_calc_1": {"expression": "250 * 500", "expected": 125000, "unit": "EUR"},
    "t3_calc_2": {"expression": "800 - 620; (180/800)*100", "expected_removed": 180, "expected_pct": 22.5},
    "t4_calc_3": {"expression": "32 * 256", "expected_gb": 8192, "expected_tb": 8.0},
    "t7_calc_4": {"expression": "1.12 ** 5", "expected_factor": round(1.12**5, 6), "expected_eur": round(1_000_000 * (1.12**5), 2)},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 2)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def run_preflight(expected_version: str = "0.11.0") -> Dict[str, Any]:
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).strip()

    snap_list = subprocess.run(["snap", "list", "hal9000-inside"], capture_output=True, text=True)
    installed_version = "not_installed"
    installed_rev = ""
    if snap_list.returncode == 0:
        lines = [ln for ln in snap_list.stdout.splitlines() if ln.strip()]
        if len(lines) >= 2:
            parts = lines[1].split()
            if len(parts) >= 3:
                installed_version = parts[1]
                installed_rev = parts[2]

    snap_artifact = REPO_ROOT / f"hal9000-inside_{expected_version}_amd64.snap"
    artifact_sha = sha256_file(snap_artifact) if snap_artifact.is_file() else None
    searx_active = subprocess.run(["systemctl", "--user", "is-active", "searxng.service"], capture_output=True, text=True).stdout.strip()
    disk = shutil.disk_usage(Path.home())

    blockers: List[str] = []
    if installed_version != expected_version:
        blockers.append(
            f"Installed Snap is {installed_version} (rev {installed_rev}), not required reference {expected_version}."
        )

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "kernel": platform.release(),
        "git_head": git_head,
        "git_status": git_status,
        "expected_version": expected_version,
        "installed_snap_version": installed_version,
        "installed_snap_rev": installed_rev,
        "candidate_snap_path": str(snap_artifact),
        "candidate_snap_sha256": artifact_sha,
        "tools": {
            "hal_say": HAL_SAY_BIN,
            "pw_play": shutil.which("pw-play"),
            "wpctl": shutil.which("wpctl"),
            "arecord": shutil.which("arecord"),
        },
        "searxng_service": searx_active,
        "free_disk_gb": round(disk.free / (1024**3), 2),
        "blockers": blockers,
        "ready_for_2h_campaign": len(blockers) == 0,
    }


def render_corpus_audio(audio_dir: Path) -> Dict[str, Any]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    fixed_cues = [cue for topic in TOPICS for cue in topic["cues"] if cue.get("fixed")]
    texts = [c["text"] for c in fixed_cues]
    render_subdir = audio_dir / "fixed_cues"
    if render_subdir.exists():
        shutil.rmtree(render_subdir)
    render_subdir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [HAL_SAY_BIN, "--render-dir", str(render_subdir)],
        input=json.dumps(texts),
        text=True,
        capture_output=True,
        check=True,
    )
    manifest: List[Dict[str, Any]] = []
    for idx, cue in enumerate(fixed_cues):
        wav = render_subdir / f"{idx:02}.wav"
        manifest.append(
            {
                "id": cue["id"],
                "kind": cue["kind"],
                "text": cue["text"],
                "wav_path": str(wav),
                "sha256": sha256_file(wav) if wav.is_file() else None,
            }
        )
    return {"rendered_count": len(manifest), "render_dir": str(render_subdir), "cues": manifest, "stderr": proc.stderr.strip()}


def _write_isolated_config(profile_dir: Path) -> Path:
    """Create an isolated config.toml inside SNAP_USER_COMMON matching production Gemma 4 E4B + Tavily/SearXNG."""
    data_dir = profile_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    snap_common = Path.home() / "snap" / "hal9000-inside" / "common"
    parakeet_dir = snap_common / "models" / "parakeet-tdt-0.6b-v3-int8"
    e5_dir = snap_common / "models" / "multilingual-e5-small" / "onnx"
    cfg_path = profile_dir / "config.toml"
    cfg_text = f"""[cli]
auto_mode = true
brain_view = "compact"
sleep_after_minutes = 15.0
remote_deadline_seconds = 8.0

[environment]
data_dir = "{data_dir}"

[files]
parakeet_model_dir = "{parakeet_dir}"

[engine.llm]
remote_base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
remote_model = "gemini-4-neon"
remote_fallback_model = "gemini-2.5-flash"
local_base_url = "http://localhost:8336/v1"
local_model = "gemma4-e4b"

[engine.web_search]
priority = ["tavily", "searxng", "gemini_grounding"]
default_max_results = 5
timeout_seconds = 6.0
tavily_enabled = true
searxng_enabled = true
searxng_url = "http://localhost:8080"
gemini_grounding_enabled = false
"""
    cfg_path.write_text(cfg_text, encoding="utf-8")
    return cfg_path


def _sample_proc_metrics(pid: int) -> Dict[str, Any]:
    rss_mb = 0.0
    threads = 0
    fds = 0
    cpu_pct = 0.0
    try:
        ps = subprocess.run(["ps", "-p", str(pid), "-o", "%cpu=,rss=,nlwp="], capture_output=True, text=True, timeout=2.0)
        if ps.returncode == 0 and ps.stdout.strip():
            parts = ps.stdout.strip().split()
            cpu_pct = float(parts[0])
            rss_mb = round(float(parts[1]) / 1024.0, 2)
            threads = int(parts[2])
    except Exception:
        pass
    try:
        fds = len(os.listdir(f"/proc/{pid}/fd"))
    except Exception:
        pass
    return {
        "ts": time.time(),
        "cpu_pct": cpu_pct,
        "rss_mb": rss_mb,
        "threads": threads,
        "fds": fds,
    }


async def run_acoustic_session(
    *,
    duration_s: float,
    output_dir: Path,
    audio_dir: Path,
    calibrate_only: bool = False,
) -> Dict[str, Any]:
    """Run an uninterrupted acoustic session against the installed v0.11.0 Snap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = Path.home() / "snap" / "hal9000-inside" / "common" / "hal9000-2h-campaign" / f"profile_{int(time.time())}"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = _write_isolated_config(profile_dir)

    # Load pre-rendered fixed WAV map if available
    fixed_wav_map: Dict[str, str] = {}
    manifest_path = REPORT_ROOT / "v0.11.0-preflight" / "audio-manifest.json"
    if manifest_path.is_file():
        try:
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            for c in mdata.get("cues", []):
                if c.get("id") and c.get("wav_path") and Path(c["wav_path"]).is_file():
                    fixed_wav_map[c["id"]] = c["wav_path"]
        except Exception:
            pass

    env = dict(os.environ)
    # Propagate TAVILY_API_KEY and GEMINI_API_KEY if present in ~/.bashrc
    from hal9000_inside.web_search.secrets import load_tavily_api_key
    tkey = load_tavily_api_key()
    if tkey:
        env["TAVILY_API_KEY"] = tkey

    hal_log_path = output_dir / "hal_snap.log"
    hal_log_f = hal_log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [HAL_SNAP_BIN, "--config", str(cfg_path), "run", "--sleep-after", "15.0"],
        env=env,
        stdout=hal_log_f,
        stderr=subprocess.STDOUT,
    )

    turns_records: List[Dict[str, Any]] = []
    resource_rows: List[Dict[str, Any]] = []
    dialogue_events: List[Dict[str, Any]] = []
    latest_state: Dict[str, Any] = {"state": "starting"}
    stop_sampler = asyncio.Event()

    async def _resource_sampler() -> None:
        while not stop_sampler.is_set():
            if proc.poll() is not None:
                break
            resource_rows.append(_sample_proc_metrics(proc.pid))
            try:
                await asyncio.wait_for(stop_sampler.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    sampler_task = asyncio.create_task(_resource_sampler())

    def _on_event(msg: Any) -> None:
        m_type = getattr(msg, "type", None)
        payload = getattr(msg, "payload", {}) or {}
        if m_type == MessageType.EVT_STATUS:
            latest_state["state"] = str(payload.get("state") or latest_state["state"]).lower()
        elif m_type == MessageType.EVT_DIALOGUE:
            dialogue_events.append({"ts": time.monotonic(), "payload": payload})

    # Wait for Snap IPC socket & readiness (/run/user/<uid>/snap.hal9000-inside/hal9000/hal9000.sock)
    snap_sock = Path(f"/run/user/{os.getuid()}/snap.hal9000-inside/hal9000/hal9000.sock")
    ipc = IpcClient(socket_path=snap_sock, on_event=_on_event)
    ipc.start()
    connected = False
    for _ in range(60):
        if proc.poll() is not None:
            break
        if ipc.is_connected:
            connected = True
            break
        await asyncio.sleep(0.5)

    if not connected:
        stop_sampler.set()
        await sampler_task
        ipc.stop()
        proc.terminate()
        hal_log_f.close()
        return {"status": "failed", "reason": "Could not connect to installed v0.11.0 Snap IPC socket"}

    # Allow audio loop to settle
    await asyncio.sleep(3.0)

    # Allow HAL's audio capture stream and VAD initial noise-floor calibration to settle
    time.sleep(1.5)
    start_mono = time.monotonic()
    turns_jsonl_path = output_dir / "turns.jsonl"
    turns_f = turns_jsonl_path.open("w", encoding="utf-8")

    try:
        if calibrate_only:
            cues_to_run = [
                (1, "Calibration", {"id": "cal_1", "fixed": True, "kind": "calibration", "text": "HAL, what problem does Ubuntu Pro solve for an enterprise?"}),
                (1, "Calibration", {"id": "cal_2", "fixed": False, "kind": "calibration", "text": "Calculate the annual cost of 250 subscriptions at 500 euros each."}),
            ]
        else:
            cues_to_run = []
            for topic in TOPICS:
                for cue in topic["cues"]:
                    cues_to_run.append((topic["index"], topic["name"], cue))

        cue_idx = 0
        adaptive_idx = 0
        while True:
            elapsed = time.monotonic() - start_mono
            if not calibrate_only and elapsed >= duration_s:
                break
            if calibrate_only and cue_idx >= len(cues_to_run):
                break
            if proc.poll() is not None:
                break

            # Select cue based on 15-minute topic schedule during full 2-hour campaign
            if calibrate_only:
                topic_idx, topic_name, cue = cues_to_run[cue_idx]
                cue_idx += 1
            else:
                active_topic_idx = min(len(TOPICS) - 1, int(elapsed // 900))
                topic = TOPICS[active_topic_idx]
                topic_idx = topic["index"]
                topic_name = topic["name"]
                # Find next unplayed scripted cue in this topic, else emit an adaptive follow-up
                played_ids = {r["cue_id"] for r in turns_records}
                next_scripted = next((c for c in topic["cues"] if c["id"] not in played_ids), None)
                if next_scripted is not None:
                    cue = next_scripted
                else:
                    adaptive_idx += 1
                    cue = {
                        "id": f"t{topic_idx}_adapt_{adaptive_idx}",
                        "fixed": False,
                        "kind": "adaptive_followup",
                        "text": ADAPTIVE_FOLLOWUP_TEMPLATES[adaptive_idx % len(ADAPTIVE_FOLLOWUP_TEMPLATES)],
                    }

            # Wait for listening readiness (never talk over HAL while speaking or thinking)
            wait_start = time.monotonic()
            while latest_state["state"] not in ("listening", "idle", "ready", "starting") and (time.monotonic() - wait_start) < 60.0:
                await asyncio.sleep(0.2)

            ev_before = len(dialogue_events)
            t_play_start = time.monotonic()
            wav_path = fixed_wav_map.get(cue["id"])
            if wav_path and Path(wav_path).is_file():
                await asyncio.to_thread(subprocess.run, ["pw-play", wav_path], check=True)
            else:
                await asyncio.to_thread(subprocess.run, [HAL_SAY_BIN, cue["text"]], check=True)
            t_speech_end = time.monotonic()

            # Wait for HAL assistant reply via EVT_DIALOGUE (timeout 30s)
            user_transcript = ""
            hal_reply = ""
            t_hal_reply = None
            deadline = t_speech_end + 30.0
            while time.monotonic() < deadline:
                for ev in dialogue_events[ev_before:]:
                    p = ev["payload"]
                    role = str(p.get("role") or p.get("speaker") or "").lower()
                    txt = str(p.get("text") or "").strip()
                    if role in ("user", "you") and txt and not user_transcript:
                        user_transcript = txt
                    elif role in ("assistant", "hal", "hal 9000") and txt:
                        hal_reply = txt
                        t_hal_reply = ev["ts"]
                        break
                if hal_reply:
                    break
                await asyncio.sleep(0.15)

            latency_ms = round((t_hal_reply - t_speech_end) * 1000.0, 2) if t_hal_reply else None
            rec = {
                "turn_num": len(turns_records) + 1,
                "elapsed_s": round(time.monotonic() - start_mono, 2),
                "topic_index": topic_idx,
                "topic_name": topic_name,
                "cue_id": cue["id"],
                "kind": cue["kind"],
                "fixed": bool(cue.get("fixed")),
                "cue_text": cue["text"],
                "user_transcript": user_transcript,
                "hal_reply": hal_reply,
                "speech_end_to_reply_ms": latency_ms,
                "missed": not bool(hal_reply),
            }
            turns_records.append(rec)
            turns_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            turns_f.flush()
            print(
                f"[{rec['elapsed_s']:7.1f}s] T{topic_idx} {cue['id']}: "
                f"STT={user_transcript[:50]!r} | HAL={hal_reply[:60]!r} | ms={latency_ms}",
                flush=True,
            )

            # Wait for HAL to completely finish speaking before pacing into the next turn
            if hal_reply:
                # Give EVT_STATE a brief moment to enter "speaking" if EVT_DIALOGUE arrived first
                speak_enter_deadline = time.monotonic() + 1.5
                while latest_state["state"] in ("listening", "idle", "ready") and time.monotonic() < speak_enter_deadline:
                    await asyncio.sleep(0.1)
                speak_done_deadline = time.monotonic() + 60.0
                while latest_state["state"] not in ("listening", "idle", "ready") and time.monotonic() < speak_done_deadline:
                    await asyncio.sleep(0.2)

            # Natural pacing cooldown past HAL's half-duplex cooldown (0.5s) before next cue
            await asyncio.sleep(2.5)
    finally:
        turns_f.close()
        stop_sampler.set()
        await sampler_task
        ipc.stop()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        hal_log_f.close()

    # Write CSVs and summary
    with (output_dir / "resource-monitoring.csv").open("w", newline="", encoding="utf-8") as rf:
        writer = csv.DictWriter(rf, fieldnames=["ts", "cpu_pct", "rss_mb", "threads", "fds"])
        writer.writeheader()
        writer.writerows(resource_rows)

    with (output_dir / "latency-metrics.csv").open("w", newline="", encoding="utf-8") as lf:
        writer = csv.DictWriter(lf, fieldnames=["turn_num", "elapsed_s", "topic_index", "cue_id", "kind", "speech_end_to_reply_ms", "missed"])
        writer.writeheader()
        for r in turns_records:
            writer.writerow({k: r[k] for k in ["turn_num", "elapsed_s", "topic_index", "cue_id", "kind", "speech_end_to_reply_ms", "missed"]})

    latencies = [r["speech_end_to_reply_ms"] for r in turns_records if r["speech_end_to_reply_ms"] is not None]
    missed = sum(1 for r in turns_records if r["missed"])
    summary = {
        "status": "completed",
        "elapsed_s": round(time.monotonic() - start_mono, 2),
        "total_turns": len(turns_records),
        "missed_turns": missed,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "peak_rss_mb": max((r["rss_mb"] for r in resource_rows), default=0.0),
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="HAL 9000 v0.11.0 2-hour acoustic acceptance campaign runner")
    parser.add_argument("--mode", choices=["preflight", "render-corpus", "calibrate", "full"], default="preflight")
    parser.add_argument("--expected-version", default="0.11.0")
    parser.add_argument("--duration-seconds", type=float, default=7200.0)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir = args.output_dir or (REPORT_ROOT / f"v{args.expected_version}-{args.mode}-{ts_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "preflight":
        report = run_preflight(expected_version=args.expected_version)
        (out_dir / "campaign-config.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ready_for_2h_campaign"] else 2

    if args.mode == "render-corpus":
        rendered = render_corpus_audio(args.audio_dir)
        (out_dir / "audio-manifest.json").write_text(json.dumps(rendered, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"rendered_count": rendered["rendered_count"], "render_dir": rendered["render_dir"]}, indent=2))
        return 0

    pre = run_preflight(expected_version=args.expected_version)
    if not pre["ready_for_2h_campaign"]:
        print("BLOCKED:", "; ".join(pre["blockers"]), file=sys.stderr)
        return 2

    (out_dir / "campaign-config.json").write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    (out_dir / "conversation-corpus.json").write_text(
        json.dumps({"topics": TOPICS, "expected_calculations": EXPECTED_CALCULATIONS}, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = asyncio.run(
        run_acoustic_session(
            duration_s=args.duration_seconds,
            output_dir=out_dir,
            audio_dir=args.audio_dir,
            calibrate_only=(args.mode == "calibrate"),
        )
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
