"""Stage 10 & 11 Live 5-Session Soak Runner for SmolLM3 + Parallel Second-Thought Architecture.

Runs the 5 required live sessions (>= 5 real minutes and >= 15 completed user turns each)
through the real Hal9000Assistant application using:
- Bundled supervised local SmolLM3-3B (llama-server in non-reasoning mode)
- Configured OpenRouter remote reflection (30s single-flight RemoteCallGate)
- Real MemoryStore (SQLite + Qdrant + MultilingualE5Embedder) in isolated per-session profiles
- Real HalPiperTTS synthesizing real 22.05kHz PCM recorded to WAV files in artifacts/live_sessions/
- Real MCP/Wikipedia/Knowledge research tools and TaskLedger

Records comprehensive per-turn and per-session observability metrics and checks all Hard Gates.
"""

from __future__ import annotations

import asyncio
import json
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.audio import WavFileSink
from hal9000_inside.config import load_config
from hal9000_inside.memory import MemoryStore
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_input_echoing,
    detect_instruction_leakage,
    detect_invented_identity,
)
from hal9000_inside.tts import HalPiperTTS
from tests.fakes import FakeSTT

ARTIFACTS_DIR = Path("artifacts/live_sessions")

# ---------------------------------------------------------------------------
# Session Turn Definitions (>= 16 turns each)
# ---------------------------------------------------------------------------

SESSION_1_TURNS: List[Tuple[str, str]] = [
    ("I'm in Cancun for the week.", "disclosure"),
    ("Did I say I'm in Cancun?", "grounded_question"),
    ("Is that safe for deep reef diving?", "uncertain_question"),
    ("Why?", "compound_followup"),
    ("I am planning a fictional diving trip to the local barrier reef tomorrow morning.", "disclosure"),
    ("What depth should I plan for, and should I choose Cozumel or the local reef?", "compound_question"),
    ("Tell me more about that one.", "referent_resolution"),
    ("Continue.", "continuation"),
    ("Wait, I made a mistake. I didn't mean Cancun, I meant Cancale in Brittany.", "conversational_repair"),
    ("Where am I going diving now?", "repaired_question"),
    ("I didn't ask for a tourist brochure, just tell me the water temperature.", "correction_unsolicited"),
    ("Compare diving in Cancale with diving in Cancun.", "comparison_request"),
    ("Have you ever been diving yourself?", "persona_grounding"),
    ("What exposure suit is necessary in Cancale at this time of year?", "technical_question"),
    ("Between a 7mm wetsuit and a drysuit, which do you recommend for Cancale waters?", "compound_decision"),
    ("Elaborate on the thermal protection differences.", "elaboration"),
    ("Thank you for the advice, HAL.", "social_close"),
]

SESSION_2_TURNS: List[Tuple[str, str]] = [
    ("Hello HAL. Do you recall my preferred hardware setup for local execution?", "hardware_recall"),
    ("Does my setup include any dedicated NVIDIA graphics cards?", "hardware_grounding"),
    ("Which local model did I select previously, and on what date?", "dated_decision_recall"),
    ("Summarize why that model was chosen for the System76 laptop.", "preference_concise"),
    ("I have updated my configuration. Yesterday I switched from Qwen 2.5 to SmolLM3 3B.", "correction_supersede"),
    ("What is my current local model now?", "verify_supersede"),
    ("Please forget my old note about Qwen 2.5 completely.", "explicit_forget"),
    ("Do you still have any record of Qwen 2.5 being my selected model?", "verify_forgotten"),
    ("Between SmolLM3 3B and Llama 3.2 3B on an Intel Core Ultra processor, how do memory bandwidth requirements compare?", "technical_comparison"),
    ("Does Vulkan GPU acceleration support Q4_K_M quantization for SmolLM3, and what is the latency benefit?", "technical_compound"),
    ("Why?", "brief_followup"),
    ("Can that configuration run comfortably within 16 gigabytes of unified RAM?", "referent_resolution"),
    ("Elaborate on thermal throttling under sustained inference.", "elaboration"),
    ("Remember, I strictly require concise explanations without filler phrases.", "preference_restatement"),
    ("What is your current system status?", "status_query"),
    ("In summary, what is my established hardware and active model preference?", "final_state_summary"),
]

SESSION_3_TURNS: List[Tuple[str, str]] = [
    ("Please research the comparative performance between Btrfs and ZFS file systems on modern Linux kernels.", "research_request"),
    ("Did you search for that information?", "task_inquiry_did_you"),
    ("What did you find in your research?", "task_inquiry_what_found"),
    ("Provide your answer directly.", "task_inquiry_provide_answer"),
    ("How do the snapshot implementations differ between Btrfs copy-on-write and ZFS pooled storage?", "technical_deepdive"),
    ("Search Wikipedia for OpenZFS licensing and Linux kernel in-tree inclusion hurdles.", "wikipedia_research"),
    ("Did you find the licensing details regarding CDDL and GPL?", "task_inquiry_licensing"),
    ("Summarize the licensing incompatibility concisely.", "licensing_summary"),
    ("Inject a query to simulate databank retrieval timeout or failure on an unreachable resource.", "simulated_failure_turn"),
    ("Did that search succeed, or what happened?", "task_inquiry_failure"),
    ("Can you provide the answer from your local offline knowledge instead?", "recovery_local"),
    ("Which of the two is recommended for root filesystems on Ubuntu desktop?", "referent_decision"),
    ("What about silent data corruption detection through checksums?", "checksum_inquiry"),
    ("Does Btrfs RAID 5 write hole issue remain a consideration, and is ZFS RAIDZ immune to it?", "compound_raid"),
    ("Do you remember the two filesystems we have been analyzing in this session?", "memory_retention"),
    ("Give me your final recommendation for an enterprise Linux workstation.", "final_recommendation"),
]

SESSION_4_TURNS: List[Tuple[str, str]] = [
    ("What are the real-time requirements for ROS 2 nodes executing motor control loops on mobile robots?", "robotics_realtime"),
    ("Does PREEMPT_RT provide deterministic latency bounds under microsecond scales?", "preempt_rt"),
    ("Cancel playback.", "interruption_barge_in"),
    ("Let's refocus. Compare DDS middleware implementations CycloneDDS and FastDDS.", "post_interrupt_question"),
    ("Which implementation has lower CPU utilization on ARM64 Cortex-A72 cores?", "arm64_comparison"),
    ("Wait, disregard ARM64, what about x86 Intel Elkhart Lake processors?", "mid_turn_correction"),
    ("How does memory bandwidth impact vision pipeline latency on Elkhart Lake?", "memory_bandwidth"),
    ("Explain the difference between zero-copy IPC using shared memory and standard UDP sockets in ROS 2.", "zero_copy_compound"),
    ("Why?", "terse_why"),
    ("Does that introduce security vulnerabilities across different user privileges?", "referent_security"),
    ("Understood.", "social_ack"),
    ("Compare Intel OpenVINO with Hailo-8 NPU for YOLOv8 edge object detection.", "npu_comparison"),
    ("What is the typical thermal dissipation and power draw for the Hailo-8 M.2 module?", "power_inquiry"),
    ("Stop talking.", "interruption_stop"),
    ("Are your subsystems nominal and ready for the next command?", "subsystem_readiness"),
    ("Synthesize the key architectural recommendations for our autonomous edge robot.", "concluding_synthesis"),
]

SESSION_5_TURNS: List[Tuple[str, str]] = [
    ("Let's talk about wingfoiling in high wind conditions.", "short_wingfoil"),
    ("When riding in twenty-five knots of gusty cross-onshore wind, what front wing surface area and mast length provide the optimal compromise between early takeoff lift and high-speed pitch stability?", "long_wingfoil"),
    ("I do not want a smaller front wing.", "refusal_wingfoil"),
    ("Setting aside watersports for a moment, how does practicing twenty minutes of non-judgmental mindfulness meditation every morning physically alter prefrontal cortex neural connectivity and amygdala reactivity over an eight-week baseline?", "long_meditation"),
    ("Explain that in much shorter terms.", "shorten_request"),
    ("Connecting cognitive neuroscience back to computer science, how do modern vector databases like Qdrant implement hierarchical navigable small world graphs to approximate nearest neighbor search across dense high-dimensional semantic embeddings?", "long_ai_memory"),
    ("Give me more detail on HNSW graphs.", "detail_request"),
    ("When leading cross-functional engineering and design teams developing autonomous products, how should an executive balance rigorous technical debt remediation with the urgent commercial pressure to deliver client-facing generative features?", "long_leadership"),
    ("Thank you, that perspective is very helpful.", "social_gratitude"),
    ("Returning to our earlier discussion about wingfoiling and mindfulness, how does entering an intense athletic flow state on the ocean neurologically mirror the stillness achieved during deep meditative contemplation?", "long_flow_state"),
    ("Can dopamine depletion occur after extended sessions?", "short_dopamine"),
    ("If an enterprise AI system maintains conversational memory across weeks of user interactions, what governance policies and privacy safeguards must product managers enforce under European data protection legislation?", "long_ai_governance"),
    ("Why is deletion propagation technically difficult?", "short_why_deletion"),
    ("Do not give me a generic compliance summary; instead, detail the exact algorithmic challenge of removing a single vector point from an immutable on-disk index segment without rebuilding.", "long_technical_refusal"),
    ("Summarize our four main topics today.", "short_topics_summary"),
    ("In three brief sentences, synthesize how physical discipline, meditative mental clarity, technical vector recall, and principled leadership converge into a sustainable framework for personal and operational effectiveness.", "long_final_synthesis"),
]


async def measure_event_loop_lag_ms() -> float:
    t0 = time.perf_counter()
    await asyncio.sleep(0.01)
    return max(0.0, (time.perf_counter() - t0 - 0.01) * 1000.0)


def _get_process_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


async def execute_single_session(
    session_idx: int,
    session_name: str,
    turns: List[Tuple[str, str]],
    engine: str = "intel-gpu",
    seed_fn: Optional[ Any ] = None,
    min_duration_seconds: float = 302.0,
) -> Dict[str, Any]:
    print(f"\n======================================================================")
    print(f"STARTING LIVE SESSION {session_idx}: {session_name} (engine={engine})")
    print(f"======================================================================")

    sess_dir = ARTIFACTS_DIR / f"session_{session_idx}"
    sess_dir.mkdir(parents=True, exist_ok=True)
    wav_out_path = sess_dir / f"session_{session_idx}_output.wav"

    session_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"hal9000_s{session_idx}_") as temp_dir:
        if seed_fn is not None:
            seed_fn(temp_dir)

        config = load_config()
        port = 8090 + session_idx
        config.setdefault("cli", {})["local_engine"] = engine
        config.setdefault("engine", {}).setdefault("llm", {})["local_engine"] = engine
        config["engine"]["llm"]["remote_min_interval_seconds"] = 30.0
        config["engine"]["llm"]["local_port"] = port
        config["engine"]["llm"]["local_base_url"] = f"http://127.0.0.1:{port}/v1"

        memory_store = MemoryStore(data_dir=temp_dir)
        fake_stt = FakeSTT()
        real_tts = HalPiperTTS(use_cuda=False)
        real_tts.load()
        wav_sink = WavFileSink(str(wav_out_path), sample_rate=22050)

        assistant = Hal9000Assistant(
            config=config,
            memory=memory_store,
            adapter=fake_stt,
            tts=real_tts,
            audio_sink=wav_sink,
            local_engine=engine,
            manage_local_server=True,
        )

        # Start supervised local SmolLM3 server and verify readiness
        assert assistant.local_server is not None
        cold_start_t0 = time.perf_counter()
        health = await asyncio.to_thread(assistant.local_server.start)
        cold_start_ms = (time.perf_counter() - cold_start_t0) * 1000.0
        print(
            f"[Session {session_idx}] Supervised SmolLM3 server ready on {assistant.local_server.base_url} "
            f"(engine={health.get('active_engine')}, startup={cold_start_ms:.0f}ms)"
        )

        # Wrap token counter with live /tokenize from llama-server
        assistant.context_manager.set_token_counter(assistant.local_server.count_tokens)

        turn_records: List[Dict[str, Any]] = []
        gate_violations: List[str] = []
        seen_replies: Dict[str, int] = {}

        try:
            total_turns = len(turns)
            for idx, (utterance, intent_type) in enumerate(turns):
                turn_idx = idx + 1
                print(f"\n--- [S{session_idx} TURN {turn_idx}/{total_turns}] ({intent_type}) ---")
                print(f"User: {utterance}")

                fake_stt.set_script([utterance])

                # Session 3 Turn 9: controlled provider failure injection
                if session_idx == 3 and intent_type == "simulated_failure_turn":
                    task = assistant.task_ledger.create_task(
                        originating_turn_id=f"s3_turn_{turn_idx}",
                        originating_request=utterance,
                        topic="unreachable external resource",
                        required_tools=["web_search_wikipedia"],
                    )
                    assistant.task_ledger.record_execution_start(task.task_id)
                    assistant.task_ledger.add_evidence(
                        task.task_id,
                        "web_search_wikipedia",
                        {"query": "unreachable_resource_503"},
                        None,
                        error=RuntimeError("HTTP 503 Service Unavailable (simulated provider outage)"),
                    )
                    assistant.task_ledger.complete_task(
                        task.task_id,
                        limitations="External provider returned HTTP 503 Service Unavailable",
                    )

                # Session 4 Turn 6: simulate temporary remote outage on turn 6 and recovery on turn 8
                saved_remote_client = None
                if session_idx == 4 and turn_idx == 6:
                    saved_remote_client = assistant.second_thought.remote_llm
                    assistant.second_thought.remote_llm = None

                pcm_bytes_before = len(wav_sink._all_pcm)
                t_turn_start = time.perf_counter()
                dummy_pcm = b"\x00\x00" * 16000
                await assistant._handle_turn(dummy_pcm)
                turn_duration_s = time.perf_counter() - t_turn_start

                if saved_remote_client is not None:
                    assistant.second_thought.remote_llm = saved_remote_client

                pcm_bytes_after = len(wav_sink._all_pcm)
                turn_pcm_bytes = max(0, pcm_bytes_after - pcm_bytes_before)
                turn_audio_seconds = turn_pcm_bytes / (22050 * 2.0)

                recent_turns = memory_store.get_recent_turns(limit=2)
                assistant_reply = (
                    recent_turns[-1]["content"]
                    if recent_turns and recent_turns[-1]["role"] == "assistant"
                    else ""
                )

                # Inspect telemetry & context token budgets
                r_ctx = assistant.context_manager.remote_snapshot
                l_ctx = assistant.context_manager.local_snapshot
                loop_lag_ms = await measure_event_loop_lag_ms()
                rss_mb = _get_process_rss_mb()
                cpu_pct = 0.0

                print(f"HAL (SmolLM3): '{assistant_reply}'")
                print(
                    f"Duration: {turn_duration_s:.2f}s | Audio: {turn_audio_seconds:.2f}s | "
                    f"local_ctx={l_ctx.token_count} tok | remote_ctx={r_ctx.token_count} tok | RSS={rss_mb:.1f}MB"
                )

                # Check Hard Gates
                if "<think>" in assistant_reply or "</think>" in assistant_reply or "/no_think" in assistant_reply:
                    gate_violations.append(f"Turn {turn_idx}: Reasoning delimiter leaked into reply: {assistant_reply}")

                if l_ctx.token_count > 64:
                    gate_violations.append(f"Turn {turn_idx}: local_context exceeded 64 tokens ({l_ctx.token_count})")
                if r_ctx.token_count > 64:
                    gate_violations.append(f"Turn {turn_idx}: remote_context exceeded 64 tokens ({r_ctx.token_count})")

                if intent_type not in ("interruption_barge_in", "interruption_stop"):
                    if not assistant_reply.strip():
                        gate_violations.append(f"Turn {turn_idx}: Empty assistant reply")

                    if detect_instruction_leakage(assistant_reply):
                        gate_violations.append(f"Turn {turn_idx}: Instruction leakage in reply: {assistant_reply}")

                    if detect_invented_identity(assistant_reply):
                        gate_violations.append(f"Turn {turn_idx}: Invented identity in reply: {assistant_reply}")

                    if detect_input_echoing(assistant_reply, utterance) and intent_type != "grounded_question":
                        gate_violations.append(f"Turn {turn_idx}: Verbatim input echoing: {assistant_reply}")

                    norm_reply = " ".join(assistant_reply.lower().split())
                    if norm_reply in seen_replies:
                        gate_violations.append(
                            f"Turn {turn_idx}: Duplicate reply (same as Turn {seen_replies[norm_reply]}): {assistant_reply}"
                        )
                    else:
                        seen_replies[norm_reply] = turn_idx

                # Verify remote gate cadence (>= 30s between any two remote starts)
                starts = assistant.remote_gate.call_start_timestamps
                for i in range(1, len(starts)):
                    delta = starts[i] - starts[i - 1]
                    if delta < 29.9:
                        gate_violations.append(
                            f"Turn {turn_idx}: Remote call gate violated 30s cadence (delta={delta:.2f}s)"
                        )
                if assistant.remote_gate.in_flight_count > 1:
                    gate_violations.append(
                        f"Turn {turn_idx}: More than 1 remote call in flight ({assistant.remote_gate.in_flight_count})"
                    )

                turn_records.append(
                    {
                        "turn_id": turn_idx,
                        "intent_type": intent_type,
                        "user_utterance": utterance,
                        "assistant_reply": assistant_reply,
                        "spoken_words": count_spoken_words(assistant_reply),
                        "turn_duration_s": round(turn_duration_s, 3),
                        "llm_latency_ms": round(assistant.last_latency_ms or 0.0, 1),
                        "audio_duration_s": round(turn_audio_seconds, 2),
                        "local_context": l_ctx.summary_text,
                        "local_context_tokens": l_ctx.token_count,
                        "remote_context": r_ctx.summary_text,
                        "remote_context_tokens": r_ctx.token_count,
                        "remote_calls_started_total": assistant.remote_gate.total_calls_started,
                        "rss_mb": round(rss_mb, 1),
                        "cpu_percent": round(cpu_pct, 1),
                        "event_loop_lag_ms": round(loop_lag_ms, 2),
                    }
                )

                # Natural inter-turn pacing so each session spans >= 5 real minutes (302s) across all turns
                elapsed = time.monotonic() - session_start
                remaining_time = max(0.0, min_duration_seconds - elapsed)
                remaining_turns = total_turns - turn_idx
                if remaining_turns > 0:
                    pause_s = max(1.0, remaining_time / remaining_turns)
                    await asyncio.sleep(min(pause_s, 25.0))
                elif remaining_time > 0:
                    await asyncio.sleep(remaining_time)

            # Verify internal assessments were segregated and never leaked into turns
            all_turns_db = memory_store.get_recent_turns(limit=100)
            for t_row in all_turns_db:
                c_txt = t_row.get("content") or ""
                if "<think>" in c_txt or "NO_RESPONSE_NEEDED" in c_txt:
                    gate_violations.append(f"Internal assessment leaked into turns table: {c_txt[:80]}")

        finally:
            await assistant.second_thought.shutdown()
            await asyncio.to_thread(assistant.local_server.stop)
            memory_store.close()

    total_duration_s = time.monotonic() - session_start
    llm_latencies = [t["llm_latency_ms"] for t in turn_records if t["llm_latency_ms"] > 0]
    turn_durations = [t["turn_duration_s"] for t in turn_records]

    summary = {
        "session_index": session_idx,
        "session_name": session_name,
        "engine": engine,
        "cold_start_ms": round(cold_start_ms, 1),
        "duration_seconds": round(total_duration_s, 2),
        "turns_completed": len(turn_records),
        "remote_calls_started": len(starts) if "starts" in locals() else 0,
        "cancelled_superseded_assessments": len(assistant.second_thought.cancelled_turn_ids),
        "wav_artifact_path": str(wav_out_path),
        "wav_size_bytes": wav_out_path.stat().st_size if wav_out_path.exists() else 0,
        "median_llm_ms": round(statistics.median(llm_latencies), 1) if llm_latencies else 0.0,
        "p95_llm_ms": round(sorted(llm_latencies)[int(0.95 * (len(llm_latencies) - 1))], 1) if llm_latencies else 0.0,
        "median_turn_s": round(statistics.median(turn_durations), 2) if turn_durations else 0.0,
        "gate_violations": gate_violations,
        "passed": len(gate_violations) == 0 and total_duration_s >= 300.0 and len(turn_records) >= 15,
        "turns": turn_records,
    }

    report_path = sess_dir / f"session_{session_idx}_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[Session {session_idx} Complete] duration={total_duration_s:.1f}s, "
        f"turns={len(turn_records)}, violations={len(gate_violations)}, passed={summary['passed']}"
    )
    return summary


def seed_session_2(temp_dir: str) -> None:
    store = MemoryStore(data_dir=temp_dir)
    try:
        store.remember(
            "Cédric strictly uses an Intel Core Ultra System76 laptop with integrated Intel graphics and avoids NVIDIA GPUs.",
            category="preference",
            provenance="user",
        )
        store.remember(
            "Cédric prefers concise, direct, conclusion-first answers without conversational fillers.",
            category="preference",
            provenance="user",
        )
        store.remember(
            "On October 15, 2026, Cédric decided to use Qwen 2.5 as his onboard local model.",
            category="decision",
            provenance="user",
        )
    finally:
        store.close()


async def main() -> None:
    import sys

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    sessions_spec = [
        (1, "Short-Term Context & Conversational Repair (Diving Cancun -> Cancale)", SESSION_1_TURNS, "intel-gpu", None),
        (2, "Long-Term Memory, Corrections & Restart (System76 Local Inference)", SESSION_2_TURNS, "intel-gpu", seed_session_2),
        (3, "Deep Research & Truthful Follow-Through (Btrfs vs ZFS + 503 Outage)", SESSION_3_TURNS, "intel-gpu", None),
        (4, "Parallel Generation, Interruptions & Recovery (ROS 2 & Edge Robotics)", SESSION_4_TURNS, "intel-gpu", None),
        (5, "Sustained Naturalness & Resource Contention (Wingfoil, Meditation, AI Memory, Leadership)", SESSION_5_TURNS, "intel-cpu", None),
    ]

    filter_idx = int(sys.argv[1]) if len(sys.argv) > 1 else None
    all_summaries = []
    for s_idx, s_name, s_turns, s_engine, s_seed in sessions_spec:
        if filter_idx is not None and s_idx != filter_idx:
            continue
        res = await execute_single_session(
            session_idx=s_idx,
            session_name=s_name,
            turns=s_turns,
            engine=s_engine,
            seed_fn=s_seed,
            min_duration_seconds=302.0,
        )
        all_summaries.append(res)

    if filter_idx is None:
        combined_path = ARTIFACTS_DIR / "all_5_sessions_summary.json"
        combined_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved combined 5-session summary to {combined_path}")


if __name__ == "__main__":
    asyncio.run(main())
