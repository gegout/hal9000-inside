import asyncio
import os
import sys
import json
import time
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

# Prevent audio hardware contention & configure test runtime
os.environ["HAL9000_DISABLE_AUDIO"] = "1"
os.environ["OPENROUTER_TIMEOUT"] = "35"

import campaigns.session_bank as sb
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.cognition.sleep import SleepManager, SleepBudget
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

MONITORED_FILLERS = [
    "affirmative",
    "one moment",
    "let me search",
    "i would be pleased",
    "is there anything else",
    "certainly",
    "as an ai",
    "i am hal",
    "dave",
]

SESSION_TOPICS = {
    1: "Ubuntu, Linux troubleshooting, Intel GPU inference and local AI",
    2: "Wingfoil: technique, light-wind sessions, equipment and progression",
    3: "Meditation, attention, consciousness and scientific evidence",
    4: "Open-source robotics, ROS and edge AI architectures",
    5: "Family travel, scuba diving and practical holiday planning",
    6: "Canonical product strategy, sovereignty and enterprise value propositions",
    7: "OpenStack, Ceph, OVN, K8s, Kubeflow and resilient multi-site infrastructure",
    8: "AI agents: memory, curiosity, reflection and evidence-based learning",
    9: "Product leadership, mentoring, hiring and constructive feedback",
    10: "Mathematics, physics and water dynamics, connecting theory to water sports",
}

# 10 user interactions (< 20 words each) for Phase 1
SESSION_TALK_PHASE1 = {
    1: [
        "Let's troubleshoot Ubuntu 24.04 audio and AI acceleration.",
        "My system has an integrated Intel Arc GPU alongside CPU.",
        "Check how Linux handles Level Zero drivers for Intel GPUs.",
        "What does /dev/dri/renderD128 provide for userspace inference?",
        "Does standard user group need video or render permissions?",
        "I noticed ALSA reports device or resource busy intermittently.",
        "Why would pipewire and pulseaudio conflict over the sound card?",
        "How can I trace which process holds the audio device?",
        "Can fuser or lsof identify the audio conflict?",
        "Explain how OpenVINO leverages Level Zero on Linux.",
    ],
    2: [
        "Let's discuss wingfoil technique and progression.",
        "What wing size works best for 12 knots of wind?",
        "How does front wing surface area affect early takeoff?",
        "Explain pumping technique to get on foil quickly.",
        "Should foot placement be centered over the mast?",
        "How do I prevent breaching the foil during gusts?",
        "What causes sudden nose-dives when accelerating on foil?",
        "Compare carbon masts with aluminum masts for rigidity.",
        "What safety leash setup is recommended for choppy open water?",
        "How do I initiate a smooth toe-side foil jibe?",
    ],
    3: [
        "Let's explore meditation and scientific evidence for attention control.",
        "What happens in the default mode network during mindfulness?",
        "Does regular meditation increase cortical thickness in the brain?",
        "How does focused attention meditation differ from open monitoring?",
        "Can breath regulation influence vagal nerve tone and heart rate?",
        "What neuroimaging evidence links mindfulness with reduced amygdala reactivity?",
        "How do experienced meditators sustain attention during cognitive tasks?",
        "Is there evidence connecting meditation with improved immune biomarkers?",
        "What role does meta-awareness play in emotional regulation?",
        "How long daily should one practice for measurable cognitive changes?",
    ],
    4: [
        "Let's design an open-source ROS 2 edge robotics architecture.",
        "Why choose ROS 2 over ROS 1 for embedded autonomy?",
        "How does DDS middleware handle message delivery under packet loss?",
        "Can we run micro-ROS directly on microcontroller nodes?",
        "What sensor fusion pipeline works best for visual-inertial odometry?",
        "How do we optimize camera inference latency on edge hardware?",
        "Explain zero-copy transport mechanisms in ROS 2 node communications.",
        "How can we isolate safety-critical motor control from navigation loops?",
        "What RTOS kernel patches ensure deterministic robot control cycles?",
        "How do lifecycle nodes improve system startup and recovery?",
    ],
    5: [
        "Let's plan a family holiday combining scuba diving and relaxation.",
        "Which destinations offer calm waters suitable for junior divers?",
        "What safety protocols should guide family diving excursions?",
        "Can beginners dive comfortably in shallow Caribbean reefs?",
        "How do we balance dive boat trips with family activities?",
        "What gear should we pack versus rent on location?",
        "How many hours after diving must we wait before flying?",
        "What travel insurance covers hyperbaric chamber treatments?",
        "Can you suggest family-friendly marine conservation excursions?",
        "What are the top three safety rules for family dive trips?",
    ],
    6: [
        "Let's examine Canonical's enterprise product strategy and value proposition.",
        "What is Ubuntu Pro's core security value proposition for enterprises?",
        "How does Landscape streamline fleet management across hybrid cloud deployments?",
        "Why is digital sovereignty crucial for European public sector deployments?",
        "How does Charmed Kubernetes automate complex Day-2 operational maintenance?",
        "What security advantages do strictly confined Snaps provide for servers?",
        "How does Ubuntu Core maintain reliability through atomic transactional rollbacks?",
        "Can Real-Time Ubuntu satisfy low-latency telecommunications and edge requirements?",
        "How does Canonical's per-node pricing model compare with per-socket alternatives?",
        "What role does open-source AI support play in Canonical's roadmap?",
    ],
    7: [
        "Let's design a resilient multi-site cloud architecture with OpenStack.",
        "How does Ceph storage maintain data consistency across distributed failure domains?",
        "Explain CRUSH map deterministic data placement across multiple server racks.",
        "How does OVN provide distributed virtual routing without network bottlenecks?",
        "What consensus mechanism prevents split-brain scenarios in Ceph clusters?",
        "How should availability zones be partitioned across separate physical sites?",
        "Can Kubeflow on Kubernetes leverage Ceph block storage reliably?",
        "What monitoring metrics indicate degraded Ceph cluster health early?",
        "How does BGP EVPN facilitate inter-site network federation?",
        "Summarize the disaster recovery failover plan for this multi-site cloud.",
    ],
    8: [
        "Let's discuss memory and curiosity architectures in AI agents.",
        "What is the key difference between episodic and semantic memory?",
        "How can vector database retrieval drift be prevented over time?",
        "Why is memory decay and salience scoring necessary for long sessions?",
        "How does an agent balance autonomous curiosity with task focus?",
        "What is introspective reflection during simulated agent sleep cycles?",
        "How do self-generated questions prevent epistemic stagnancy in agents?",
        "What mechanism consolidates episodic experiences into persistent semantic facts?",
        "Can memory clustering identify conflicting beliefs in an agent's knowledge?",
        "Summarize the ideal cognitive loop for continuous agentic learning.",
    ],
    9: [
        "Let's discuss engineering leadership, mentoring, and constructive feedback.",
        "How do leaders balance architectural technical debt against business roadmap velocity?",
        "What defines an effective and psychologically safe product discovery culture?",
        "Explain how radical candor improves peer feedback during code reviews.",
        "What rubric best evaluates engineering candidates without artificial leetcode puzzles?",
        "How can engineering managers mentor junior developers into autonomous technical leaders?",
        "What metrics accurately reflect team delivery health without incentivizing bad habits?",
        "How should leaders manage conflicting architectural opinions within senior engineering teams?",
        "What strategy best addresses underperformance with empathy and clear expectations?",
        "Summarize three key principles for high-trust engineering leadership.",
    ],
    10: [
        "Let's analyze fluid dynamics, mathematical modeling, and water sports physics.",
        "How do Navier-Stokes equations describe lift and drag on hydrofoils?",
        "Explain how Bernoulli pressure differentials relate to downward momentum conservation.",
        "What is the circulation theory of lift in hydrofoil dynamics?",
        "How does the Kutta condition determine circulation at the trailing edge?",
        "What triggers cavitation and ventilation on high-speed marine foils?",
        "How does water aspect ratio influence induced drag and glide efficiency?",
        "Explain boundary layer laminar-turbulent transition on underwater foil sections.",
        "Why does foil profile camber alter pitch stability at varying speeds?",
        "Connect these hydrodynamic principles to practical light-wind wingfoil takeoff.",
    ],
}

# Follow-up turns for Phase 3 (1 minute talk, < 20 words each) questioning HAL on sleep/dreams and consolidation
SESSION_TALK_PHASE3 = {
    1: [
        "HAL, you just woke up. What did you dream about?",
        "Did you consolidate our discussion on Intel GPU Level Zero?",
        "What is your conclusion on Level Zero memory management?",
        "Did you discover any new insights during your sleep?",
    ],
    2: [
        "HAL, wake up. What was the theme of your dream?",
        "How did your sleep cycle synthesize wingfoil hydrodynamics?",
        "What is your consolidated recommendation for light wind takeoffs?",
        "Are your cognitive memory pathways fully synchronized now?",
    ],
    3: [
        "HAL, you are awake. Share your dream summary with me.",
        "Did your memory consolidation connect meditation with neural plasticity?",
        "What key insight did you store in your cognitive notes?",
        "Are your attention control loops operating at nominal performance?",
    ],
    4: [
        "HAL, report your status after sleep. What did you dream?",
        "Did you consolidate the ROS 2 edge robotics concepts?",
        "What architecture pattern did you verify during memory consolidation?",
        "Confirm all systems and cognitive threads are ready.",
    ],
    5: [
        "HAL, good morning. What did you dream about while resting?",
        "How did you organize our family scuba diving plan?",
        "What is your consolidated safety advice for diving holidays?",
        "Is your memory store refreshed and ready for further tasks?",
    ],
    6: [
        "HAL, wake up. What topics appeared in your dream?",
        "Did you consolidate Canonical's European digital sovereignty strategy?",
        "What is your verdict on enterprise Ubuntu Pro value?",
        "Are all cognitive records updated in your knowledge base?",
    ],
    7: [
        "HAL, report from sleep. What did you dream about?",
        "Did your consolidation resolve the Ceph multi-site consensus challenge?",
        "What is your final recommendation for disaster recovery resilience?",
        "Confirm that storage telemetry models are calibrated.",
    ],
    8: [
        "HAL, awake now. What did you dream during your sleep?",
        "How did your cognitive reflection evaluate episodic memory consolidation?",
        "What new curiosity hypothesis did you formulate during rest?",
        "Are your reflection and self-model parameters fully tuned?",
    ],
    9: [
        "HAL, report your post-sleep thoughts. What was your dream?",
        "Did you consolidate our engineering leadership and feedback principles?",
        "What is your core takeaway on fostering high-trust teams?",
        "Are your conversational guidance parameters operating cleanly?",
    ],
    10: [
        "HAL, you are awake. What did you dream about?",
        "How did you connect Navier-Stokes equations with foil performance?",
        "What hydrodynamic conclusion did you consolidate during sleep?",
        "Confirm that your physical simulation models are aligned.",
    ],
}

async def run_mixed_session(session_num: int):
    print(f"\n{'='*70}")
    print(f"STARTING 6-MINUTE MIXED SESSION {session_num}/10")
    print(f"Topic: {SESSION_TOPICS[session_num]}")
    print(f"{'='*70}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("campaigns/transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"session_mixed_{session_num}_{timestamp}.json"

    with tempfile.TemporaryDirectory() as tmp_data_dir:
        print(f"[Init] Isolated test data directory: {tmp_data_dir}")
        os.environ["HAL9000_DATA_DIR"] = tmp_data_dir

        config = load_config()
        if "environment" in config:
            config["environment"]["data_dir"] = tmp_data_dir

        isolated_memory = MemoryStore(data_dir=tmp_data_dir)
        assistant = Hal9000Assistant(
            config=config,
            memory=isolated_memory,
            remote_deadline_seconds=35.0,
        )
        fake_stt = FakeSTT()
        fake_tts = FakeTTS()
        assistant.adapter = fake_stt
        assistant.tts = fake_tts

        session_records = []
        filler_counts = {f: 0 for f in MONITORED_FILLERS}
        latencies = []
        dreams_logged = []

        try:
            await assistant.initialize()
            print("HAL9000 Assistant initialized.")

            # =================================================================
            # PHASE 1: 2 MINUTES TALKING (10 Interactions of < 20 words)
            # =================================================================
            phase1_start = time.perf_counter()
            print(f"\n--- [PHASE 1] TALKING MODE (Target: ~2 minutes, 10 turns < 20 words) ---")
            turns_p1 = SESSION_TALK_PHASE1[session_num]
            assert len(turns_p1) == 10, f"Session {session_num} Phase 1 must have 10 turns"

            for idx, user_input in enumerate(turns_p1):
                t_turn_start = time.perf_counter()
                turn_words = len(user_input.split())
                assert turn_words < 20, f"Turn '{user_input}' has {turn_words} words (must be < 20)"
                print(f"[P1 Turn {idx+1:02d}/10] ({turn_words}w) USER: {user_input}")

                fake_stt.set_script([user_input])
                fake_tts.synthesized_texts.clear()

                await assistant._handle_turn(b"\x00" * 3200)

                turn_duration = time.perf_counter() - t_turn_start
                latencies.append(turn_duration)

                recent = assistant.memory.get_recent_turns(limit=2)
                assistant_response = ""
                for r in reversed(recent):
                    if r.get("role") == "assistant":
                        assistant_response = r.get("content", "")
                        break
                if not assistant_response and fake_tts.synthesized_texts:
                    assistant_response = " ".join(fake_tts.synthesized_texts)

                # Check fillers
                resp_lower = assistant_response.lower()
                detected_fillers = [f for f in MONITORED_FILLERS if f in resp_lower]
                for f in detected_fillers:
                    filler_counts[f] += 1

                print(f"    HAL ({turn_duration:.2f}s): {assistant_response[:120]}..." if len(assistant_response) > 120 else f"    HAL ({turn_duration:.2f}s): {assistant_response}")
                if detected_fillers:
                    print(f"    [WARN] Detected fillers: {detected_fillers}")

                session_records.append({
                    "phase": 1,
                    "turn": idx + 1,
                    "user": user_input,
                    "assistant": assistant_response,
                    "latency": turn_duration,
                    "fillers": detected_fillers,
                })

            phase1_duration = time.perf_counter() - phase1_start
            print(f"Phase 1 complete in {phase1_duration:.1f}s.")

            # =================================================================
            # PHASE 2: 3 MINUTES SLEEPING MODE (1 dream per minute)
            # =================================================================
            phase2_start = time.perf_counter()
            print(f"\n--- [PHASE 2] SLEEPING MODE (Target: 3 minutes, 1 dream/min) ---")
            
            # Configure sleep budget for exactly 3.0 minutes
            sleep_budget = SleepBudget(
                max_minutes=3.0,
                max_web_fetches=5,
                max_tokens=4000,
            )
            assistant.sleep_manager.budget = sleep_budget

            def sleep_ui_callback(c_done, c_total, notes_add, is_on, sec_left, dream=None):
                if dream and dream not in dreams_logged:
                    dreams_logged.append(dream)
                    print(f"  [HAL Dream Event #{len(dreams_logged)}]: \"{dream}\" (remaining: {sec_left:.0f}s)")

            # Run sleep cycle
            sleep_summary = await assistant.sleep_manager.run_sleep_cycle(ui_callback=sleep_ui_callback)

            phase2_duration = time.perf_counter() - phase2_start
            print(f"Phase 2 complete in {phase2_duration:.1f}s.")
            print(f"Sleep summary: {sleep_summary.format_one_liner()}")
            print(f"Dreams generated: {len(dreams_logged)} dreams -> {dreams_logged}")
            print(f"Dream summary text: \"{sleep_summary.dream_summary}\"")

            # Check that dream summary is not truncated (no ellipses at end, substantive content)
            assert sleep_summary.dream_summary is not None, "Dream summary must not be None"
            assert not sleep_summary.dream_summary.endswith("..."), "Dream summary was truncated with '...'"
            assert len(sleep_summary.dream_summary) > 5, "Dream summary is too short"

            # =================================================================
            # PHASE 3: 1 MINUTE TALKING MODE WITH HAL9000
            # =================================================================
            phase3_start = time.perf_counter()
            print(f"\n--- [PHASE 3] TALKING MODE (Target: ~1 minute, follow-ups on sleep & dreams) ---")
            turns_p3 = SESSION_TALK_PHASE3[session_num]

            for idx, user_input in enumerate(turns_p3):
                t_turn_start = time.perf_counter()
                turn_words = len(user_input.split())
                assert turn_words < 20, f"Turn '{user_input}' has {turn_words} words (must be < 20)"
                print(f"[P3 Turn {idx+1:02d}/{len(turns_p3)}] ({turn_words}w) USER: {user_input}")

                fake_stt.set_script([user_input])
                fake_tts.synthesized_texts.clear()

                await assistant._handle_turn(b"\x00" * 3200)

                turn_duration = time.perf_counter() - t_turn_start
                latencies.append(turn_duration)

                recent = assistant.memory.get_recent_turns(limit=2)
                assistant_response = ""
                for r in reversed(recent):
                    if r.get("role") == "assistant":
                        assistant_response = r.get("content", "")
                        break
                if not assistant_response and fake_tts.synthesized_texts:
                    assistant_response = " ".join(fake_tts.synthesized_texts)

                resp_lower = assistant_response.lower()
                detected_fillers = [f for f in MONITORED_FILLERS if f in resp_lower]
                for f in detected_fillers:
                    filler_counts[f] += 1

                print(f"    HAL ({turn_duration:.2f}s): {assistant_response[:120]}..." if len(assistant_response) > 120 else f"    HAL ({turn_duration:.2f}s): {assistant_response}")
                if detected_fillers:
                    print(f"    [WARN] Detected fillers: {detected_fillers}")

                session_records.append({
                    "phase": 3,
                    "turn": idx + 1,
                    "user": user_input,
                    "assistant": assistant_response,
                    "latency": turn_duration,
                    "fillers": detected_fillers,
                })

            phase3_duration = time.perf_counter() - phase3_start
            total_duration = phase1_duration + phase2_duration + phase3_duration

            print(f"\n{'='*70}")
            print(f"SESSION {session_num} COMPLETED IN {total_duration/60:.2f} MINUTES")
            print(f"Phase 1 (Talk): {phase1_duration:.1f}s | Phase 2 (Sleep): {phase2_duration:.1f}s | Phase 3 (Talk): {phase3_duration:.1f}s")
            print(f"Median Turn Latency: {sorted(latencies)[len(latencies)//2]:.2f}s")
            print(f"Total Fillers: {sum(filler_counts.values())} -> {filler_counts}")
            print(f"Sleep Dreams: {len(dreams_logged)} | Notes Added: {sleep_summary.notes_written}")
            print(f"Final Dream Summary: \"{sleep_summary.dream_summary}\"")
            print(f"{'='*70}\n")

            # Save full session transcript and metrics
            result_data = {
                "session_num": session_num,
                "topic": SESSION_TOPICS[session_num],
                "timestamp": timestamp,
                "total_duration_sec": total_duration,
                "phase_durations": {
                    "phase1_sec": phase1_duration,
                    "phase2_sec": phase2_duration,
                    "phase3_sec": phase3_duration,
                },
                "median_latency_sec": sorted(latencies)[len(latencies)//2],
                "filler_counts": filler_counts,
                "sleep_metrics": {
                    "minutes_slept": sleep_summary.duration_seconds / 60.0,
                    "notes_added": sleep_summary.notes_written,
                    "jobs_run": sleep_summary.jobs_run,
                    "dreams_count": len(dreams_logged),
                    "dreams": dreams_logged,
                    "dream_summary": sleep_summary.dream_summary,
                },
                "records": session_records,
            }

            with open(out_file, "w") as f:
                json.dump(result_data, f, indent=2)
            print(f"Saved session transcript to: {out_file}")

        finally:
            await assistant.shutdown()

    return result_data

if __name__ == "__main__":
    session_to_run = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    asyncio.run(run_mixed_session(session_to_run))
    sys.exit(0)
