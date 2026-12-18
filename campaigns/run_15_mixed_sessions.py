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

import campaigns.scenario_builder_15 as sb15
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

async def run_mixed_session(session_num: int):
    if session_num not in sb15.TOPICS:
        raise ValueError(f"Invalid session number {session_num}. Must be 1..15.")

    topic = sb15.TOPICS[session_num]
    print(f"\n{'='*70}")
    print(f"EXECUTING 30-MINUTE CAMPAIGN SESSION {session_num:02d}/15: {topic.upper()}")
    print("Structure: 10m Talking (50 turns < 10w) -> 15m Sleep (1 dream/min) -> 5m Talking (20 turns > 15w)")
    print(f"{'='*70}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("campaigns/transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"session_15_mixed_{session_num}_{timestamp}.json"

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
            # PHASE 1: 10 MINUTES TALKING (50 Interactions of < 10 words)
            # =================================================================
            phase1_target_seconds = 600.0 # 10 minutes
            phase1_start = time.perf_counter()
            print(f"\n--- [PHASE 1] TALKING MODE (Target: 10 minutes, 50 turns < 10 words) ---")
            turns_p1 = sb15.generate_phase1(session_num)
            assert len(turns_p1) == 50, f"Session {session_num} Phase 1 must have 50 turns"

            for idx, user_input in enumerate(turns_p1):
                t_turn_start = time.perf_counter()
                turn_words = len(user_input.split())
                assert turn_words < 10, f"Turn '{user_input}' has {turn_words} words (must be < 10)"
                print(f"[P1 Turn {idx+1:02d}/50] ({turn_words}w) USER: {user_input}")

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

                # Even pacing across 10 minutes
                elapsed_so_far = time.perf_counter() - phase1_start
                rem_turns = len(turns_p1) - (idx + 1)
                if rem_turns > 0 and elapsed_so_far < phase1_target_seconds:
                    target_interval = (phase1_target_seconds - elapsed_so_far) / rem_turns
                    pace_sleep = max(0.0, min(target_interval, 12.0))
                    if pace_sleep > 0.05:
                        await asyncio.sleep(pace_sleep)

            phase1_duration = time.perf_counter() - phase1_start
            print(f"Phase 1 complete in {phase1_duration:.1f}s ({phase1_duration/60:.2f} minutes).")

            # =================================================================
            # PHASE 2: 15 MINUTES SLEEPING MODE (1 dream per minute)
            # =================================================================
            phase2_start = time.perf_counter()
            print(f"\n--- [PHASE 2] SLEEPING MODE (Target: 15 minutes, 1 dream/min) ---")

            # Configure sleep budget for 15.0 minutes
            sleep_budget = SleepBudget(
                max_minutes=15.0,
                max_web_fetches=15,
                max_tokens=15000,
            )
            assistant.sleep_manager.budget = sleep_budget

            def sleep_ui_callback(c_done, c_total, notes_add, is_on, sec_left, dream=None):
                if dream and dream not in dreams_logged:
                    dreams_logged.append(dream)
                    print(f"  [HAL Dream Event #{len(dreams_logged)}]: \"{dream}\" (remaining: {sec_left:.0f}s)")

            # Run sleep cycle
            sleep_summary = await assistant.sleep_manager.run_sleep_cycle(ui_callback=sleep_ui_callback)

            phase2_duration = time.perf_counter() - phase2_start
            print(f"Phase 2 complete in {phase2_duration:.1f}s ({phase2_duration/60:.2f} minutes).")
            print(f"Sleep summary: {sleep_summary.format_one_liner()}")
            print(f"Dreams generated ({len(dreams_logged)}):")
            for d_idx, d_txt in enumerate(dreams_logged, 1):
                print(f"   {d_idx:02d}. {d_txt}")
            print(f"Final Dream Summary text: \"{sleep_summary.dream_summary}\"")

            # Check that dream summary is not truncated and no repetitive dreams
            assert sleep_summary.dream_summary is not None, "Dream summary must not be None"
            assert not sleep_summary.dream_summary.endswith("..."), "Dream summary was truncated with '...'"
            assert len(sleep_summary.dream_summary) > 5, "Dream summary is too short"
            unique_dreams = set(dreams_logged)
            if len(unique_dreams) < len(dreams_logged):
                print(f"  [WARN] Repetitive dreams detected: {len(dreams_logged) - len(unique_dreams)} duplicates")
            else:
                print("  [OK] Full dream diversity confirmed (zero duplicates).")

            # =================================================================
            # PHASE 3: 5 MINUTES TALKING MODE (20 turns > 15 words)
            # =================================================================
            phase3_target_seconds = 300.0 # 5 minutes
            phase3_start = time.perf_counter()
            print(f"\n--- [PHASE 3] TALKING MODE (Target: 5 minutes, 20 turns > 15 words) ---")
            turns_p3 = sb15.generate_phase3(session_num)
            assert len(turns_p3) == 20, f"Session {session_num} Phase 3 must have 20 turns"

            for idx, user_input in enumerate(turns_p3):
                t_turn_start = time.perf_counter()
                turn_words = len(user_input.split())
                assert turn_words > 15, f"Turn '{user_input}' has {turn_words} words (must be > 15)"
                print(f"[P3 Turn {idx+1:02d}/20] ({turn_words}w) USER: {user_input}")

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

                # Even pacing across 5 minutes
                elapsed_so_far = time.perf_counter() - phase3_start
                rem_turns = len(turns_p3) - (idx + 1)
                if rem_turns > 0 and elapsed_so_far < phase3_target_seconds:
                    target_interval = (phase3_target_seconds - elapsed_so_far) / rem_turns
                    pace_sleep = max(0.0, min(target_interval, 15.0))
                    if pace_sleep > 0.05:
                        await asyncio.sleep(pace_sleep)

            phase3_duration = time.perf_counter() - phase3_start
            total_duration = phase1_duration + phase2_duration + phase3_duration

            print(f"\n{'='*70}")
            print(f"SESSION {session_num:02d} COMPLETED IN {total_duration/60:.2f} MINUTES")
            print(f"Phase 1 (Talk): {phase1_duration:.1f}s | Phase 2 (Sleep): {phase2_duration:.1f}s | Phase 3 (Talk): {phase3_duration:.1f}s")
            print(f"Median Turn Latency: {sorted(latencies)[len(latencies)//2]:.2f}s")
            print(f"Total Fillers: {sum(filler_counts.values())} -> {filler_counts}")
            print(f"Sleep Dreams: {len(dreams_logged)} | Notes Added: {sleep_summary.notes_written}")
            print(f"Final Dream Summary: \"{sleep_summary.dream_summary}\"")
            print(f"{'='*70}\n")

            # Save full session transcript and metrics
            result_data = {
                "session_num": session_num,
                "topic": topic,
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
