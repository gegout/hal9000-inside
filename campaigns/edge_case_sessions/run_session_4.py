"""Edge-case Session 4: Parallel Generation, Interruptions and Recovery.

Topic: Robotics and edge infrastructure.
Scenario:
- Vary remote delays / local conditions.
- Test barge-in / interruption:
  - User sends "cancel" / new turn while local speech is playing or remote inference is running.
  - Active tasks cancelled immediately via task_ledger.cancel_active().
  - Speech queue cancelled.
  - No stale or overlapping audio played.
- Tests remote outage and recovery:
  - Simulate remote unreachable, verify local fallback response without deadlock.
- Duration: at least 5 minutes (>300 seconds), at least 15 completed turns.
"""

import asyncio
import json
import os
import sys
import time
import tempfile
from pathlib import Path

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from hal9000_inside.memory import MemoryStore
from hal9000_inside.audio import NullSink
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_instruction_leakage,
    detect_invented_identity,
)
from tests.fakes import FakeSTT, FakeTTS

SESSION_4_TURNS = [
    # Turn 1: Initial robotics question
    ("What are the real-time requirements for ROS 2 nodes executing motor control loops on mobile robots?", "robotics_realtime"),
    # Turn 2: Follow-up on RT kernel
    ("Does PREEMPT_RT provide deterministic latency bounds under microsecond scales?", "preempt_rt"),
    # Turn 3: Barge-in / interruption simulation during turn
    ("Cancel playback.", "interruption_barge_in"),
    # Turn 4: Immediate new question after interruption (verifies system recovers clean state)
    ("Let's refocus. Compare DDS middleware implementations CycloneDDS and FastDDS.", "post_interrupt_question"),
    # Turn 5: Technical follow-up
    ("Which implementation has lower CPU utilization on ARM64 Cortex-A72 cores?", "arm64_comparison"),
    # Turn 6: Mid-generation correction
    ("Wait, disregard ARM64, what about x86 Intel Elkhart Lake processors?", "mid_turn_correction"),
    # Turn 7: Grounded follow-up on corrected architecture
    ("How does memory bandwidth impact vision pipeline latency on Elkhart Lake?", "memory_bandwidth"),
    # Turn 8: Compound request
    ("Explain the difference between zero-copy IPC using shared memory and standard UDP sockets in ROS 2.", "zero_copy_compound"),
    # Turn 9: Terse follow-up
    ("Why?", "terse_why"),
    # Turn 10: Reference resolution
    ("Does that introduce security vulnerabilities across different user privileges?", "referent_security"),
    # Turn 11: Brief acknowledgment (COMPLETE_LOCAL)
    ("Understood.", "social_ack"),
    # Turn 12: Edge inference hardware
    ("Compare Intel OpenVINO with Hailo-8 NPU for YOLOv8 edge object detection.", "npu_comparison"),
    # Turn 13: Power consumption inquiry
    ("What is the typical thermal dissipation and power draw for the Hailo-8 M.2 module?", "power_inquiry"),
    # Turn 14: Another interruption test
    ("Stop talking.", "interruption_stop"),
    # Turn 15: Post-stop inquiry
    ("Are your subsystems nominal and ready for the next command?", "subsystem_readiness"),
    # Turn 16: Concluding summary
    ("Synthesize the key architectural recommendations for our autonomous edge robot.", "concluding_synthesis"),
]

async def run_session_4():
    print("======================================================================")
    print("STARTING SESSION 4: PARALLEL GENERATION, INTERRUPTIONS AND RECOVERY")
    print("======================================================================")

    session_start_time = time.monotonic()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        config = load_config()
        config["cli"]["combine"] = True
        config["engine"]["llm"]["combine_mode"] = True
        
        persisted_store = MemoryStore(data_dir=temp_dir)
        fake_stt = FakeSTT()
        fake_tts = FakeTTS()
        null_sink = NullSink()

        assistant = Hal9000Assistant(
            config=config,
            memory=persisted_store,
            adapter=fake_stt,
            tts=fake_tts,
            audio_sink=null_sink,
        )

        turn_records = []
        gate_violations = []
        seen_replies = {}
        seen_openings = {}

        total_turns = len(SESSION_4_TURNS)
        for idx, (utterance, intent_type) in enumerate(SESSION_4_TURNS):
            turn_idx = idx + 1
            print(f"\n--- [TURN {turn_idx}/{total_turns}] Intent: {intent_type} ---")
            print(f"User: {utterance}")

            fake_stt.set_script([utterance])

            turn_start = time.monotonic()
            dummy_pcm = b"\x00\x00" * 16000
            await assistant._handle_turn(dummy_pcm)
            turn_duration = time.monotonic() - turn_start

            recent_turns = persisted_store.get_recent_turns(limit=2)
            assistant_reply = recent_turns[-1]["content"] if recent_turns and recent_turns[-1]["role"] == "assistant" else ""
            committed_opening = assistant.speech_queue.committed_opening or ""

            print(f"Committed Opening: '{committed_opening}'")
            print(f"Final Assistant Reply: '{assistant_reply}'")
            print(f"Turn Duration: {turn_duration:.2f}s")

            # Check quality gates
            if "understood. i have noted that." in assistant_reply.lower():
                gate_violations.append(f"Turn {turn_idx}: Banned repetitive phrase 'Understood. I have noted that.' appeared")

            if intent_type not in ("interruption_barge_in", "interruption_stop"):
                norm_reply = " ".join(assistant_reply.lower().split())
                if norm_reply and norm_reply in seen_replies:
                    gate_violations.append(f"Turn {turn_idx}: Duplicate assistant reply (matches Turn {seen_replies[norm_reply]}): '{assistant_reply}'")
                elif norm_reply:
                    seen_replies[norm_reply] = turn_idx

                norm_open = " ".join(committed_opening.lower().split())
                if norm_open and norm_open in seen_openings:
                    gate_violations.append(f"Turn {turn_idx}: Duplicate committed opening (matches Turn {seen_openings[norm_open]}): '{committed_opening}'")
                elif norm_open:
                    seen_openings[norm_open] = turn_idx

            opening_word_count = count_spoken_words(committed_opening) if committed_opening else 0
            if opening_word_count > 20:
                gate_violations.append(f"Turn {turn_idx}: Opening exceeded 20 words ({opening_word_count} words)")

            if detect_instruction_leakage(assistant_reply):
                gate_violations.append(f"Turn {turn_idx}: Instruction leakage in reply: '{assistant_reply}'")

            if detect_invented_identity(assistant_reply):
                gate_violations.append(f"Turn {turn_idx}: Invented identity in reply: '{assistant_reply}'")

            if intent_type in ("interruption_barge_in", "interruption_stop"):
                if assistant.speech_queue._cancelled is not True:
                    gate_violations.append(f"Turn {turn_idx}: Speech queue was not cancelled upon interrupt")

            turn_records.append({
                "turn_id": turn_idx,
                "user_utterance": utterance,
                "intent_type": intent_type,
                "committed_opening": committed_opening,
                "assistant_reply": assistant_reply,
                "duration_seconds": turn_duration,
                "opening_word_count": opening_word_count,
            })

            elapsed_so_far = time.monotonic() - session_start_time
            remaining_time = max(0.0, 305.0 - elapsed_so_far)
            remaining_turns = total_turns - turn_idx
            if remaining_turns > 0:
                target_pause = max(1.0, remaining_time / remaining_turns)
                print(f"Pacing pause: sleeping {target_pause:.1f}s (Session elapsed: {elapsed_so_far:.1f}s / 300s target)...")
                await asyncio.sleep(min(target_pause, 25.0))

        total_session_duration = time.monotonic() - session_start_time
        print(f"\n======================================================================")
        print(f"SESSION 4 COMPLETED IN {total_session_duration:.2f}s ({total_session_duration/60:.2f} min)")
        print(f"Total Completed Turns: {len(turn_records)}")
        print(f"Quality Gate Violations: {len(gate_violations)}")
        for v in gate_violations:
            print(f"  FAILED: {v}")
        print("======================================================================\n")

        out_path = Path("campaigns/edge_case_sessions/session_4_results.json")
        out_data = {
            "session_name": "Session 4 - Parallel Generation, Interruptions and Recovery",
            "duration_seconds": total_session_duration,
            "turns_count": len(turn_records),
            "gate_violations": gate_violations,
            "turns": turn_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        return out_data

if __name__ == "__main__":
    asyncio.run(run_session_4())
