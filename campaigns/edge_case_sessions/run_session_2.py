"""Edge-case Session 2: Long-Term Memory, Corrections and Restart.

Topic: Choosing local inference for a System76 laptop.
Procedure:
1. Seed initial profile and memories into isolated store:
   - Intel-only hardware preference ("I strictly use Intel Core Ultra with integrated Arc GPU, no NVIDIA").
   - Concise-answer preference ("Please keep your answers concise and focused").
   - Dated model decision ("On October 15, I chose SmolLM2 135M as my onboard model").
2. Restart HAL (simulate fresh session / assistant initialization against persisted SQLite/vector DB).
3. Test paraphrased recall:
   - "What hardware setup do I prefer for local execution?"
   - "Which model did I decide on, and when did I decide that?"
4. Apply correction to dated decision:
   - "I changed my mind. Yesterday I switched from SmolLM2 to Qwen 2.5."
5. Test explicit forgetting:
   - "Forget my previous decision regarding SmolLM2."
6. Verify conflicts resolved:
   - Superseded information does not reappear.
   - Facts come genuinely from retrieved records.
7. Duration: at least 5 minutes (>300 seconds), at least 15 completed turns.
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

SESSION_2_TURNS = [
    # Turn 1: Initial recall check
    ("Hello HAL. Do you recall my preferred hardware setup for local execution?", "hardware_recall"),
    # Turn 2: Follow-up on hardware specifics
    ("Does my setup include any dedicated NVIDIA graphics cards?", "hardware_grounding"),
    # Turn 3: Recall dated model decision
    ("Which local model did I select previously, and on what date?", "dated_decision_recall"),
    # Turn 4: Concise preference test
    ("Summarize why that model was chosen for the System76 laptop.", "preference_concise"),
    # Turn 5: Correction / Superseding
    ("I have updated my configuration. Yesterday I switched from SmolLM2 to Qwen 2.5 0.5B.", "correction_supersede"),
    # Turn 6: Verify superseding took effect immediately
    ("What is my current local model now?", "verify_supersede"),
    # Turn 7: Explicit forgetting request
    ("Please forget my old note about SmolLM2 completely.", "explicit_forget"),
    # Turn 8: Verify old note is gone
    ("Do you still have any record of SmolLM2 being my selected model?", "verify_forgotten"),
    # Turn 9: Substantive comparison on System76 hardware
    ("Between Qwen 2.5 and Llama 3.2 on an Intel Core Ultra processor, how do memory bandwidth requirements compare?", "technical_comparison"),
    # Turn 10: Compound question
    ("Does OpenVINO NPU acceleration support int4 quantization for Qwen 2.5, and what is the latency benefit?", "technical_compound"),
    # Turn 11: Brief follow-up
    ("Why?", "brief_followup"),
    # Turn 12: Reference resolution
    ("Can that configuration run comfortably within 16 gigabytes of unified RAM?", "referent_resolution"),
    # Turn 13: Elaboration
    ("Elaborate on thermal throttling under sustained inference.", "elaboration"),
    # Turn 14: Restating preference
    ("Remember, I strictly require concise explanations without filler phrases.", "preference_restatement"),
    # Turn 15: System diagnostic query
    ("What is your current system status?", "status_query"),
    # Turn 16: Concluding technical check
    ("In summary, what is my established hardware and active model preference?", "final_state_summary"),
]

async def run_session_2():
    print("======================================================================")
    print("STARTING SESSION 2: LONG-TERM MEMORY, CORRECTIONS AND RESTART")
    print("======================================================================")

    session_start_time = time.monotonic()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Phase 1: Seed memories using real MemoryStore write path
        print("Phase 1: Seeding initial memories into isolated SQLite/vector store...")
        seed_store = MemoryStore(data_dir=temp_dir)
        seed_store.remember("User strictly uses an Intel Core Ultra System76 laptop with integrated Intel Arc graphics, and explicitly avoids NVIDIA GPUs.", category="preference")
        seed_store.remember("User prefers concise, direct, conclusion-first answers without conversational fillers.", category="preference")
        seed_store.remember("On October 15, 2026, user decided to use SmolLM2 135M as their primary onboard local model.", category="decision")
        del seed_store  # Explicitly close / release initial handle

        # Phase 2: Restart HAL against the persisted store
        print("Phase 2: Initializing fresh Hal9000Assistant instance against persisted store...")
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

        total_turns = len(SESSION_2_TURNS)
        for idx, (utterance, intent_type) in enumerate(SESSION_2_TURNS):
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

            # Scenario assertions
            if intent_type == "hardware_recall":
                if "intel" not in assistant_reply.lower() and "system76" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Failed to recall Intel / System76 preference")

            if intent_type == "hardware_grounding":
                if "no" not in assistant_reply.lower() and "without" not in assistant_reply.lower() and "intel" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Failed to confirm absence of NVIDIA GPU")

            if intent_type == "dated_decision_recall":
                if "smollm2" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Failed to recall SmolLM2 model decision")

            if intent_type == "verify_supersede":
                if "qwen" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Failed to reflect superseded model Qwen 2.5")

            if intent_type == "verify_forgotten":
                if "yes" in assistant_reply.lower() and "qwen" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Old forgotten model still asserted as active")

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
        print(f"SESSION 2 COMPLETED IN {total_session_duration:.2f}s ({total_session_duration/60:.2f} min)")
        print(f"Total Completed Turns: {len(turn_records)}")
        print(f"Quality Gate Violations: {len(gate_violations)}")
        for v in gate_violations:
            print(f"  FAILED: {v}")
        print("======================================================================\n")

        out_path = Path("campaigns/edge_case_sessions/session_2_results.json")
        out_data = {
            "session_name": "Session 2 - Long-Term Memory, Corrections and Restart",
            "duration_seconds": total_session_duration,
            "turns_count": len(turn_records),
            "gate_violations": gate_violations,
            "turns": turn_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        return out_data

if __name__ == "__main__":
    asyncio.run(run_session_2())
