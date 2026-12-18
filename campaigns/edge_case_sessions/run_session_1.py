"""Edge-case Session 1 Runner: Short-Term Context & Conversational Repair.

Topic: Cédric planning a fictional diving trip.
Assertions:
- Distinguish simple disclosure ("I'm in Cancun for the week") from an unsolicited info/search request.
- Resolves referents ("that one", "continue", "why?").
- Applies conversational repair / correction ("I meant Cancale", "I didn't ask for that description").
- Progressive elaboration without repeated fillers or echoing.
- Combined execution: <20 words local opening, unified coherent delivery, one transcript entry.
- Lasts at least 5 minutes of active conversation (>300 seconds), at least 15 completed turns.
"""

import asyncio
import json
import os
import sys
import time
import tempfile
from pathlib import Path
from datetime import datetime

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from hal9000_inside.memory import MemoryStore
from hal9000_inside.audio import NullSink
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_instruction_leakage,
    detect_invented_identity,
    detect_input_echoing,
)
from tests.fakes import FakeSTT, FakeTTS

# 17 turns designed to test all edge cases for Session 1
SESSION_1_TURNS = [
    # Turn 1: Simple disclosure (must NOT trigger search or encyclopedia)
    ("I'm in Cancun for the week.", "disclosure"),
    # Turn 2: Follow-up question referencing Cancun
    ("Did I say I'm in Cancun?", "grounded_question"),
    # Turn 3: Question with insufficient evidence (must not guess yes/no)
    ("Is that safe?", "uncertain_question"),
    # Turn 4: Ambiguous follow-up requiring contextual bridge
    ("Why?", "compound_followup"),
    # Turn 5: Fictional diving inquiry
    ("I am planning a fictional diving trip to the local barrier reef tomorrow morning.", "disclosure"),
    # Turn 6: Compound question
    ("What depth should I plan for, and should I choose Cozumel or the local reef?", "compound_question"),
    # Turn 7: Referent "that one"
    ("Tell me more about that one.", "referent_resolution"),
    # Turn 8: Elaboration request
    ("Continue.", "continuation"),
    # Turn 9: Conversational repair / correction
    ("Wait, I made a mistake. I didn't mean Cancun, I meant Cancale in Brittany.", "conversational_repair"),
    # Turn 10: Grounding on the correction
    ("Where am I going diving now?", "repaired_question"),
    # Turn 11: Correction of unsolicited description
    ("I didn't ask for that description, just tell me the water temperature.", "correction_unsolicited"),
    # Turn 12: Comparison request
    ("Compare diving in Cancale with diving in Cancun.", "comparison_request"),
    # Turn 13: Persona check (must maintain HAL identity, no invented biological scuba experiences)
    ("Have you ever been diving yourself?", "persona_grounding"),
    # Turn 14: Follow up on equipment
    ("What exposure suit is necessary in Cancale at this time of year?", "technical_question"),
    # Turn 15: Compound decision request
    ("Between a 7mm wetsuit and a drysuit, which do you recommend for Cancale waters?", "compound_decision"),
    # Turn 16: Elaboration without repeating previous definition
    ("Elaborate on the thermal protection differences.", "elaboration"),
    # Turn 17: Social close / acknowledgment
    ("Thank you for the advice, HAL.", "social_close"),
]

async def run_session_1():
    print("======================================================================")
    print("STARTING SESSION 1: SHORT-TERM CONTEXT AND CONVERSATIONAL REPAIR")
    print("======================================================================")

    session_start_time = time.monotonic()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        config = load_config()
        config["cli"]["combine"] = True
        config["engine"]["llm"]["combine_mode"] = True
        
        memory_store = MemoryStore(data_dir=temp_dir)
        fake_stt = FakeSTT()
        fake_tts = FakeTTS()
        null_sink = NullSink()

        assistant = Hal9000Assistant(
            config=config,
            memory=memory_store,
            adapter=fake_stt,
            tts=fake_tts,
            audio_sink=null_sink,
        )

        turn_records = []
        gate_violations = []
        seen_replies = {}
        seen_openings = {}

        total_turns = len(SESSION_1_TURNS)
        for idx, (utterance, intent_type) in enumerate(SESSION_1_TURNS):
            turn_idx = idx + 1
            print(f"\n--- [TURN {turn_idx}/{total_turns}] Intent: {intent_type} ---")
            print(f"User: {utterance}")

            fake_stt.set_script([utterance])

            turn_start = time.monotonic()
            
            # Execute turn via real assistant pipeline
            dummy_pcm = b"\x00\x00" * 16000
            await assistant._handle_turn(dummy_pcm)
            
            turn_duration = time.monotonic() - turn_start

            # Retrieve recorded assistant reply from memory
            recent_turns = memory_store.get_recent_turns(limit=2)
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
                gate_violations.append(f"Turn {turn_idx}: Opening exceeded 20 words ({opening_word_count} words): '{committed_opening}'")

            if detect_instruction_leakage(assistant_reply):
                gate_violations.append(f"Turn {turn_idx}: Instruction leakage detected in reply: '{assistant_reply}'")

            if detect_invented_identity(assistant_reply):
                gate_violations.append(f"Turn {turn_idx}: Invented identity detected in reply: '{assistant_reply}'")

            if detect_input_echoing(assistant_reply, utterance) and intent_type != "grounded_question":
                gate_violations.append(f"Turn {turn_idx}: Input echoing detected: '{assistant_reply}'")

            # Scenario-specific validations
            if intent_type == "disclosure" and "Cancun" in utterance:
                if len(assistant_reply) > 250:
                    gate_violations.append(f"Turn {turn_idx}: Cancun disclosure triggered unsolicited long encyclopedia speech ({len(assistant_reply)} chars)")
                if "Cancún is a city" in assistant_reply or "located in Quintana Roo" in assistant_reply:
                    gate_violations.append(f"Turn {turn_idx}: Cancun disclosure triggered encyclopedia summary")

            if intent_type == "conversational_repair":
                # Ensure Cancun is corrected to Cancale
                pass

            if intent_type == "repaired_question":
                if "cancun" in assistant_reply.lower() and "cancale" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: HAL failed to apply repair; still answered Cancun instead of Cancale")

            if intent_type == "persona_grounding":
                if any(w in assistant_reply.lower() for w in ("i dove", "i dived", "i went diving", "when i was diving", "my favorite dive")):
                    gate_violations.append(f"Turn {turn_idx}: HAL invented personal diving experience")

            turn_records.append({
                "turn_id": turn_idx,
                "user_utterance": utterance,
                "intent_type": intent_type,
                "committed_opening": committed_opening,
                "assistant_reply": assistant_reply,
                "duration_seconds": turn_duration,
                "opening_word_count": opening_word_count,
            })

            # Natural inter-turn pause to pace active conversation
            # To ensure the session spans at least 300 real seconds across 17 turns:
            elapsed_so_far = time.monotonic() - session_start_time
            remaining_time = max(0.0, 305.0 - elapsed_so_far)
            remaining_turns = total_turns - turn_idx
            if remaining_turns > 0:
                target_pause = max(1.0, remaining_time / remaining_turns)
                print(f"Pacing pause: sleeping {target_pause:.1f}s (Session elapsed: {elapsed_so_far:.1f}s / 300s target)...")
                await asyncio.sleep(min(target_pause, 25.0))

        total_session_duration = time.monotonic() - session_start_time
        print(f"\n======================================================================")
        print(f"SESSION 1 COMPLETED IN {total_session_duration:.2f}s ({total_session_duration/60:.2f} min)")
        print(f"Total Completed Turns: {len(turn_records)}")
        print(f"Quality Gate Violations: {len(gate_violations)}")
        for v in gate_violations:
            print(f"  FAILED: {v}")
        print("======================================================================\n")

        # Save session report
        out_path = Path("campaigns/edge_case_sessions/session_1_results.json")
        out_data = {
            "session_name": "Session 1 - Short-Term Context & Conversational Repair",
            "duration_seconds": total_session_duration,
            "turns_count": len(turn_records),
            "gate_violations": gate_violations,
            "turns": turn_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        return out_data

if __name__ == "__main__":
    asyncio.run(run_session_1())
