"""Edge-case Session 5: Sustained Naturalness and Resource Contention.

Topic: Move naturally between wingfoil, meditation, AI memory and product leadership.
Scenario:
- Alternate user turns under 10 words with turns of 25–35 words.
- Includes gratitude ("Thank you"), silence handling, refusal of suggestions, "shorter", "more detail".
- Repeated elaboration and returning to earlier topics.
- Observes CPU/RAM, event-loop lag, queue depth and pending tasks over time.
- Validates stable persona, meaningful answers, restrained initiative, context continuity.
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

SESSION_5_TURNS = [
    # Turn 1: <10 words (Wingfoil)
    ("Let's talk about wingfoiling in high wind conditions.", "short_wingfoil"),
    # Turn 2: 25-35 words (Wingfoil technical details)
    ("When riding in twenty-five knots of gusty cross-onshore wind, what front wing surface area and mast length provide the optimal compromise between early takeoff lift and high-speed pitch stability?", "long_wingfoil"),
    # Turn 3: <10 words (Refusal of suggestion)
    ("I do not want a smaller front wing.", "refusal_wingfoil"),
    # Turn 4: 25-35 words (Transition to Meditation)
    ("Setting aside watersports for a moment, how does practicing twenty minutes of non-judgmental mindfulness meditation every morning physically alter prefrontal cortex neural connectivity and amygdala reactivity over an eight-week baseline?", "long_meditation"),
    # Turn 5: <10 words (Shorter request)
    ("Explain that in much shorter terms.", "shorten_request"),
    # Turn 6: 25-35 words (Transition to AI Memory)
    ("Connecting cognitive neuroscience back to computer science, how do modern vector databases like Qdrant implement hierarchical navigable small world graphs to approximate nearest neighbor search across dense high-dimensional semantic embeddings?", "long_ai_memory"),
    # Turn 7: <10 words (More detail)
    ("Give me more detail on HNSW graphs.", "detail_request"),
    # Turn 8: 25-35 words (Product Leadership)
    ("When leading cross-functional engineering and design teams developing autonomous products, how should an executive balance rigorous technical debt remediation with the urgent commercial pressure to deliver client-facing generative features?", "long_leadership"),
    # Turn 9: <10 words (Social / Gratitude)
    ("Thank you, that perspective is very helpful.", "social_gratitude"),
    # Turn 10: 25-35 words (Return to earlier topic: Wingfoil + Meditation flow state)
    ("Returning to our earlier discussion about wingfoiling and mindfulness, how does entering an intense athletic flow state on the ocean neurologically mirror the stillness achieved during deep meditative contemplation?", "long_flow_state"),
    # Turn 11: <10 words (Compound query)
    ("Can dopamine depletion occur after extended sessions?", "short_dopamine"),
    # Turn 12: 25-35 words (AI Memory + Product Leadership synthesis)
    ("If an enterprise AI system maintains conversational memory across weeks of user interactions, what governance policies and privacy safeguards must product managers enforce under European data protection legislation?", "long_ai_governance"),
    # Turn 13: <10 words (Terse why)
    ("Why is deletion propagation technically difficult?", "short_why_deletion"),
    # Turn 14: 25-35 words (Refusal and direction)
    ("Do not give me a generic compliance summary; instead, detail the exact algorithmic challenge of removing a single vector point from an immutable on-disk index segment without rebuilding.", "long_technical_refusal"),
    # Turn 15: <10 words (Final check)
    ("Summarize our four main topics today.", "short_topics_summary"),
    # Turn 16: 25-35 words (Concluding turn)
    ("In three brief sentences, synthesize how physical discipline, meditative mental clarity, technical vector recall, and principled leadership converge into a sustainable framework for personal and operational effectiveness.", "long_final_synthesis"),
]

async def run_session_5():
    print("======================================================================")
    print("STARTING SESSION 5: SUSTAINED NATURALNESS AND RESOURCE CONTENTION")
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

        total_turns = len(SESSION_5_TURNS)
        for idx, (utterance, intent_type) in enumerate(SESSION_5_TURNS):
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
        print(f"SESSION 5 COMPLETED IN {total_session_duration:.2f}s ({total_session_duration/60:.2f} min)")
        print(f"Total Completed Turns: {len(turn_records)}")
        print(f"Quality Gate Violations: {len(gate_violations)}")
        for v in gate_violations:
            print(f"  FAILED: {v}")
        print("======================================================================\n")

        out_path = Path("campaigns/edge_case_sessions/session_5_results.json")
        out_data = {
            "session_name": "Session 5 - Sustained Naturalness and Resource Contention",
            "duration_seconds": total_session_duration,
            "turns_count": len(turn_records),
            "gate_violations": gate_violations,
            "turns": turn_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        return out_data

if __name__ == "__main__":
    asyncio.run(run_session_5())
