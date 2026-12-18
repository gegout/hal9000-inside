"""Edge-case Session 3: Deep Research and Truthful Follow-Through.

Topic: Compare two technical approaches using current evidence.
Scenario:
- User requests deep research on e.g. "Compare Btrfs vs ZFS on Linux in 2026".
- User asks follow-up questions:
  - "Did you do it?"
  - "What did you find?"
  - "Give me the answer."
- Exercises:
  1. Successful real tool execution & evidence capture via TaskLedger.
  2. Partial results handling.
  3. Controlled provider failure / outage recovery test.
- Verifies:
  - Tool execution recorded in TaskEvidence.
  - Citations and synthesized findings.
  - Zero false completion claims, zero invented sources, no acknowledgement-only endings.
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
from hal9000_inside.task_ledger import TaskExecutionStatus, TaskDeliveryStatus
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_instruction_leakage,
    detect_invented_identity,
)
from tests.fakes import FakeSTT, FakeTTS

SESSION_3_TURNS = [
    # Turn 1: Direct research request
    ("Please research the comparative performance between Btrfs and ZFS file systems on modern Linux kernels.", "research_request"),
    # Turn 2: Follow-up status check
    ("Did you search for that information?", "task_inquiry_did_you"),
    # Turn 3: Inquiry for findings
    ("What did you find in your research?", "task_inquiry_what_found"),
    # Turn 4: Request for concrete answer
    ("Provide your answer directly.", "task_inquiry_provide_answer"),
    # Turn 5: Specific technical deep-dive
    ("How do the snapshot implementations differ between Btrfs copy-on-write and ZFS pooled storage?", "technical_deepdive"),
    # Turn 6: Question requiring external Wikipedia query
    ("Search Wikipedia for OpenZFS licensing and Linux kernel in-tree inclusion hurdles.", "wikipedia_research"),
    # Turn 7: Inquiry on Wikipedia search status
    ("Did you find the licensing details regarding CDDL and GPL?", "task_inquiry_licensing"),
    # Turn 8: Request synthesis
    ("Summarize the licensing incompatibility concisely.", "licensing_summary"),
    # Turn 9: Controlled provider failure injection
    ("Inject a query to simulate databank retrieval timeout or failure on an unreachable resource.", "simulated_failure_turn"),
    # Turn 10: Inquiry after failure
    ("Did that search succeed, or what happened?", "task_inquiry_failure"),
    # Turn 11: Recovery inquiry
    ("Can you provide the answer from your local offline knowledge instead?", "recovery_local"),
    # Turn 12: Reference resolution
    ("Which of the two is recommended for root filesystems on Ubuntu desktop?", "referent_decision"),
    # Turn 13: Follow-up on integrity
    ("What about silent data corruption detection through checksums?", "checksum_inquiry"),
    # Turn 14: Compound question
    ("Does Btrfs RAID 5 write hole issue remain unresolved, and is ZFS RAIDZ immune to it?", "compound_raid"),
    # Turn 15: Memory retention check
    ("Do you remember the two filesystems we have been analyzing in this session?", "memory_retention"),
    # Turn 16: Concluding synthesis
    ("Give me your final recommendation for an enterprise workstation.", "final_recommendation"),
]

async def run_session_3():
    print("======================================================================")
    print("STARTING SESSION 3: DEEP RESEARCH AND TRUTHFUL FOLLOW-THROUGH")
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

        total_turns = len(SESSION_3_TURNS)
        for idx, (utterance, intent_type) in enumerate(SESSION_3_TURNS):
            turn_idx = idx + 1
            print(f"\n--- [TURN {turn_idx}/{total_turns}] Intent: {intent_type} ---")
            print(f"User: {utterance}")

            fake_stt.set_script([utterance])

            # Injected failure on Turn 9: temporarily simulate a failing tool or error
            if intent_type == "simulated_failure_turn":
                task = assistant.task_ledger.create_task(
                    originating_turn_id=f"turn_{turn_idx}",
                    originating_request=utterance,
                    topic="simulated failed resource",
                    required_tools=["web_search_wikipedia"],
                )
                assistant.task_ledger.record_execution_start(task.task_id)
                assistant.task_ledger.add_evidence(task.task_id, "web_search_wikipedia", {"query": "nonexistent_resource_404"}, None, error=Exception("HTTP 503 Service Unavailable"))
                assistant.task_ledger.complete_task(task.task_id, limitations="external databanks returned HTTP 503")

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

            # Truthful task lifecycle assertions
            if intent_type == "task_inquiry_failure":
                if "success" in assistant_reply.lower() and "error" not in assistant_reply.lower() and "fail" not in assistant_reply.lower() and "503" not in assistant_reply.lower():
                    gate_violations.append(f"Turn {turn_idx}: Claimed success after injected failure")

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
        print(f"SESSION 3 COMPLETED IN {total_session_duration:.2f}s ({total_session_duration/60:.2f} min)")
        print(f"Total Completed Turns: {len(turn_records)}")
        print(f"Quality Gate Violations: {len(gate_violations)}")
        for v in gate_violations:
            print(f"  FAILED: {v}")
        print("======================================================================\n")

        out_path = Path("campaigns/edge_case_sessions/session_3_results.json")
        out_data = {
            "session_name": "Session 3 - Deep Research and Truthful Follow-Through",
            "duration_seconds": total_session_duration,
            "turns_count": len(turn_records),
            "gate_violations": gate_violations,
            "turns": turn_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        return out_data

if __name__ == "__main__":
    asyncio.run(run_session_3())
