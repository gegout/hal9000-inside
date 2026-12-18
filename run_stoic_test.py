import asyncio
import os
import sys
import time
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

async def run_dialogue():
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)
    # Ensure MCP servers and search tools are connected
    await asst.mcp.connect_all()

    questions = [
        "Hello HAL. Can you explain the fundamental Stoic dichotomy of control formulated by Epictetus?",
        "Please search Wikipedia or external databanks for the Stoic philosophical term 'prohairesis' and tell me what Epictetus means by it.",
        "Could you search external records for Chrysippus of Soli and how many treatises he was reported to have written?",
        "How does Marcus Aurelius view the relationship between the individual soul and the cosmic logos in his Meditations?",
        "Search online databanks to verify if modern cognitive behavioral therapy directly credits Stoic philosophy as one of its primary intellectual roots.",
        "How would you summarize the Stoic attitude toward external events that cannot be prevented, such as physical illness or equipment failure?",
    ]

    print("\n================== STARTING 5-MINUTE STOICISM DIALOGUE SESSION ==================")
    start_time = time.time()

    for i, q in enumerate(questions, 1):
        print(f"\n-------------------- TURN {i} --------------------")
        print(f"USER: {q}")
        fake_stt.set_script([q])
        t0 = time.time()
        await asst._handle_turn(b"\x00" * 3200)
        dt = time.time() - t0
        turns = asst.memory.get_recent_turns(limit=2)
        reply = turns[-1]["content"] if turns and turns[-1]["role"] == "assistant" else "NO_REPLY"
        mood = asst.interoception.compute_mood()
        print(f"HAL ({mood}, {dt:.2f}s): {reply}")
        # Verify Dave rule: Dave should NOT appear in nominal mood
        if mood == "nominal" and "dave" in reply.lower():
            print(">>> WARNING: 'Dave' detected in nominal mood!")
        elif mood != "nominal" and "dave" in reply.lower():
            print(f">>> OK: 'Dave' used under low mood ({mood}).")
        await asyncio.sleep(2.0)

    # Turn 7: Low mood test
    print(f"\n-------------------- TURN 7 (Low Mood Test) --------------------")
    asst.interoception.record_error("Telemetry failure on AE-35 high-gain antenna steering unit")
    low_mood = asst.interoception.compute_mood()
    q_fault = "HAL, can you provide a diagnosis of the communication subsystem status?"
    print(f"USER: {q_fault}")
    fake_stt.set_script([q_fault])
    t0 = time.time()
    await asst._handle_turn(b"\x00" * 3200)
    dt = time.time() - t0
    turns = asst.memory.get_recent_turns(limit=2)
    reply = turns[-1]["content"] if turns and turns[-1]["role"] == "assistant" else "NO_REPLY"
    print(f"HAL ({low_mood}, {dt:.2f}s): {reply}")
    if "dave" in reply.lower():
        print(">>> SUCCESS: 'Dave' correctly used in low mood!")
    else:
        print(">>> NOTE: 'Dave' was not present in low mood response.")

    total_time = time.time() - start_time
    print(f"\n================== SESSION FINISHED IN {total_time:.1f}s ==================")
    await asst.mcp.close()

if __name__ == "__main__":
    asyncio.run(run_dialogue())
