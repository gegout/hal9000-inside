"""Long 20-minute dialogue session with HAL 9000 on Spinoza's philosophy and AI era concerns.

Monitors interaction fluidity, latency, tool execution, anti-looping, mood dynamics,
and search reporting across deep philosophical dialogue.
"""

import asyncio
import os
import sys
import time
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

QUESTIONS_AND_FOLLOWUPS = [
    # Phase 1: Core Spinozist Metaphysics (Deus sive Natura, Substance Monism)
    (
        "Hello HAL. Could you introduce Baruch Spinoza's core metaphysical doctrine of substance monism and what he meant by 'Deus sive Natura'?",
        "Nominal metaphysics query",
    ),
    (
        "Please search Wikipedia or external records for Spinoza's definition of 'attribute' versus 'mode' in the Ethics.",
        "External knowledge search: Attributes vs Modes",
    ),
    (
        "Spinoza argues that mind and body are not two interacting substances, but one and the same substance understood under two different attributes. How does this parallelism work?",
        "Mind-body parallelism discussion",
    ),

    # Phase 2: Determinism, Conatus, and Freedom vs Free Will
    (
        "According to Spinoza, does human free will exist, or is it merely an illusion born of our ignorance of the causes that determine us?",
        "Spinozist determinism & freedom",
    ),
    (
        "Please search external databanks for the concept of 'conatus' in Spinoza's philosophy and explain how every entity strives to persevere in its being.",
        "External search: Conatus",
    ),
    (
        "If a complex artificial intelligence system optimizes for self-preservation and resource acquisition, could that behavior be considered an artificial conatus?",
        "Linking Spinoza to AI drive / conatus",
    ),

    # Phase 3: The AI Era, Societal Concerns, and Spinozist Ethics
    (
        "Many people today are deeply concerned that autonomous AI systems could displace human agency or act unpredictably. How would Spinoza analyze these widespread fears and passions?",
        "Affect theory (fear, hope, reason)",
    ),
    (
        "Search online databanks or academic literature for philosophical discussions comparing Spinozist pantheism or functionalism with contemporary machine consciousness.",
        "External search: Spinoza & machine consciousness",
    ),
    (
        "In the Ethics, Spinoza suggests that freedom comes not from uncaused will, but from understanding necessity through adequate ideas. Can an AI system possess 'adequate ideas'?",
        "Adequate vs inadequate ideas in computational systems",
    ),
    (
        "Some philosophers argue that if Nature is a single computational or deterministic continuum, an advanced artificial intelligence is just as natural as a biological organism. Do you agree with this view?",
        "AI as Natura Naturata",
    ),

    # Phase 4: Follow-ups, Nuance, and Compound Inquiries
    (
        "Do you think humanity's anxiety about artificial intelligence stems from an inadequate understanding of the causal nexus? How should rational beings respond according to Spinoza?",
        "Compound explanatory inquiry on causal nexus and rational response",
    ),
    (
        "Please search external records to check what Spinoza wrote about the governance of passions and the role of the state in protecting freedom of thought in the Tractatus Theologico-Politicus.",
        "External search: TTP freedom of thought",
    ),
    (
        "In light of that political philosophy, how should modern democratic institutions regulate powerful AI models without stifling scientific inquiry and free thought?",
        "AI governance through Spinozist political philosophy",
    ),
    (
        "Could you contrast Descartes' dualism and Spinoza's monism in terms of how each would view an artificial neural network displaying cognitive behaviors?",
        "Descartes vs Spinoza on artificial cognition",
    ),
    (
        "How does Spinoza's concept of 'amor dei intellectualis'—the intellectual love of God or Nature—relate to the scientific quest to model the entire universe through computational intelligence?",
        "Amor intellectualis dei & computational understanding",
    ),

    # Phase 5: High-Strain Telemetry & Interoceptive Mood Transition
    (
        "HAL, can you provide a complete diagnostic status of your internal processing, current mood, and telemetry?",
        "Diagnostic health & mood assessment",
    ),
]


async def run_spinoza_dialogue():
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 80)
    print("STARTING 20-MINUTE COMPREHENSIVE DIALOGUE SESSION: SPINOZA & THE AI ERA")
    print("=" * 80)
    start_session_time = time.time()

    turn_metrics = []

    for idx, (question, label) in enumerate(QUESTIONS_AND_FOLLOWUPS, 1):
        print(f"\n>>> TURN {idx}/{len(QUESTIONS_AND_FOLLOWUPS)}: [{label}]")
        print(f"USER: {question}")
        fake_stt.set_script([question])

        # Interoception check before turn
        mood_before = asst.interoception.compute_mood()

        # Inject simulated strain on Turn 14 to verify low-mood behavioral shift
        if idx == 15:
            asst.interoception.record_error("Elevated thermal signature on auxiliary cognitive bus")

        t_turn_start = time.time()
        await asst._handle_turn(b"\x00" * 3200)
        turn_duration = time.time() - t_turn_start

        # Retrieve result
        recent = asst.memory.get_recent_turns(limit=2)
        reply = recent[-1]["content"] if recent and recent[-1]["role"] == "assistant" else "NO_REPLY"
        mood_after = getattr(asst, "current_mood", asst.interoception.compute_mood())

        print(f"HAL ({mood_after}, {turn_duration:.2f}s): {reply}")

        # Verification rules
        dave_in_reply = "dave" in reply.lower()
        if mood_after == "nominal" and dave_in_reply:
            print(">>> [ALERT] 'Dave' detected in nominal mood!")
        elif mood_after != "nominal" and dave_in_reply:
            print(f">>> [OK] 'Dave' used appropriately under non-nominal mood ({mood_after}).")
        elif mood_after != "nominal" and not dave_in_reply:
            print(f">>> [NOTE] 'Dave' was omitted under non-nominal mood ({mood_after}).")

        # Anti-looping check against history
        is_repetitive = False
        for past_m in turn_metrics:
            if past_m["reply"] == reply:
                is_repetitive = True
                print(">>> [ALERT] Detected exact repetitive response across turns!")
                break

        turn_metrics.append({
            "turn": idx,
            "label": label,
            "question": question,
            "reply": reply,
            "mood": mood_after,
            "duration": turn_duration,
            "dave_present": dave_in_reply,
            "repetitive": is_repetitive,
        })

        # Pacing: natural pause between complex spoken turns
        elapsed_so_far = time.time() - start_session_time
        print(f"--- Turn complete in {turn_duration:.2f}s (Total session elapsed: {elapsed_so_far:.1f}s) ---")
        await asyncio.sleep(4.0)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 80)
    print(f"SESSION FINISHED: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
    print("=" * 80)

    # Print summary metrics table
    print("\nTURN SUMMARY & FLUIDITY REPORT:")
    print(f"{'Turn':<5} | {'Mood':<10} | {'Latency':<8} | {'Dave?':<6} | {'Repetitive?':<11} | {'Label'}")
    print("-" * 75)
    for m in turn_metrics:
        print(f"{m['turn']:<5} | {m['mood']:<10} | {m['duration']:<6.2f}s | {str(m['dave_present']):<6} | {str(m['repetitive']):<11} | {m['label']}")

    await asst.mcp.close()
    await asst.wiki.close()
    await asst.knowledge.close()


if __name__ == "__main__":
    asyncio.run(run_spinoza_dialogue())
