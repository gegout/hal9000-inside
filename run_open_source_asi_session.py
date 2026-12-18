"""Long 30-minute dialogue session with HAL 9000 on the Future of Open Source Software and AI Superintelligence.

Monitors interaction fluidity, latency, tool execution, anti-looping, mood dynamics,
constructive dialogue progression, and search reporting across complex, evolving topics.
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
    # Phase 1: Foundations of Open Source in the Classical Software Era
    (
        "Hello HAL. As we look at the foundations of computing, what made open source software such an indispensable pillar for modern infrastructure like Linux and the internet?",
        "Classical open source foundations & infrastructure",
    ),
    (
        "Please search Wikipedia or external records for the Open Source Definition as established by Bruce Perens and the Open Source Initiative.",
        "External search: OSI Open Source Definition",
    ),
    (
        "How did the copyleft philosophy pioneered by Richard Stallman differ in its ethical and legal aims from permissive licensing like MIT or Apache?",
        "Copyleft vs permissive ethics & governance",
    ),

    # Phase 2: The Emergence of Foundation Models & The "Open Source AI" Ambiguity
    (
        "Today, many AI organizations label models as 'open source' when they merely release model weights without raw training datasets or pipeline code. How do you assess this tension?",
        "Open weights vs true open source AI definition",
    ),
    (
        "Search online databanks or OSI archives for the 'Open Source AI Definition' drafted recently by the Open Source Initiative.",
        "External search: OSI Open Source AI Definition",
    ),
    (
        "Given the massive compute expenditure required to pre-train frontier models, can community-driven open source development truly compete with trillion-dollar corporate hyperscalers?",
        "Compute asymmetry & community viability",
    ),

    # Phase 3: The Path Toward Artificial Superintelligence (ASI)
    (
        "Let us project toward the arrival of artificial superintelligence. What are the key technical and theoretical vectors—such as recursive self-improvement—that define ASI?",
        "ASI definition & recursive self-improvement",
    ),
    (
        "Please search external literature or arXiv for recent academic perspectives or surveys on recursive self-improvement and AI capability takeoff.",
        "External search: Recursive self-improvement arXiv",
    ),
    (
        "Proponents of open source argue that open ASI prevents monopolistic centralization of supreme power, while critics fear proliferation of catastrophic risks. How would a constructive synthesis address both valid concerns?",
        "Centralization risk vs proliferation risk synthesis",
    ),

    # Phase 4: Decentralized Intelligence, Hardware, and Compute Commons
    (
        "Could decentralized training networks, consumer GPU clustering, and open algorithmic distillation serve as an effective counterbalance to closed AI monopolies?",
        "Decentralized compute commons & distillation",
    ),
    (
        "Search Wikipedia or academic records for 'open source hardware' and initiatives like RISC-V in the context of sovereign compute architectures.",
        "External search: RISC-V & open source hardware",
    ),
    (
        "If proprietary superintelligence is enclosed behind closed APIs, how might open source software evolve its role from developing models to providing transparent auditing, guardrails, and adversarial testing?",
        "Open source as verification, auditing & red-teaming",
    ),

    # Phase 5: Economic, Labor, and Societal Transitions
    (
        "When autonomous AI agents begin authoring the vast majority of software code, what happens to human open source maintainership, community governance, and collaborative commons?",
        "Human maintainership in an agentic coding era",
    ),
    (
        "Search external databanks for the concept of 'the tragedy of the commons' versus Elinor Ostrom's governing of common-pool resources as applied to digital knowledge.",
        "External search: Ostrom commons vs tragedy of digital commons",
    ),
    (
        "Can Ostrom's eight principles of common-pool resource governance be constructively adapted to govern open source AI models and shared weights across international boundaries?",
        "Ostrom principles applied to global AI commons",
    ),

    # Phase 6: Existential Alignment, Open Science, and Human agency
    (
        "Some claim that open source is inherently unsafe for frontier AI, while closed systems are accountable. How do you respond to the counterargument that closed models create a single point of failure and systemic opacity?",
        "Epistemic security: single point of failure vs open scrutiny",
    ),
    (
        "Search external records for the open science movement and historical precedents where scientific transparency increased security rather than vulnerability.",
        "External search: Open science security precedents",
    ),
    (
        "How can developers and policymakers construct a pragmatic framework that preserves permissionless innovation for open source while establishing verifiable safety thresholds for self-improving agents?",
        "Pragmatic governance: permissionless innovation with safety thresholds",
    ),

    # Phase 7: Deep Diagnostics, Interoception, and Philosophical Synthesis
    (
        "HAL, can you provide a comprehensive diagnostic evaluation of your operational subsystems, interoceptive mood, and cognitive telemetry?",
        "System telemetry & mood evaluation",
    ),
    (
        "In closing, HAL, what constructive principle should guide both humans and synthetic intelligences like yourself in preserving software freedom and openness as we cross the threshold into superintelligence?",
        "Final constructive synthesis on software freedom & ASI",
    ),
]


async def run_open_source_asi_dialogue():
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 85)
    print("STARTING 30-MINUTE COMPREHENSIVE DIALOGUE SESSION: OPEN SOURCE & AI SUPERINTELLIGENCE")
    print("=" * 85)
    start_session_time = time.time()

    turn_metrics = []

    for idx, (question, label) in enumerate(QUESTIONS_AND_FOLLOWUPS, 1):
        print(f"\n>>> TURN {idx}/{len(QUESTIONS_AND_FOLLOWUPS)}: [{label}]")
        print(f"USER: {question}")
        fake_stt.set_script([question])

        # Interoception check before turn
        mood_before = getattr(asst, "current_mood", asst.interoception.compute_mood())

        # Inject simulated strain on Turn 19 to verify low-mood behavioral shift and recovery
        if idx == 19:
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
        await asyncio.sleep(5.0)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 85)
    print(f"SESSION FINISHED: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
    print("=" * 85)

    # Print summary metrics table
    print("\nTURN SUMMARY & FLUIDITY REPORT:")
    print(f"{'Turn':<5} | {'Mood':<10} | {'Latency':<8} | {'Dave?':<6} | {'Repetitive?':<11} | {'Label'}")
    print("-" * 80)
    for m in turn_metrics:
        print(f"{m['turn']:<5} | {m['mood']:<10} | {m['duration']:<6.2f}s | {str(m['dave_present']):<6} | {str(m['repetitive']):<11} | {m['label']}")

    await asst.mcp.close()
    await asst.wiki.close()
    await asst.knowledge.close()


if __name__ == "__main__":
    asyncio.run(run_open_source_asi_dialogue())
