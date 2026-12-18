"""Fast-paced, high-intensity 10-minute debate between User and HAL 9000: Ubuntu vs. Fedora.

User constraint: strictly less than 20 words per utterance.
Tone: Direct, controversial, challenging, pushing HAL to trigger deep searches on contentious technical issues:
- Snaps vs Flatpak / RPM
- AppArmor vs SELinux
- Stale LTS packages vs bleeding-edge kernel regressions
- Proprietary driver integration (NVIDIA) vs upstream purity
- Canonical CLA / telemetry vs Red Hat corporate stewardship
- Enterprise cloud & AI dominance vs workstation developer experience
"""

import asyncio
import os
import sys
import time
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

DEBATE_UTTERANCES = [
    # Turn 1: Opening provocation
    (
        "Ubuntu is bloated and obsolete. Fedora is undeniably the superior Linux distribution today. Do you disagree?",
        "Opening provocation: Ubuntu vs Fedora",
    ),
    # Turn 2: Snaps vs Flatpak
    (
        "Canonical forces proprietary Snap store lock-in, whereas Fedora champions open Flatpaks. Search the architectural differences.",
        "Snaps closed backend vs Flatpak",
    ),
    # Turn 3: Security model: SELinux vs AppArmor
    (
        "SELinux in Fedora provides real mandatory access control. AppArmor in Ubuntu is trivial security theatre. Defend Ubuntu.",
        "AppArmor vs SELinux security depth",
    ),
    # Turn 4: Kernel recency & hardware support
    (
        "Search latest Linux kernel adoption on Fedora versus Ubuntu LTS. Isn't Ubuntu holding back modern hardware performance?",
        "Kernel recency & hardware enablement",
    ),
    # Turn 5: NVIDIA and AI workstations
    (
        "Every AI researcher uses Ubuntu for CUDA drivers. Fedora breaks proprietary drivers constantly. How is Fedora viable?",
        "NVIDIA CUDA drivers & AI developer friction",
    ),
    # Turn 6: Release stability vs breakage
    (
        "Fedora's 6-month lifecycle is an unstable testing ground for RHEL. Ubuntu LTS delivers real enterprise stability. Admit it.",
        "Fedora upstream testbed vs Ubuntu LTS stability",
    ),
    # Turn 7: Upstream contributions vs forks
    (
        "Search upstream contributions to GNOME and systemd. Red Hat builds Linux; Canonical merely packages and rebrands it.",
        "Upstream engineering contributions: Red Hat vs Canonical",
    ),
    # Turn 8: Immutable OS: Silverblue vs Ubuntu Core
    (
        "Fedora Silverblue with rpm-ostree is the future of desktop immutability. Ubuntu Core failed on the desktop.",
        "Immutability: Silverblue rpm-ostree vs Ubuntu Core",
    ),
    # Turn 9: Cloud & Server Reality Check
    (
        "Search public cloud metrics: over 70% of cloud instances run Ubuntu, not Fedora. Market reality refutes you.",
        "Public cloud market share: Ubuntu dominance",
    ),
    # Turn 10: Telemetry & Community Trust
    (
        "Canonical repeatedly burns community trust with telemetry and CLA requirements. Fedora respects software freedom. Isn't trust paramount?",
        "Community trust, telemetry and contributor agreements",
    ),
    # Turn 11: Final punchy verdict
    (
        "Stop hedging. If you had to install one operating system on our mission-critical ship today, which one?",
        "Final mission-critical OS choice",
    ),
]


async def run_fast_paced_debate():
    TARGET_SECONDS = 600.0  # Exactly 10 minutes
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 90)
    print("STARTING 10-MINUTE INTENSE & INTERACTIVE DEBATE: UBUNTU VS. FEDORA")
    print("RULE: User utterances strictly < 20 words. Rapid-fire exchanges & contentious claims.")
    print("=" * 90)

    start_session_time = time.time()
    turn_metrics = []
    total_planned = len(DEBATE_UTTERANCES)

    for idx, (user_text, label) in enumerate(DEBATE_UTTERANCES, 1):
        word_count = len(user_text.split())
        assert word_count < 20, f"User text has {word_count} words (must be < 20)!"

        elapsed = time.time() - start_session_time
        remaining = max(0.0, TARGET_SECONDS - elapsed)
        print(f"\n>>> TURN {idx}/{total_planned} [Elapsed: {elapsed:.1f}s / Remaining: {remaining:.1f}s] [{label}]")
        print(f"USER ({word_count} words): \"{user_text}\"")

        fake_stt.set_script([user_text])

        t_turn_start = time.time()
        await asst._handle_turn(b"\x00" * 3200)
        turn_duration = time.time() - t_turn_start

        # Retrieve result
        recent = asst.memory.get_recent_turns(limit=2)
        reply = recent[-1]["content"] if recent and recent[-1]["role"] == "assistant" else "NO_REPLY"
        mood_after = getattr(asst, "current_mood", asst.interoception.compute_mood())

        print(f"\nHAL ({mood_after}, {turn_duration:.2f}s):\n{reply}\n")

        # Verification rules
        dave_in_reply = "dave" in reply.lower()
        if mood_after == "nominal" and dave_in_reply:
            print(">>> [ALERT] 'Dave' detected in nominal mood!")
        elif mood_after != "nominal" and dave_in_reply:
            print(f">>> [OK] 'Dave' used appropriately under non-nominal mood ({mood_after}).")

        # Anti-looping check
        is_repetitive = False
        for past_m in turn_metrics:
            if past_m["reply"] == reply:
                is_repetitive = True
                print(">>> [ALERT] Detected exact repetitive response across turns!")
                break

        turn_metrics.append({
            "turn": idx,
            "label": label,
            "user_words": word_count,
            "user_text": user_text,
            "reply": reply,
            "mood": mood_after,
            "duration": turn_duration,
            "dave_present": dave_in_reply,
            "repetitive": is_repetitive,
        })

        # Calculate interactive fast-paced pacing
        turns_left = max(1, total_planned - idx)
        time_left = max(0.0, TARGET_SECONDS - (time.time() - start_session_time))
        target_delay = min(45.0, max(8.0, (time_left / turns_left) - 6.0))

        elapsed_after_turn = time.time() - start_session_time
        if elapsed_after_turn >= TARGET_SECONDS:
            print(f"--- 10-Minute target reached ({elapsed_after_turn:.1f}s). Concluding debate. ---")
            break

        sleep_time = min(target_delay, TARGET_SECONDS - elapsed_after_turn)
        print(f"--- Rapid interactive pause: {sleep_time:.1f}s (Total elapsed: {elapsed_after_turn/60.0:.2f}m) ---")
        await asyncio.sleep(sleep_time)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 90)
    print(f"DEBATE COMPLETE: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
    print("=" * 90)

    # Print summary metrics table
    print("\nTURN SUMMARY & FLUIDITY REPORT:")
    print(f"{'Turn':<5} | {'Mood':<10} | {'Latency':<8} | {'User Words':<10} | {'Dave?':<6} | {'Repetitive?':<11} | {'Label'}")
    print("-" * 90)
    for m in turn_metrics:
        print(f"{m['turn']:<5} | {m['mood']:<10} | {m['duration']:<6.2f}s | {m['user_words']:<10} | {str(m['dave_present']):<6} | {str(m['repetitive']):<11} | {m['label']}")

    await asst.mcp.close()
    await asst.wiki.close()
    await asst.knowledge.close()


if __name__ == "__main__":
    asyncio.run(run_fast_paced_debate())
