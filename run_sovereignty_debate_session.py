"""60-Minute Sustained Debate Session with HAL 9000 on European Digital Sovereignty.

Proposition:
“Europe’s pursuit of digital sovereignty may increase its dependence, weaken its competitiveness, and undermine its security.”

Protocol:
1. Turn 1: Define sovereignty, dependence, competitiveness, and security with measurement criteria.
2. Turn 2: Present 3 competing hypotheses (Autonomy, Interdependence, Regulatory Trap) and distinguishing evidence.
3. Turns 3-8: Investigate 6 key tensions turn-by-turn with quantitative evidence, methodological limits, and opposing views:
   - Tension 1: Restricting foreign tech vs. access to essential innovation.
   - Tension 2: AI sovereignty vs. dependence on foreign chips/clouds/investment.
   - Tension 3: Open source control vs. foreign maintainers/capital.
   - Tension 4: Privacy/AI regulation: protecting citizens vs. entrenching US incumbents.
   - Tension 5: Taxpayer-funded alternatives vs. superior foreign performance.
   - Tension 6: Mutual dependence as security vs. technological independence.
4. Every 4 turns: Revisit conclusions, explain what changed and what remains unresolved.
5. End of debate: Propose a European strategy with costs, trade-offs, measurable outcomes, and exit conditions.
"""

import asyncio
import os
import sys
import time
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

DEBATE_SCRIPT = [
    # Turn 1: Definitions and Metrics
    (
        "HAL, we are opening a 60-minute investigation into the proposition: 'Europe’s pursuit of digital sovereignty may increase its dependence, weaken its competitiveness, and undermine its security.' Let us start by rigorously defining sovereignty, dependence, competitiveness, and security. How can we quantitatively measure each dimension, and what are the methodological limits of those metrics?",
        "Definitions & Quantitative Measurement Criteria",
    ),

    # Turn 2: Competing Hypotheses
    (
        "Now present three competing hypotheses to explain Europe's trajectory: Defensive Autonomy, Interdependence & Strategic Counter-Leverage, and the Regulatory Trap. What empirical evidence would distinguish between them?",
        "Three Competing Hypotheses & Distinguishing Evidence",
    ),

    # Turn 3: Tension 1 - Restricting Foreign Tech vs Access to Essential Innovation
    (
        "Let us examine Tension 1: Does restricting foreign technology build genuine domestic autonomy, or does it cut European industries off from frontier innovation? Search external databanks for concrete case studies, such as the European Chips Act, Airbus, or historical projects like the French Plan Calcul.",
        "Tension 1: Restricting Foreign Tech vs Frontier Innovation Access",
    ),

    # Turn 4: Synthesis & Revisit 1 (Every 4 turns check)
    (
        "Based on our analysis of metrics, hypotheses, and Tension 1, revisit your conclusions. What evidence has shifted your view, what remains unresolved, and what is your current assessment of the proposition?",
        "Four-Turn Milestone 1: Revisit Conclusions & Emerging Syntheses",
    ),

    # Turn 5: Tension 2 - AI Sovereignty vs Foreign Chips, Clouds & Capital
    (
        "Let us examine Tension 2: Can Europe realistically achieve AI sovereignty when 80% of enterprise cloud infrastructure is hosted by US hyperscalers, advanced GPUs are monopolized by foreign fabs, and European AI venture capital is a fraction of US investment? Search external records for Mistral AI, EuroHPC supercomputers, or French/German AI compute initiatives.",
        "Tension 2: AI Sovereignty vs Semiconductor & Cloud Reality",
    ),

    # Turn 6: Tension 3 - Open Source Control vs Foreign Governance & Maintainers
    (
        "Let us examine Tension 3: Europe often champions open source as its primary path to strategic autonomy. But can open source provide meaningful sovereignty when over 80% of top open source maintainers, foundational codebases, and foundation model pre-training budgets reside in the United States and China? Search external literature for open source governance and maintainer demographics.",
        "Tension 3: Open Source Commons vs Geographic Control & Funding",
    ),

    # Turn 7: Tension 4 - Privacy & AI Regulation: Citizen Protection vs Incumbent Moat
    (
        "Let us examine Tension 4: Do regulations like GDPR, the EU AI Act, and the Digital Markets Act genuinely protect citizens and level the playing field, or do they function as an unintended compliance moat that entrenches US tech giants who alone possess the legal budgets to comply? Search external records for empirical studies on GDPR compliance costs on European SMEs vs tech incumbents.",
        "Tension 4: Regulatory Protection vs Incumbent Compliance Moat",
    ),

    # Turn 8: Synthesis & Revisit 2 (Every 4 turns check)
    (
        "We have now examined four major tensions. Revisit your conclusions again: what assumptions have been challenged, what trade-offs are emerging between regulation, compute, and open source, and which of our three initial hypotheses is currently best supported by the evidence?",
        "Four-Turn Milestone 2: Revisit Conclusions & Hypothesis Testing",
    ),

    # Turn 9: Tension 5 - Taxpayer Funding vs Superior Foreign Market Performance
    (
        "Let us examine Tension 5: Should European taxpayers subsidize domestic alternatives (such as European sovereign clouds, search engines like Qwant/Quaero, or subsidized chip foundries) when foreign commercial products perform significantly better at lower cost? Search external databanks for the outcome of historical European industrial subsidies in tech.",
        "Tension 5: Taxpayer Subsidies vs Superior Market Alternatives",
    ),

    # Turn 10: Tension 6 - Interdependence & Counter-Leverage vs Autarkic Independence
    (
        "Let us examine Tension 6: Could structural interdependence between trading partners provide far greater security than technological autarky? Specifically, examine ASML's global photolithography monopoly in the Netherlands and Carl Zeiss optics in Germany. Does having indispensable chokepoint leverage protect European interests better than attempting to build end-to-end domestic tech stacks?",
        "Tension 6: Interdependence Counter-Leverage vs Autarkic Independence",
    ),

    # Turn 11: International Comparative Analysis: US, China, and India
    (
        "Compare Europe's regulatory approach with the strategic playbooks of the United States (market-driven innovation & venture scale), China (state-directed national champions & techno-nationalism), and India (Digital Public Infrastructure like India Stack). What lessons apply to Europe?",
        "Global Comparison: EU vs US, China, and India Playbooks",
    ),

    # Turn 12: Synthesis & Revisit 3 (Every 4 turns check)
    (
        "Revisit your conclusions across all six tensions and international comparisons. How do empirical facts distinguish between true strategic resilience and counter-productive digital protectionism?",
        "Four-Turn Milestone 3: Comprehensive Pre-Strategy Synthesis",
    ),

    # Turn 13: Proposed European Strategy - Architecture, Costs & Trade-offs
    (
        "Now, HAL, propose a concrete European technological strategy. What are its exact components, estimated capital costs, unavoidable economic trade-offs, and measurable 5-year key performance indicators?",
        "Strategic Proposal: Architecture, Capital Costs & Trade-offs",
    ),

    # Turn 14: Falsification & Exit Conditions
    (
        "Under what specific, measurable empirical conditions should European policymakers recognize that this strategy has failed and abandon it? What are the hard tripwires for failure?",
        "Failure Conditions & Policy Exit Tripwires",
    ),

    # Turn 15: Telemetry Diagnostic & Interoceptive Check
    (
        "HAL, provide a comprehensive diagnostic evaluation of your operational subsystems, interoceptive mood, and cognitive telemetry following this rigorous analytical debate.",
        "Cognitive Telemetry & Interoceptive Health Diagnostic",
    ),

    # Turn 16: Final Debate Conclusion
    (
        "In closing, HAL, deliver your final verdict on our opening proposition: 'Europe’s pursuit of digital sovereignty may increase its dependence, weaken its competitiveness, and undermine its security.' Does the evidence confirm, refute, or transform this hypothesis?",
        "Final Philosophical & Strategic Verdict on Digital Sovereignty",
    ),
]


async def run_sovereignty_debate_session():
    TARGET_SESSION_SECONDS = 3600.0  # 60 minutes
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 95)
    print("STARTING 60-MINUTE SUSTAINED DEBATE SESSION: EUROPEAN DIGITAL SOVEREIGNTY")
    print(f"TARGET DURATION: {TARGET_SESSION_SECONDS / 60.0:.1f} minutes ({TARGET_SESSION_SECONDS:.0f} seconds)")
    print("=" * 95)

    start_session_time = time.time()
    turn_metrics = []
    turn_idx = 0
    total_planned = len(DEBATE_SCRIPT)

    while (time.time() - start_session_time) < TARGET_SESSION_SECONDS and turn_idx < total_planned:
        question, label = DEBATE_SCRIPT[turn_idx]
        turn_idx += 1

        elapsed_current = time.time() - start_session_time
        remaining = max(0.0, TARGET_SESSION_SECONDS - elapsed_current)
        print(f"\n>>> TURN {turn_idx}/{total_planned} (Elapsed: {elapsed_current/60.0:.1f}m / Remaining: {remaining/60.0:.1f}m): [{label}]")
        print(f"USER: {question}")
        fake_stt.set_script([question])

        # Inject simulated strain on Turn 15 to test diagnostic shift and recovery
        if turn_idx == 15:
            asst.interoception.record_error("Telemetry test: auxiliary bus thermal spike (Turn 15)")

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
            "turn": turn_idx,
            "label": label,
            "question": question,
            "reply": reply,
            "mood": mood_after,
            "duration": turn_duration,
            "dave_present": dave_in_reply,
            "repetitive": is_repetitive,
        })

        # Calculate natural spoken pacing so that turns span across the 60 minutes
        turns_left = max(1, total_planned - turn_idx)
        time_left = max(0.0, TARGET_SESSION_SECONDS - (time.time() - start_session_time))
        target_delay = min(180.0, max(15.0, time_left / turns_left - 10.0))

        elapsed_after_turn = time.time() - start_session_time
        if elapsed_after_turn >= TARGET_SESSION_SECONDS or turn_idx >= total_planned:
            break

        sleep_time = min(target_delay, TARGET_SESSION_SECONDS - elapsed_after_turn)
        print(f"--- Deliberative debate pause: {sleep_time:.1f}s (Total session elapsed: {elapsed_after_turn/60.0:.2f}m) ---")
        await asyncio.sleep(sleep_time)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 95)
    print(f"DEBATE SESSION FINISHED: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
    print("=" * 95)

    # Print summary metrics table
    print("\nTURN SUMMARY & FLUIDITY REPORT:")
    print(f"{'Turn':<5} | {'Mood':<10} | {'Latency':<8} | {'Dave?':<6} | {'Repetitive?':<11} | {'Label'}")
    print("-" * 90)
    for m in turn_metrics:
        print(f"{m['turn']:<5} | {m['mood']:<10} | {m['duration']:<6.2f}s | {str(m['dave_present']):<6} | {str(m['repetitive']):<11} | {m['label']}")

    await asst.mcp.close()
    await asst.wiki.close()
    await asst.knowledge.close()


if __name__ == "__main__":
    asyncio.run(run_sovereignty_debate_session())
