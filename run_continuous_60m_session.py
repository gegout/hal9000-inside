"""True 60-Minute Continuous Dialogue Session with HAL 9000.

Topic: The Future of Open Source Software, Canonical vs. Red Hat, and the Enterprise AI Landscape.
Monitors: Interaction fluidity, latency, tool execution, anti-looping, mood dynamics,
constructive dialogue progression, and search reporting continuously over a 3600-second window.
"""

import asyncio
import os
import sys
import time
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

THEMATIC_DIALOGUE_BANK = [
    # Phase 1: Commercial Foundations and Distro Economics
    (
        "Hello HAL. As we examine enterprise open source, what were the fundamental economic models pioneered by Red Hat and Canonical that proved open source could be commercially sustainable?",
        "Commercial open source business models: Red Hat vs Canonical",
    ),
    (
        "Please search Wikipedia or external records for Red Hat's corporate history and its acquisition by IBM in 2019.",
        "External search: Red Hat IBM acquisition",
    ),
    (
        "How did Canonical's launch of Ubuntu in 2004 fundamentally disrupt the Debian and enterprise Linux desktop and server ecosystem?",
        "Ubuntu disruption of Debian and enterprise Linux",
    ),
    (
        "Please search external records for Canonical's financial milestones and Mark Shuttleworth's strategy regarding Ubuntu Pro and long-term enterprise support.",
        "External search: Canonical financial model & Ubuntu Pro",
    ),
    (
        "Compare Red Hat Enterprise Linux (RHEL) subscription model with Canonical's Ubuntu Pro model. How do their pricing structures and enterprise support guarantees differentiate them?",
        "RHEL subscriptions vs Ubuntu Pro economics",
    ),

    # Phase 2: Packaging Architectures, Sandboxing, and System Management
    (
        "Packaging formats have been a major competitive battlefield. What are the architectural trade-offs between Canonical's Snap packages and the Flatpak/RPM ecosystem favored by Red Hat?",
        "Snap vs Flatpak/RPM architectural trade-offs",
    ),
    (
        "Search online databanks for Canonical's Snapcraft ecosystem, confinement mechanisms using AppArmor, and adoption across desktop and IoT devices.",
        "External search: Snapcraft AppArmor confinement & IoT",
    ),
    (
        "In 2023, Red Hat restricted public access to RHEL source code behind the Red Hat Customer Portal, impacting downstream distributions like Rocky Linux and AlmaLinux. How do you assess the strategic rationale and the open source community fallout?",
        "RHEL git.centos.org restriction & downstream distro impact",
    ),
    (
        "Please search external news and community records for the formation of the Open Enterprise Linux Association (OpenELA) by CIQ, Oracle, and SUSE in response to Red Hat's decision.",
        "External search: OpenELA formation & RHEL compatibility",
    ),
    (
        "How has Canonical positioned Ubuntu and its LTS releases to attract enterprises looking for stability amid the turbulence surrounding CentOS and RHEL downstream derivatives?",
        "Ubuntu LTS positioning post-CentOS turbulence",
    ),

    # Phase 3: Cloud Native, Kubernetes, and Container Orchestration
    (
        "In cloud native computing, Red Hat anchored its business on OpenShift, while Canonical developed MicroK8s and Charmed Kubernetes. How do these two strategies compete in the enterprise market?",
        "Red Hat OpenShift vs Canonical Charmed Kubernetes / MicroK8s",
    ),
    (
        "Search Wikipedia or CNCF records for Red Hat OpenShift's architecture, its integration of Kubernetes, and enterprise market share.",
        "External search: OpenShift architecture & CNCF positioning",
    ),
    (
        "Canonical places strong emphasis on lightweight Kubernetes for edge computing, developer workstations, and IoT with MicroK8s. How does this compare with Red Hat's Device Edge and MicroShift?",
        "Edge Kubernetes: MicroK8s vs Red Hat MicroShift",
    ),
    (
        "Search external records for Canonical's Juju and Charmed Operators framework for automated application lifecycle management on multi-cloud environments.",
        "External search: Canonical Juju & Charmed Operators",
    ),
    (
        "From an enterprise IT executive's perspective, what are the Total Cost of Ownership (TCO) considerations when choosing between a full OpenShift platform and an Ubuntu-based Kubernetes stack?",
        "Enterprise TCO: OpenShift vs Ubuntu cloud-native stack",
    ),

    # Phase 4: Enterprise AI, MLOps, and Developer Workstations
    (
        "As we enter the generative AI and enterprise machine learning era, how are Red Hat and Canonical adapting their operating systems and platforms to support AI workloads?",
        "OS-level adaptations for enterprise AI: Red Hat vs Canonical",
    ),
    (
        "Please search external records for Red Hat's Enterprise AI initiatives, including Red Hat OpenShift AI (RHOAI) and InstructLab for collaborative LLM alignment.",
        "External search: Red Hat OpenShift AI & InstructLab",
    ),
    (
        "Canonical has partnered closely with NVIDIA to optimize Ubuntu for DGX systems, workstation AI development, and certified CUDA drivers. What competitive advantage does this give Canonical in developer adoption?",
        "Canonical NVIDIA DGX partnership & Ubuntu AI workstation dominance",
    ),
    (
        "Search online databanks for Canonical's Charmed Kubeflow and MLOps solutions for open source AI pipelines across hybrid cloud.",
        "External search: Canonical Charmed Kubeflow & MLOps",
    ),
    (
        "How does Red Hat's InstructLab approach of synthetic data generation and taxonomy-driven alignment compare to Canonical's multi-cloud MLOps tooling in helping enterprises fine-tune open models?",
        "InstructLab vs Charmed Kubeflow for enterprise AI tuning",
    ),

    # Phase 5: Edge Computing, Automotive, IoT, and Sovereign Clouds
    (
        "Both companies see massive growth potential in embedded systems and automotive. How does Ubuntu Core with transactional updates compare to Red Hat In-Vehicle Operating System?",
        "Ubuntu Core vs Red Hat In-Vehicle OS for automotive & IoT",
    ),
    (
        "Please search Wikipedia or industry records for Ubuntu Core's use of snaps, read-only root filesystems, and atomic rollback for mission-critical appliances.",
        "External search: Ubuntu Core atomic updates & security",
    ),
    (
        "In Europe and globally, the demand for digital sovereignty and sovereign clouds is surging. How do Red Hat (under IBM) and Canonical (headquartered in the UK) position themselves to meet European digital sovereignty criteria?",
        "Digital sovereignty: European cloud initiatives & vendor independence",
    ),
    (
        "Search external records for the Gaia-X initiative and the role of open source Linux platforms in European sovereign cloud architectures.",
        "External search: Gaia-X & open source sovereign cloud",
    ),
    (
        "What are the strategic vulnerabilities for Canonical and Red Hat if hyperscalers like AWS, Microsoft Azure, and Google Cloud increasingly build custom in-house Linux distributions like Amazon Linux or Azure Linux?",
        "Hyperscaler in-house Linux distros vs commercial vendors",
    ),

    # Phase 6: Licensing Battles, Digital Commons, and AI Superintelligence
    (
        "We have seen several open source companies switch to non-OSI licenses like BSL or SSPL (e.g., Redis, Elastic, HashiCorp). How do Red Hat and Canonical maintain their commitment to pure open source while protecting their software from cloud provider exploitation?",
        "License shifts (BSL/SSPL) and commercial open source stewardship",
    ),
    (
        "Please search external records for the Linux Foundation's OpenTofu and Valkey projects formed in response to HashiCorp Terraform and Redis licensing changes.",
        "External search: OpenTofu & Valkey community forks",
    ),
    (
        "If autonomous AI agents and potential artificial superintelligence eventually handle 90% of system administration, kernel patch development, and security auditing, how will that reshape the value proposition of enterprise Linux support subscriptions?",
        "AI agents automating sysadmin & Linux kernel maintenance",
    ),
    (
        "HAL, can you provide a comprehensive diagnostic evaluation of your operational subsystems, interoceptive mood, and cognitive telemetry?",
        "Diagnostic telemetry & interoceptive mood evaluation",
    ),
    (
        "In conclusion, HAL, synthesize a forward-looking, constructive perspective on how the competition between Canonical and Red Hat ultimately benefits the global open source commons and the future of human computing.",
        "Constructive synthesis on Canonical, Red Hat, and computing future",
    ),

    # Phase 7: Deep Follow-ups and Extended Explorations (for extended multi-round analysis)
    (
        "Looking deeper into container security, how do AppArmor profiles configured in Ubuntu compare with SELinux policies enforced by Red Hat in production environments?",
        "Deep technical comparison: AppArmor vs SELinux",
    ),
    (
        "Search external records for SELinux design history and NSA contributions to Linux kernel security.",
        "External search: SELinux history & architecture",
    ),
    (
        "How do Red Hat and Canonical handle hardware certification for telco and 5G network equipment, particularly real-time kernels and DPDK acceleration?",
        "Telco & 5G infrastructure: Real-time kernels and DPDK",
    ),
    (
        "Search online databanks for Ubuntu Real-Time Kernel support and its use in industrial automation and robotics.",
        "External search: Ubuntu Real-Time Kernel & robotics",
    ),
    (
        "With both companies developing extensive partner ecosystems, which vendor has better cultivated ISV (Independent Software Vendor) certifications across enterprise databases and ERPs like SAP and Oracle?",
        "ISV ecosystem & enterprise certifications (SAP, Oracle)",
    ),
    (
        "Search external records for SAP HANA certification on Red Hat Enterprise Linux and SUSE Linux Enterprise Server.",
        "External search: SAP HANA Linux certifications",
    ),
    (
        "How is the rise of WebAssembly (Wasm) and micro-VMs like Firecracker challenging traditional container runtimes supported by Red Hat and Canonical?",
        "WebAssembly & Firecracker micro-VM disruption",
    ),
    (
        "If community trust is the ultimate currency of open source, how can Canonical and Red Hat balance shareholder demands with genuine open source reciprocity?",
        "Community trust vs shareholder returns in commercial open source",
    ),
    (
        "HAL, after this comprehensive analysis, what is your updated interoceptive assessment of your internal cognition and dialogue fluidity?",
        "Extended dialogue telemetry check",
    ),
    (
        "What final advice would you give to an enterprise CTO choosing an operating system and AI platform strategy for the next decade?",
        "CTO strategic roadmap for the AI & open source decade",
    ),
]


async def run_continuous_60m_dialogue():
    TARGET_SESSION_SECONDS = 3600.0  # Exactly 60 minutes
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 95)
    print("STARTING TRUE 60-MINUTE CONTINUOUS DIALOGUE SESSION: CANONICAL, RED HAT & THE OPEN SOURCE FUTURE")
    print(f"TARGET DURATION: {TARGET_SESSION_SECONDS / 60.0:.1f} minutes ({TARGET_SESSION_SECONDS:.0f} seconds)")
    print("=" * 95)

    start_session_time = time.time()
    turn_metrics = []
    turn_idx = 0
    bank_len = len(THEMATIC_DIALOGUE_BANK)

    while (time.time() - start_session_time) < TARGET_SESSION_SECONDS:
        turn_idx += 1
        bank_item = THEMATIC_DIALOGUE_BANK[(turn_idx - 1) % bank_len]
        cycle_num = ((turn_idx - 1) // bank_len) + 1
        
        # Add dynamic framing if cycling through questions for extended dialogue
        if cycle_num > 1:
            question = f"Following up on our earlier analysis from round {cycle_num - 1}: {bank_item[0]}"
            label = f"[R{cycle_num}] {bank_item[1]}"
        else:
            question = bank_item[0]
            label = bank_item[1]

        elapsed_current = time.time() - start_session_time
        remaining = max(0.0, TARGET_SESSION_SECONDS - elapsed_current)
        print(f"\n>>> TURN {turn_idx} (Elapsed: {elapsed_current/60.0:.1f}m / Remaining: {remaining/60.0:.1f}m): [{label}]")
        print(f"USER: {question}")
        fake_stt.set_script([question])

        # Inject simulated strain periodically (e.g. at Turn 20 and Turn 50) to verify low-mood behavioral shift and recovery
        if turn_idx in (20, 50):
            asst.interoception.record_error(f"Auxiliary cognitive bus thermal spike (Turn {turn_idx})")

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

        # Anti-looping check against history (within recent 5 turns)
        is_repetitive = False
        for past_m in turn_metrics[-5:]:
            if past_m["reply"] == reply:
                is_repetitive = True
                print(">>> [ALERT] Detected exact repetitive response across recent turns!")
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

        # Estimate spoken duration based on natural speaking rate (~150 words per minute / 2.5 words per sec)
        word_count = len(reply.split())
        natural_spoken_delay = max(4.0, min(18.0, word_count / 2.5))
        
        # Check time before sleeping
        elapsed_after_turn = time.time() - start_session_time
        if elapsed_after_turn >= TARGET_SESSION_SECONDS:
            print(f"--- 60-Minute target reached ({elapsed_after_turn/60.0:.2f}m). Concluding session. ---")
            break

        sleep_time = min(natural_spoken_delay, TARGET_SESSION_SECONDS - elapsed_after_turn)
        print(f"--- Spoken pacing pause: {sleep_time:.1f}s (Total session elapsed: {elapsed_after_turn/60.0:.2f}m) ---")
        await asyncio.sleep(sleep_time)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 95)
    print(f"60-MINUTE SESSION COMPLETE: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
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
    asyncio.run(run_continuous_60m_dialogue())
