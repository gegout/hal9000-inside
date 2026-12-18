"""Long 60-minute dialogue session with HAL 9000 on the Future of Open Source Software, Canonical, Red Hat, and the Enterprise AI Landscape.

Monitors interaction fluidity, latency, tool execution, anti-looping, mood dynamics,
constructive dialogue progression, and search reporting across enterprise open source economics,
distribution strategies, container platforms, edge/IoT ecosystems, and AI infrastructure.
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
    # Phase 1: Historical Foundations and Commercial Open Source Models (Turns 1-5)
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

    # Phase 2: Packaging Architectures, System Management, and Ecosystem Friction (Turns 6-10)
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

    # Phase 3: Cloud Native, Kubernetes, and Container Orchestration (Turns 11-15)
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

    # Phase 4: The AI Era, LLM Tooling, and Data Science Workstations (Turns 16-20)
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

    # Phase 5: Edge Computing, Automotive, IoT, and Sovereign Clouds (Turns 21-25)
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

    # Phase 6: Licensing Battles, Open Source Sustainability, and Superintelligence (Turns 26-30)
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
]


async def run_canonical_redhat_dialogue():
    cfg = load_config()
    fake_stt = FakeSTT()
    fake_tts = FakeTTS()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=fake_tts)

    await asst.mcp.connect_all()

    print("\n" + "=" * 90)
    print("STARTING 60-MINUTE COMPREHENSIVE DIALOGUE SESSION: CANONICAL, RED HAT & OPEN SOURCE FUTURE")
    print("=" * 90)
    start_session_time = time.time()

    turn_metrics = []

    for idx, (question, label) in enumerate(QUESTIONS_AND_FOLLOWUPS, 1):
        print(f"\n>>> TURN {idx}/{len(QUESTIONS_AND_FOLLOWUPS)}: [{label}]")
        print(f"USER: {question}")
        fake_stt.set_script([question])

        # Interoception check before turn
        mood_before = getattr(asst, "current_mood", asst.interoception.compute_mood())

        # Inject simulated strain on Turn 29 to verify low-mood behavioral shift and recovery
        if idx == 29:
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
        await asyncio.sleep(6.0)

    total_duration = time.time() - start_session_time
    print("\n" + "=" * 90)
    print(f"SESSION FINISHED: {len(turn_metrics)} turns in {total_duration:.1f}s ({total_duration/60.0:.2f} minutes)")
    print("=" * 90)

    # Print summary metrics table
    print("\nTURN SUMMARY & FLUIDITY REPORT:")
    print(f"{'Turn':<5} | {'Mood':<10} | {'Latency':<8} | {'Dave?':<6} | {'Repetitive?':<11} | {'Label'}")
    print("-" * 85)
    for m in turn_metrics:
        print(f"{m['turn']:<5} | {m['mood']:<10} | {m['duration']:<6.2f}s | {str(m['dave_present']):<6} | {str(m['repetitive']):<11} | {m['label']}")

    await asst.mcp.close()
    await asst.wiki.close()
    await asst.knowledge.close()


if __name__ == "__main__":
    asyncio.run(run_canonical_redhat_dialogue())
