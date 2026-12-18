"""Test and benchmark scenarios for 10-session dialogue campaign on HAL 9000.

Session structure:
Sessions 1-5: All user turns strictly < 20 words.
1. Ubuntu, Linux troubleshooting, Intel GPU inference and local AI.
2. Wingfoil: technique, light-wind sessions, equipment and progression.
3. Meditation, attention, consciousness and scientific evidence.
4. Open-source robotics, ROS and edge AI architectures.
5. Family travel, scuba diving and practical holiday planning.

Sessions 6-10: Alternate short turns (< 10 words) with longer turns (25-35 words).
6. Canonical product strategy, sovereignty and enterprise value propositions.
7. OpenStack, Ceph, OVN, K8s, Kubeflow and resilient multi-site infrastructure.
8. AI agents: memory, curiosity, reflection and evidence-based learning.
9. Product leadership, mentoring, hiring and constructive feedback.
10. Mathematics, physics and water dynamics, connecting theory to water sports.

Each session contains at least 50 user turns, coherent follow-ups, corrections,
references to earlier turns, and at least two research requests.
"""

# Let us verify word counts programmatically for all sessions
