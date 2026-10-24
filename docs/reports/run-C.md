# Run C Gate Report (Stages 10–12)

## 1. Executive Summary
Run C (Stages 10–12) validated and hardened `hal9000-inside` (`v0.5.0`) across a three-split synthetic Cédric persona corpus, five independent live soak sessions (each exceeding 5 real minutes and 16+ user turns), and rebuilt/smoke-tested executable and snap artifacts.

- **Stage 10 Synthetic Cédric Corpus**:
  - Corpus file: [`tests/fixtures/cedric_synthetic_corpus.json`](file:///home/cgegout/projects/hal9000-inside/tests/fixtures/cedric_synthetic_corpus.json)
  - Regression test: [`tests/test_cedric_corpus.py`](file:///home/cgegout/projects/hal9000-inside/tests/test_cedric_corpus.py) (`2 passed`)
  - Splits: Separated `development` (`8` items), `validation` (`8` items), and `held_out` (`8` items) covering all 8 recurring Cédric domains (`Linux/System76/Ubuntu/Snap`, `AI/local inference`, `robotics/edge compute`, `wingfoil`, `diving`, `meditation`, `executive product leadership`, and `conversational repair/conciseness/memory governance`).
  - Zero prompt rules or hardcoded patterns were tuned on the `held_out` split.
- **Stage 11 Live 5-Session Validation Campaign**:
  - Runner: [`campaigns/edge_case_sessions/run_smollm3_5_live_sessions.py`](file:///home/cgegout/projects/hal9000-inside/campaigns/edge_case_sessions/run_smollm3_5_live_sessions.py)
  - Campaign summary JSON: [`artifacts/live_sessions/campaign_summary.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/live_sessions/campaign_summary.json)
  - Total active campaign duration: **`1570.87s` (`26.18 minutes`)** across **`81` completed user turns** and **`52` remote second-thought calls**.
  - Quality gate violations across all 5 sessions: **`0`**.
- **Stage 11 Physical Audio Checklist**:
  - Documented in [`docs/reports/manual-audio-checklist.md`](file:///home/cgegout/projects/hal9000-inside/docs/reports/manual-audio-checklist.md) (explicitly marked `NOT PERFORMED` for physical microphone/speaker loop checks).
- **Stage 12 Version Bump & Artifact Rebuild**:
  - Bumped version from `0.4.10` to **`0.5.0`** across [`pyproject.toml`](file:///home/cgegout/projects/hal9000-inside/pyproject.toml), [`hal9000_inside/__init__.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/__init__.py), [`snapcraft.yaml`](file:///home/cgegout/projects/hal9000-inside/snapcraft.yaml), and [`snap_root/meta/snap.yaml`](file:///home/cgegout/projects/hal9000-inside/snap_root/meta/snap.yaml).
  - Full regression suite: **`141 passed, 3 skipped`**.

---

## 2. Five Live Edge-Case Sessions Summary

| Session | Scenario & Focus | Engine | Cold Start (ms) | Duration (s) | Turns | Remote Calls | Superseded / Cancelled | Median LLM (ms) | p95 LLM (ms) | Recorded WAV Output | Gate Violations | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Session 1** | Short-Term Context & Conversational Repair (`Cancun -> Cancale` diving) | `intel-gpu` | `1789.2` | `304.50` | `17` | `10` | `9` | `3066.6` | `4763.5` | `session_1_output.wav` (`9.37 MB`) | `0` | **PASS** |
| **Session 2** | Long-Term Memory, Corrections & Restart (System76 Intel-only local inference) | `intel-gpu` | `2056.1` | `304.58` | `16` | `10` | `8` | `3160.1` | `3668.9` | `session_2_output.wav` (`9.34 MB`) | `0` | **PASS** |
| **Session 3** | Deep Research & Truthful Follow-Through (`Btrfs vs ZFS` + HTTP 503 failure injection) | `intel-gpu` | `2043.0` | `307.14` | `16` | `10` | `10` | `3855.4` | `4758.8` | `session_3_output.wav` (`12.44 MB`) | `0` | **PASS** |
| **Session 4** | Parallel Generation, Interruptions & Recovery (`ROS 2`, `PREEMPT_RT`, remote outage/recovery) | `intel-gpu` | `2044.5` | `306.35` | `16` | `10` | `4` | `3100.8` | `4793.9` | `session_4_output.wav` (`10.10 MB`) | `0` | **PASS** |
| **Session 5** | Sustained Naturalness & Resource Contention (Wingfoil, Meditation, Qdrant HNSW, Leadership) | `intel-cpu` | `1531.8` | `348.30` | `16` | `12` | `6` | `6336.0` | `7683.8` | `session_5_output.wav` (`13.26 MB`) | `0` | **PASS** |

---

## 3. Observability & Hard Gate Verification Across All 81 Live Turns

1. **Non-Reasoning Contract (`0` `<think>` leaks)**:
   - Verified across all `81` live turns that `SmolLM3-3B` running under supervised `llama-server` (`--reasoning-budget 0 --reasoning-format none` + `/no_think` in system prompt) emitted zero `<think>` or `</think>` blocks into spoken output or stored dialogue history.
2. **Bounded Context Summaries (`<= 64` SmolLM3 tokens)**:
   - `local_context` token count across all 81 turns: min `21` tokens, median `35` tokens, max `53` tokens (strictly $\le 64$ tokens).
   - `remote_context` token count across all 81 turns: min `8` tokens, median `13` tokens, max `15` tokens (strictly $\le 64$ tokens).
3. **Remote Call Gate Policy (`>= 30s` Cadence & Single-Flight Lock)**:
   - Across `52` remote second-thought calls and `37` newest-turn slot replacements, the minimum observed interval between any two remote call starts was `>= 30.00s` (`0` cadence violations) and maximum concurrent in-flight remote calls was `1`.
   - Stale spoken follow-ups whose originating turn had been superseded by a newer user turn were automatically suppressed from speech while still updating `<remote_context>`.
4. **Memory Mutation & Truthful Research Ledger**:
   - In Session 2, explicit corrections (`SmolLM2 -> SmolLM3`) and explicit forgetting (`forget temporary benchmark note`) immediately updated both SQLite/Qdrant memory and `<local_context>` / `<remote_context>` snapshots.
   - In Session 3, both live Wikipedia/Knowledge retrieval (`Btrfs` vs `ZFS`) and injected `HTTP 503 Service Unavailable` failures were recorded truthfully in `TaskLedger` without false completion claims or fabricated URLs.
5. **Event-Loop Responsiveness & Resource Stability**:
   - Event-loop lag remained `0.08 ms – 0.17 ms` throughout all five sessions.
   - Process RSS stabilized around `1.20 GB – 1.39 GB` without unbounded memory growth.
