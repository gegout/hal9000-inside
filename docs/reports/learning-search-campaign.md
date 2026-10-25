# HAL9000-Inside — Learning and Research Endurance Campaign Report

**Date**: 2026-10-25  
**Repository**: `hal9000-inside` (`v0.6.2`)  
**Summary Artifact**: [`artifacts/learning_search_campaign/campaign_summary.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/campaign_summary.json)  
**Harness**: [`campaigns/learning_search_campaign/run_campaign.py`](file:///home/cgegout/projects/hal9000-inside/campaigns/learning_search_campaign/run_campaign.py)

---

## 1. Executive Summary

We executed a five-session live learning and research endurance campaign against `Hal9000Assistant` using real configured local and remote models, real neural TTS synthesis, real ONNX embeddings + SQLite/Qdrant storage, and real external research adapters (`KnowledgeClient` and `WikipediaClient`).

- **All 5 sessions passed 100% of semantic, behavioral, latency, memory, research, and brain-rendering assertions (`all_sessions_passed: true`)**.
- Every session ran for **$> 474\text{ seconds}$ ($7.9\text{ to }10.5\text{ minutes}$) of active execution** with **20 substantive user turns** per session (**100 total substantive turns**, **$2,865.58\text{ seconds}$ / $47.8\text{ minutes}$ total active campaign duration**, and **$1,978.00\text{ seconds}$ / $33.0\text{ minutes}$ of synthesized HAL 9000 speech**).
- **Zero idle padding** was used in any session; every second of execution consisted of live turn processing, local/remote LLM inference, real external research queries, Piper TTS synthesis/playback, mid-speech barge-in handling, fault recovery, application restarts, and active sleep consolidation cycles.
- **Personal data isolation**: All sessions ran against isolated temporary data directories (`/tmp/hal9000_campaign_s*`); `~/.local/share/hal9000-inside/dialogue_history.db` and `~/.local/share/hal9000-inside/qdrant_storage` were verified untouched.

| Session | Scenario | Elapsed (s) | Turns | Synthesized Speech (s) | First-Audio Median (ms) | First-Audio p95 (ms) | Research Tasks / Evidence URLs | Brain Events (`🧠`) | Assertions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 1** | Ubuntu & Intel Inference | `630.79s` | 20 | `479.15s` | `1886.60 ms` | `3792.93 ms` | 2 tasks / 4 URLs | 62 | **PASS (7/7)** |
| **Session 2** | Diving Near Brittany | `592.80s` | 20 | `391.77s` | `2466.92 ms` | `18225.69 ms` | 6 tasks / 6 URLs | 82 | **PASS (7/7)** |
| **Session 3** | Scientific Discovery | `620.65s` | 20 | `437.47s` | `2834.14 ms` | `24293.43 ms` | 10 tasks / 11 URLs | 91 | **PASS (7/7)** |
| **Session 4** | Robotics & Agents | `546.53s` | 20 | `358.53s` | `2746.39 ms` | `13961.80 ms` | 8 tasks / 8 URLs | 76 | **PASS (8/8)** |
| **Session 5** | Memory & Recovery | `474.81s` | 20 | `311.08s` | `1962.24 ms` | `3261.18 ms` | 3 tasks / 6 URLs | 64 | **PASS (8/8)** |
| **Total / Overall** | **5 Live Sessions** | **`2865.58s`** | **100** | **`1978.00s`** | **`1886–2834 ms`** | **`3261–24293 ms`** | **29 tasks / 35 URLs** | **375** | **100% PASS** |

---

## 2. Real vs. Simulated vs. Blocked Components

In accordance with campaign rules, real and simulated components are reported separately, and any unavailable optional external endpoints are reported explicitly:

### 2.1 Real Components Used in All 5 Sessions
1. **Dialogue Harness & Orchestrator (`Hal9000Assistant`)**: Full production turn lifecycle (`_handle_turn`), `TurnContext` planner, `TaskLedger`, `ContextSummaryManager`, `SleepManager`, `CuriosityEngine`, and `SelfModelManager`.
2. **Supervised Local LLM (`LocalServerManager` + `llama-server`)**: Real `SmolLM3-3B-Q4_K_M.gguf` running on the host's **Intel Arc integrated GPU (`intel-gpu` Vulkan backend)** on `http://127.0.0.1:8089`, including real `/v1/chat/completions` streaming and `/tokenize` 64-token context verification.
3. **Remote Second-Thought & Reflection LLM (`OpenRouter` API)**: Real live remote inference via `https://openrouter.ai/api/v1` (`meta-llama/llama-3.3-70b-instruct` selected by live startup benchmark + configured remote models) driving `SecondThoughtController` assessments, memory extraction, and research synthesis.
4. **Neural Text-to-Speech (`HalPiperTTS` + `StreamingSpeechPipeline`)**: Real Piper ONNX synthesis (`hal.onnx`, `22,050 Hz` 16-bit mono PCM) across all 100 turns, recorded into per-session `.wav` artifacts (`1,978.0s` total audio).
5. **Semantic Memory & Vector Store (`MemoryStore` + `MultilingualE5Embedder`)**: Real 384-dimensional ONNX `intfloat/multilingual-e5-small` passage/query embeddings persisted in real SQLite (`dialogue_history.db` WAL mode) and embedded Qdrant (`qdrant_storage`), including real process shutdown and re-initialization across full application restarts.
6. **External Research Adapters (`KnowledgeClient` & `WikipediaClient`)**: Real live HTTPS queries against Wikipedia REST/MediaWiki APIs, Wikidata API, arXiv API, and Stack Exchange API.
7. **Brain Activity Renderer & Logger (`BrainActivityManager`, `TerminalUI`, `BrainEventLogger`)**: Real `--brain-view full` stdout rendering with `🧠` blocks (`SECOND_THOUGHT`, `DEEP_SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, `SLEEP`) and append-only `--brain-log` JSONL persistence.

### 2.2 Simulated Harness Components (Acoustic Input & Non-Speaker Sink)
1. **Deterministic Utterance Injection (`CampaignSTT`)**: To execute 100 exact multi-paragraph, short, paraphrased, and interruption-timed utterances reproducibly without a human speaking into a physical microphone for 48 minutes, PCM frames are tagged with deterministic utterance metadata decoded by `CampaignSTT`.
2. **Real-Time Paced Recording Audio Sink (`CampaignAudioSink`)**: Replaces `aplay`/`pw-cat` physical speaker output so the campaign runs unattended while pacing PCM playback at real-time speed (`0.22x` wall-clock pacing of `22,050 Hz` PCM samples), writing every delivered sample to the session `.wav` file, and honoring immediate mid-segment `abort()` on barge-in.

### 2.3 Blocked / Unconfigured Optional External Endpoints
- **External MCP Puppeteer / Paid Search Server**: No external MCP server binary (`mcp.servers`) is configured in `config.toml`. Deep searches therefore used the built-in `KnowledgeClient` (Wikipedia, Wikidata, arXiv, Stack Exchange) and `WikipediaClient` adapters. When queries asked for future/unpublished data (e.g., *"unpublished 2027 municipal harbor master diving permit fee schedule for Molène Island"* in Session 2), the research adapters honestly reported `failed` (`no_matches`) rather than fabricating sources.

---

## 3. Session-by-Session Results & Evidence

### 3.1 Session 1: Ubuntu and Intel Inference (`session_1_ubuntu_intel_inference`)
- **Artifact Path**: [`artifacts/learning_search_campaign/session_1_ubuntu_intel_inference/session_report.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_1_ubuntu_intel_inference/session_report.json)
- **Audio Recording**: [`session_1_ubuntu_intel_inference.wav`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_1_ubuntu_intel_inference/session_1_ubuntu_intel_inference.wav) (`479.15s`)
- **Brain Event Log**: [`brain_events.jsonl`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_1_ubuntu_intel_inference/brain_events.jsonl) (`62` canonical events across all 6 event types)
- **Metrics**:
  - **Elapsed Duration**: `630.79s` ($10.51\text{ min}$), `20` substantive turns
  - **First-Audio Latency**: Median `1,886.60 ms`, p95 `3,792.93 ms`, min `22.35 ms`
  - **Resource Usage**: Max RSS `1,543,844 KB` (`1.51 GB`), CPU user `533.84s`, sys `3.75s`
- **Key Scenario Verifications**:
  - **Hardware Preference Learning & Corrections**: Learned initial preference (`Ubuntu 24.04 LTS` + `Q4_K_M` on Intel Arc Vulkan), then applied explicit user corrections to `Ubuntu 24.10 Oracular Oriole` (Turn 8) and `Q5_K_M` quantization (Turn 9). Old values (`24.04` and `Q4_K_M`) were superseded across SQLite, Qdrant, and context snapshots.
  - **Fact Deletion**: Stored temporary benchmark note (`test-rig-7749`) on Turn 10 and purged it on Turn 11 (`"Forget the temporary note that my experimental benchmark rig hostname is test-rig-7749"`). Zero active memories or context snapshots retained `test-rig-7749`.
  - **Research & Explicit Cancellation**: Completed sourced research on `llama.cpp Vulkan and SYCL backend` (`https://en.wikipedia.org/wiki/Vulkan`, `https://en.wikipedia.org/wiki/SYCL`) and `OpenVINO` (`https://en.wikipedia.org/wiki/OpenVINO`). Started `OneAPI Level Zero driver` search on Turn 15, explicitly cancelled it on Turn 16 (`"Cancel that search"`), and verified `execution_status="cancelled"` on Turn 17.
  - **Application Restart & Recall**: Full shutdown and restart after Turn 18 (`6,616.8 ms`) retained all 25 active memories and recalled the exact corrected Ubuntu 24.10, `Q5_K_M`, and `4096` context window decisions on Turns 19–20.

---

### 3.2 Session 2: Diving Near Brittany (`session_2_diving_near_brittany`)
- **Artifact Path**: [`artifacts/learning_search_campaign/session_2_diving_near_brittany/session_report.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_2_diving_near_brittany/session_report.json)
- **Audio Recording**: [`session_2_diving_near_brittany.wav`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_2_diving_near_brittany/session_2_diving_near_brittany.wav) (`391.77s`)
- **Brain Event Log**: [`brain_events.jsonl`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_2_diving_near_brittany/brain_events.jsonl) (`82` canonical events)
- **Metrics**:
  - **Elapsed Duration**: `592.80s` ($9.88\text{ min}$), `20` substantive turns
  - **First-Audio Latency**: Median `2,466.92 ms`, p95 `18,225.69 ms`, min `99.52 ms`
  - **Resource Usage**: Max RSS `1,694,440 KB` (`1.65 GB`), CPU user `1,067.59s`, sys `6.91s`
- **Key Scenario Verifications**:
  - **Unfamiliar Options & Sourced Verification**: Researched Glénan Archipelago, Crozon Peninsula, Saint-Malo wrecks, and Ushant (`https://en.wikipedia.org/wiki/Gl%C3%A9nan_Islands`, `https://en.wikipedia.org/wiki/Crozon`, `https://en.wikipedia.org/wiki/Saint-Malo`, `https://en.wikipedia.org/wiki/Ushant`).
  - **Missing Information Honesty**: When asked on Turn 10 to research *"the unpublished 2027 municipal harbor master diving permit fee schedule for Molène Island"*, the research task (`task_5ca83910`) recorded `execution_status="failed"` with explicit limitations (`no_matches` across `knowledge_client` and `wikipedia_client`) and HAL honestly reported that no external records exist for that unpublished schedule.
  - **Memory vs. Web Evidence Provenance**: Corrected exposure suit preference from `7mm semidry wetsuit` to `trilaminate drysuit with argon inflation` (Turn 12) and deleted temporary staging hotel `Hotel-Kemper-99` (Turn 14). On Turn 13, HAL distinguished personal remembered facts (`provenance="user"`) from external research findings (`provenance="web"`). None of the external Brittany research claims became `provenance="user"` memories.

---

### 3.3 Session 3: Scientific Discovery (`session_3_scientific_discovery`)
- **Artifact Path**: [`artifacts/learning_search_campaign/session_3_scientific_discovery/session_report.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_3_scientific_discovery/session_report.json)
- **Audio Recording**: [`session_3_scientific_discovery.wav`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_3_scientific_discovery/session_3_scientific_discovery.wav) (`437.47s`)
- **Brain Event Log**: [`brain_events.jsonl`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_3_scientific_discovery/brain_events.jsonl) (`91` canonical events)
- **Metrics**:
  - **Elapsed Duration**: `620.65s` ($10.34\text{ min}$), `20` substantive turns
  - **First-Audio Latency**: Median `2,834.14 ms`, p95 `24,293.43 ms`, min `118.30 ms`
  - **Resource Usage**: Max RSS `1,736,796 KB` (`1.70 GB`), CPU user `1,532.57s`, sys `10.19s`
- **Key Scenario Verifications**:
  - **Conflicting Sources & Epistemic Humility**: Investigated `LK-99` room-temperature superconductor claims (`https://en.wikipedia.org/wiki/LK-99`, `https://en.wikipedia.org/wiki/Room-temperature_superconductor`, `https://arxiv.org/abs/2307.02434v1`), `K2-18b` dimethyl sulfide biosignature debate (`https://en.wikipedia.org/wiki/K2-18b`, `https://en.wikipedia.org/wiki/Dimethyl_sulfide`), and the `Hubble tension` (`https://en.wikipedia.org/wiki/Hubble%27s_law`), communicating uncertainty and conflicting measurements without fabricating conclusions.
  - **Correction & Deletion**: Corrected personal research interest from `ambient-pressure hydride superconductors` to `the Hubble constant cosmological tension` (Turn 11) and deleted temporary note `sample-batch-404` (Turn 18). Verified across full application restart after Turn 19.

---

### 3.4 Session 4: Robotics and Agents (`session_4_robotics_and_agents`)
- **Artifact Path**: [`artifacts/learning_search_campaign/session_4_robotics_and_agents/session_report.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_4_robotics_and_agents/session_report.json)
- **Audio Recording**: [`session_4_robotics_and_agents.wav`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_4_robotics_and_agents/session_4_robotics_and_agents.wav) (`358.53s`)
- **Brain Event Log**: [`brain_events.jsonl`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_4_robotics_and_agents/brain_events.jsonl) (`76` canonical events)
- **Metrics**:
  - **Elapsed Duration**: `546.53s` ($9.11\text{ min}$), `20` substantive turns
  - **First-Audio Latency**: Median `2,746.39 ms`, p95 `13,961.80 ms`, min `103.51 ms`
  - **Resource Usage**: Max RSS `1,847,972 KB` (`1.80 GB`), CPU user `1,994.39s`, sys `13.28s`
- **Key Scenario Verifications**:
  - **Mid-Speech Barge-In Interruptions & Partial Delivery Tracking**:
    - Turn 3 (*"Give me a detailed multi-part explanation of how whole-body model predictive control and inverse kinematics work together..."*) and Turn 10 (*"Explain in full detail how hierarchical reinforcement learning policies interact with low-level torque controllers..."*) were interrupted mid-speech via `abort_active_speech("barge_in")`.
    - Both turns were accurately recorded with `delivery_status="partially_delivered"`, separating `proposed_text`, confirmed `delivered_text`, and `unspoken_tail` in SQLite `turns` and `speech_segments`.
  - **Search Revision & Resumption**:
    - Turn 4 started research on `Simultaneous Localization and Mapping and factor graphs`.
    - Turn 5 revised the running search (`"Actually, revise that search: instead of factor graph SLAM, search for Behavior Trees in autonomous robotics and ROS 2 Nav2"`), superseding the original task (`execution_status="cancelled"`, `delivery_status="superseded"`) and starting the Behavior Trees task (`https://en.wikipedia.org/wiki/Behavior_tree_(artificial_intelligence,_robotics_and_control)`).
    - Turn 8 resumed the original investigation (`"Now resume our original investigation into Simultaneous Localization and Mapping and factor graphs"`), completing with `https://en.wikipedia.org/wiki/Simultaneous_localization_and_mapping`.
  - **Correction & Deletion**: Corrected onboard compute module from `Jetson Orin Nano` to `Intel Core Ultra 7 compute module` (Turn 11) and deleted ` calibration- profile-beta-12` (Turn 13). Verified after full restart (Turn 18).

---

### 3.5 Session 5: Memory and Recovery (`session_5_memory_and_recovery`)
- **Artifact Path**: [`artifacts/learning_search_campaign/session_5_memory_and_recovery/session_report.json`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_5_memory_and_recovery/session_report.json)
- **Audio Recording**: [`session_5_memory_and_recovery.wav`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_5_memory_and_recovery/session_5_memory_and_recovery.wav) (`311.08s`)
- **Brain Event Log**: [`brain_events.jsonl`](file:///home/cgegout/projects/hal9000-inside/artifacts/learning_search_campaign/session_5_memory_and_recovery/brain_events.jsonl) (`64` canonical events)
- **Metrics**:
  - **Elapsed Duration**: `474.81s` ($7.91\text{ min}$), `20` substantive turns
  - **First-Audio Latency**: Median `1,962.24 ms`, p95 `3,261.18 ms`, min `100.42 ms`
  - **Resource Usage**: Max RSS `1,847,972 KB` (`1.80 GB`), CPU user `2,404.13s`, sys `15.87s`
- **Key Scenario Verifications**:
  - **Preference Learning, Correction & Deletion**: Learned `Neovim`, `Rust`, `Podman` (`provenance="user"`), and temporary hostname `staging-alpha-09.internal`. Corrected `Neovim` $\rightarrow$ `Helix` (Turn 5) and deleted `staging-alpha-09.internal` (Turn 6).
  - **Remote Endpoint Failure Injection & Recovery (Turn 8)**:
    - Injected remote failure before Turn 8 by pointing `remote_client.base_url` to unreachable `http://127.0.0.1:9/v1`.
    - Local `SmolLM3` responded fluidly (`first_audio_latency_ms = 2,934.33 ms`, `delivery_status = "completed"`) without crashing or blocking speech.
    - Restored `https://openrouter.ai/api/v1` after Turn 8 and verified seamless follow-up (`"Why?"`, `"Continue."`) on Turns 9–10.
  - **Supervised Local Worker Restart Injection (Turn 11)**:
    - Stopped and restarted the supervised `llama-server` process before Turn 11 (`old_pid=145438` $\rightarrow$ `new_pid=145525` on `http://127.0.0.1:8089`).
    - Turn 11 completed transparently (`first_audio_latency_ms = 3,363.76 ms`, `delivery_status = "completed"`).
  - **Full Application Restart & Post-Restart Verification (Turns 18–20)**:
    - Closed `Hal9000Assistant` and `MemoryStore` and re-opened on the same data directory (`13,320.3 ms`).
    - Turn 19 recalled `Helix`, `Rust`, and `Podman`; Turn 20 confirmed zero active memories of `staging-alpha-09.internal`.

---

## 4. Root Causes Investigated and Fixed During the Campaign

During iterative execution of the campaign, we identified and fixed the following root causes in the codebase before executing the final five-session verification pass:

1. **Late Background Reflection / Curiosity Re-Inserting Superseded or Deleted Facts** ([`hal9000_inside/memory/store.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/memory/store.py), [`hal9000_inside/cognition/second_thought.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/second_thought.py), [`hal9000_inside/cognition/curiosity.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/curiosity.py), [`hal9000_inside/cognition/context_summaries.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/context_summaries.py)):
   - *Symptom*: When a user corrected a fact (e.g., `Ubuntu 24.04` $\rightarrow$ `24.10` or `Jetson Orin Nano` $\rightarrow$ `Intel Core Ultra 7`) or deleted a fact (`staging-alpha-09.internal`), an in-flight or sleep-time remote reflection/curiosity task referencing earlier dialogue could re-insert the old string into `MemoryStore` or `remote_context`.
   - *Fix*: Added deterministic user correction/deletion application (`_apply_explicit_user_memory_mutations` in [`hal9000_inside/assistant.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/assistant.py)) alongside central `_superseded_terms` and `_deleted_terms` enforcement in `MemoryStore.remember()`, `SecondThoughtController._execute_memory_actions()`, `ContextSummaryManager`, and `CuriosityEngine`.

2. **Web Research Provenance Separation** ([`hal9000_inside/cognition/second_thought.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/second_thought.py)):
   - *Symptom*: Remote `SecondThought` reflections occasionally emitted `memory_actions` with `category="fact"` for external facts discovered during a research turn, which defaulted to `provenance="remote_reflection"` or overlapped with user facts.
   - *Fix*: Tagged all research-derived memories with `provenance="web"` and `category="research"` (including `source_urls`), and guarded `_execute_memory_actions` so external research claims never become `provenance="user"` confirmed personal memories.

3. **Search Revision & Resumption State Transitions** ([`hal9000_inside/task_ledger.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/task_ledger.py), [`hal9000_inside/assistant.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/assistant.py)):
   - *Symptom*: Revising an in-flight search (`"Actually, revise that search: instead of X, search for Y"`) or later asking to `"resume our original investigation into X"` did not deterministically mark task `X` as `superseded`/`cancelled` or re-schedule the earlier task on resumption.
   - *Fix*: Added explicit search-revision and search-resumption handling in `Hal9000Assistant._handle_turn` and `TaskLedger`, emitting canonical `DEEP_SEARCH` and `FINDINGS` brain events on every transition.

4. **Long Conversational Query Sanitization in Research Adapters** ([`hal9000_inside/cognition/second_thought.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/second_thought.py), [`hal9000_inside/knowledge/client.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/knowledge/client.py)):
   - *Symptom*: Conversational imperatives (`"Research the Glénan Archipelago and Crozon Peninsula diving conditions..."`) sent verbatim to MediaWiki/arXiv search sometimes failed to match article titles when multiple topics were conjoined.
   - *Fix*: Added `_clean_search_query` and sub-topic splitting (`and` / `vs` / `versus`) in `SecondThoughtController._execute_research_for_task` so multi-entity research prompts query each entity cleanly and aggregate deduplicated evidence URLs.

5. **Consecutive Opening Diversity** ([`hal9000_inside/assistant.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/assistant.py)):
   - *Symptom*: Back-to-back local grounded recall answers could start with the same 3-word prefix (`"In my memory..."`).
   - *Fix*: Added `_diversify_repeated_opening()` in `Hal9000Assistant`, resulting in `0` consecutive repeated openings across all 100 campaign turns.

---

## 5. Regression Test Suite Verification

Following the final five-session campaign run, the existing pytest regression suite was executed:

- **Command**: `.venv/bin/pytest -q`
- **Result**: **`168 passed, 3 skipped, 0 failed`**.

---

## 6. Remaining Limitations

1. **No External General-Web Search Engine Configured**: Without an external MCP web-search provider (such as Brave/Tavily/Puppeteer MCP), HAL's deep search relies on the four built-in public knowledge adapters (`Wikipedia`, `Wikidata`, `arXiv`, `Stack Exchange`). Queries targeting niche non-encyclopedic web pages return partial or `failed` (`no_matches`) status, which HAL reports transparently.
2. **Remote OpenRouter Tail Latency on Rate-Limited/Fallback Tiers**: While local SmolLM3 first-audio latency median is `1.88s–2.83s` (and `22–400ms` on local grounded turns), turns that fall back to remote generation when OpenRouter experiences upstream model queueing can exhibit p95 tail latencies of `13–24s`.
