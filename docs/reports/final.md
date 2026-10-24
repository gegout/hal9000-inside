# Final Architecture, Validation & Release Report (`hal9000-inside` v0.5.0)

## 1. Architecture Summary
`hal9000-inside` (`v0.5.0`) has been completely rewritten around **bundled, supervised local `SmolLM3-3B` (`SmolLM3-3B-Q4_K_M.gguf`) in verified non-reasoning mode** paired with **parallel remote reflection ("second thought")** via OpenRouter.

### Core Components Delivered
1. **Bundled & Supervised Local Inference (`Stage 2`)**:
   - Module: [`hal9000_inside/llm/local_server.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/llm/local_server.py) (`LocalServerManager`, `LocalServerConfig`, `discover_engine`)
   - Bundled runtimes inside distribution (`snap_root/runtimes/` and `runtimes/`):
     - `llamacpp` (`intel-cpu` OpenMP CPU backend)
     - `llamacpp-vulkan` (`intel-gpu` Intel Arc Graphics Vulkan backend, strictly isolated from NVIDIA via `CUDA_VISIBLE_DEVICES=""`)
     - `llamacpp-cuda` (`nvidia-gpu` CUDA 12.8 backend)
     - `auto` (`nvidia-gpu` $\rightarrow$ `intel-gpu` $\rightarrow$ `intel-cpu` fallback)
   - Enforces triple-locked non-reasoning mode:
     1. Server CLI flags: `--reasoning-budget 0 --reasoning-format none`
     2. Request parameter: `chat_template_kwargs={"enable_thinking": False}`
     3. System prompt `/no_think` directive + output sanitizer `strip_reasoning_delimiters()`
2. **Segregated Internal Assessments (`Stage 3`)**:
   - Module: [`hal9000_inside/memory/store.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/memory/store.py)
   - Added SQLite table `internal_assessments` storing `instant_thought`, `second_thought`, and `sleep_reflection` records with `turn_id`, `session_id`, `model_id`, `decision`, `payload_json`, and `citations_json`, completely segregated from user-visible `turns` and semantic `memories`.
3. **Bounded `<= 64`-Token Context Summaries (`Stage 4`)**:
   - Module: [`hal9000_inside/cognition/context_summaries.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/context_summaries.py) (`ContextSummaryManager`)
   - Maintains `<remote_context>` and `<local_context>` summaries verified against the active `SmolLM3` `/tokenize` endpoint to stay strictly $\le 64$ tokens each, persisted in SQLite (`context_snapshots`) across restarts, with immediate synchronous mutation/purge callbacks on `MemoryStore.correct()`, `MemoryStore.forget()`, and `MemoryStore.clear()`.
4. **Exact Local Prompt Contract (`Stage 5`)**:
   - Module: [`hal9000_inside/llm/prompts.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/llm/prompts.py) (`build_local_smollm3_messages`)
   - System message strictly ordered top-to-bottom:
     1. `<remote_context>...</remote_context>`
     2. `<local_context>...</local_context>`
     3. `/no_think`
     4. `<HAL persona and concise behavioural instructions>`
   - Followed by an optional separate authoritative memory/research-status system message, compact recent turns, and the final `user` message containing only the user's question.
5. **Parallel Remote Second-Thought & 30s Single-Flight Cadence (`Stages 6–7`)**:
   - Module: [`hal9000_inside/cognition/second_thought.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/second_thought.py) (`RemoteCallGate`, `SecondThoughtController`)
   - Enforces at most `1` remote call in flight and $\ge 30.0\text{ s}$ between remote call starts, shared across active dialogue turns and `SleepManager` background jobs.
   - Newest user turn replaces any older unstarted pending slot (`cancelled_turn_ids`).
   - Structured JSON decisions (`NO_RESPONSE_NEEDED`, `USEFUL_ADDITION`, `NECESSARY_CORRECTION`, `CLARIFICATION_REQUIRED`, `RESEARCH_NEEDED`) feed `remote_context`, `MemoryStore`, `CuriosityEngine`, and `TaskLedger`, and only speak a brief follow-up when `NECESSARY_CORRECTION` or `USEFUL_ADDITION` is still relevant to the current turn.
6. **Removed Legacy Paths & Config Migration (`Stages 8–9`)**:
   - Removed SmolLM2/Gemma4 defaults, `<= 20`-word local opening rule, and two-independent-answer `--combine` routing.
   - Added automatic config migration in [`hal9000_inside/config.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/config.py) (`migrate_config_dict`) and CLI deprecation notice for `--combine` in [`hal9000_inside/cli/main.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cli/main.py).

---

## 2. Gated Run Reports & Artifacts
- **Architecture Decision Record**: [`docs/adr/smollm3-second-thought.md`](file:///home/cgegout/projects/hal9000-inside/docs/adr/smollm3-second-thought.md)
- **Autonomous Decisions Log**: [`docs/decisions.md`](file:///home/cgegout/projects/hal9000-inside/docs/decisions.md)
- **Run A Report (Stages 1–2)**: [`docs/reports/run-A.md`](file:///home/cgegout/projects/hal9000-inside/docs/reports/run-A.md) (Committed in `fac3f17`)
- **Run B Report (Stages 3–9)**: [`docs/reports/run-B.md`](file:///home/cgegout/projects/hal9000-inside/docs/reports/run-B.md) (Committed in `9b8fb9d`)
- **Run C Report (Stages 10–12)**: [`docs/reports/run-C.md`](file:///home/cgegout/projects/hal9000-inside/docs/reports/run-C.md)
- **Manual Physical Audio Checklist**: [`docs/reports/manual-audio-checklist.md`](file:///home/cgegout/projects/hal9000-inside/docs/reports/manual-audio-checklist.md) (`NOT PERFORMED` for physical speaker/mic loop)

---

## 3. Verification Summary

| Verification Suite | Scope | Result |
|---|---|---|
| **Pytest Regression Suite** | `141` unit/integration tests (`test_local_server_smollm3.py`, `test_smollm3_second_thought_architecture.py`, `test_cedric_corpus.py`, CLI, memory, audio, sleep, research) | **`141 passed, 3 skipped`** |
| **Live Session 1 (`intel-gpu`)** | Short-Term Context & Conversational Repair (`Cancun -> Cancale`, `17` turns, `304.50s`) | **PASS (`0` violations)** |
| **Live Session 2 (`intel-gpu`)** | Long-Term Memory, Corrections & Restart (`System76` Intel-only, `16` turns, `304.58s`) | **PASS (`0` violations)** |
| **Live Session 3 (`intel-gpu`)** | Deep Research & Truthful Follow-Through (`Btrfs vs ZFS` + HTTP 503 outage, `16` turns, `307.14s`) | **PASS (`0` violations)** |
| **Live Session 4 (`intel-gpu`)** | Parallel Generation, Interruptions & Recovery (`ROS 2`, `PREEMPT_RT`, remote outage/recovery, `16` turns, `306.35s`) | **PASS (`0` violations)** |
| **Live Session 5 (`intel-cpu`)** | Sustained Naturalness & Resource Contention (`Wingfoil`, `Meditation`, `HNSW`, `Leadership`, `16` turns, `348.30s`) | **PASS (`0` violations)** |
| **Executable & Snap Smoke Test** | `.venv/bin/hal9000-inside` (`v0.5.0`) + `hal9000-inside_0.5.0_amd64.snap` (`2.7 GB`) + all 4 engines (`intel-cpu`, `intel-gpu`, `nvidia-gpu`, `auto`) | **PASS** |
