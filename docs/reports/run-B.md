# Run B Report — Stages 3–9 (Segregated Thought State, Bounded Summaries, Local Prompt Contract, Remote Reflection & Regression Suite)

## 1. Summary

Run B (Stages 3 through 9) is complete. All legacy SmolLM2/Gemma4 defaults, word-count local/remote routing, and two-independent-answer `--combine` logic have been replaced by **primary local `SmolLM3-3B` non-reasoning dialogue** paired with **asynchronous OpenRouter second-thought reflection** governed by a shared 30-second single-flight `RemoteCallGate`.

- **Full Regression Suite**: `139 passed, 3 skipped in 31.34s` (`0 failed`).
- **New Deterministic Architecture Suite**: [`tests/test_smollm3_second_thought_architecture.py`](file:///home/cgegout/projects/hal9000-inside/tests/test_smollm3_second_thought_architecture.py) (`6 passed in 0.44s`), plus [`tests/test_local_server_smollm3.py`](file:///home/cgegout/projects/hal9000-inside/tests/test_local_server_smollm3.py) (`4 passed`).

---

## 2. Stage-by-Stage Implementation & Verification

### Stage 3 — Segregated Thought State & Reasoning Delimiter Sanitization
- **Storage**: Added the `internal_assessments` table in [`hal9000_inside/memory/store.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/memory/store.py) with `record_internal_assessment()` and `get_internal_assessments()`.
- **Isolation**: `instant_thought` (produced immediately after every local SmolLM3 turn) and `second_thought` (produced asynchronously by OpenRouter reflection) are stored strictly in `internal_assessments` and never pollute `turns` or semantic `memories`.
- **Sanitization**: [`strip_reasoning_delimiters()`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/speech_norm.py) strips `<think>...</think>`, `<reasoning>...</reasoning>`, unclosed tags, `<remote_context>`/`<local_context>` tags, and leaked `/no_think` tokens before TTS or user-visible persistence, while leaving normal English discussion of "thinking" untouched.

### Stage 4 — Bounded `remote_context` and `local_context` Summaries ($\le 64$ Tokens)
- **Implementation**: [`hal9000_inside/cognition/context_summaries.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/context_summaries.py) (`ContextSummaryManager`, `compress_to_token_budget`).
- **Token Budget & Integrity**: Both summaries are compressed to $\le 64$ tokens (verified via `llama-server` `/tokenize` or conservative token counting), end at complete sentence/clause boundaries (`finalize_complete_sentences`), persist in SQLite (`context_summaries` table) across restarts, and preserve the previous valid snapshot if an update fails or is empty.
- **Immediate Mutation Propagation**: `MemoryStore` registers a mutation listener (`register_mutation_listener`) invoked on `correct()`, `forget()`, and `clear()` so superseded or forgotten facts are immediately replaced or purged from both `remote_context` and `local_context`.

### Stage 5 — Exact Local SmolLM3 Prompt Contract
- **Implementation**: [`build_local_smollm3_messages()`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/llm/prompts.py) constructs the exact prompt structure:
  1. `<remote_context>...</remote_context>`
  2. `<local_context>...</local_context>`
  3. `/no_think`
  4. HAL persona instructions (`HAL9000_LOCAL_SMOLLM3_PERSONA`)
  5. Separate authoritative system message containing retrieved memories with provenance (`id=...`, `source=...`, `date=...`) and verified research task ledger status
  6. Bounded recent dialogue history (`turns` only)
  7. Final `user` message containing **only** the current user utterance

### Stage 6 — Asynchronous Second Thought & 30-Second Single-Flight Gate
- **Implementation**: [`hal9000_inside/cognition/second_thought.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/second_thought.py) (`RemoteCallGate`, `SecondThoughtController`, `PendingTurnAssessment`, `SecondThoughtResult`).
- **Policy Enforcement**:
  - At most **1 remote call in flight** at any time (`asyncio.Lock`).
  - Minimum **30.0 seconds** between remote call starts (`min_interval_s=30.0`).
  - **Newest-turn slot replacement**: If a new user turn arrives while an older turn is waiting for the next 30-second slot, the older pending assessment is cancelled (`cancelled_turn_ids`) and replaced by the newest turn so stale turns never waste remote slots.
  - **Shared with Sleep Mode**: [`SleepManager`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cognition/sleep.py) accepts and acquires the same `RemoteCallGate` (`remote_gate`) before running background remote operations.
  - **Spoken Follow-up Policy**: Remote reflection returns structured JSON (`NO_RESPONSE_NEEDED`, `RESEARCH_REQUIRED`, `SUBSTANTIVE_ADDITION`, `NECESSARY_CORRECTION`) and only speaks a follow-up when a genuine correction or substantive addition is required and the turn is not stale.

### Stage 7 — Deep Research & Truthful Follow-Through
- **Implementation**: Expanded [`hal9000_inside/task_ledger.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/task_ledger.py) with structured failure taxonomy (`classify_research_failure` -> `ok`, `no_matches`, `blocked_provider`, `quota_error`, `extraction_failed`, `synthesis_failed`, `provider_error`) and `describe_truthful_status()`.
- **Execution**: When `SecondThoughtController` or user intent triggers research, MCP tools (`knowledge_search`, `web_search_wikipedia`, `web_fetch_page`) are executed, recorded in `TaskLedger`, and fed into both `remote_context` and authoritative memory notes so follow-up questions ("Did you do it?", "What did you find?", "Give me the answer") report exact execution status and cited evidence without fabricating sources.

### Stage 8 — Audio, Interruption & Turn Finalization
- **Implementation**: [`finalize_complete_sentences()`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/speech_norm.py) and [`validate_substantive_local_answer()`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/speech_norm.py) ensure local SmolLM3 replies are 1–3 complete sentences ($\le 64$ words), never end mid-clause due to token cutoff, and reject solitary 1-word filler (`"Affirmative."`, `"One moment."`) on compound/explanatory questions.

### Stage 9 — Configuration Migration & Deterministic Regression Suite
- **CLI & Config Migration**: [`hal9000_inside/cli.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/cli.py) and [`hal9000_inside/config.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/config.py) support `--local-engine {intel-cpu,intel-gpu,nvidia-gpu,auto}`, `--remote-min-interval`, and automatically migrate deprecated `smollm2`/`gemma4` settings and `--combine` flags with clear log messages.
- **Test Results**:
  - `pytest -q`: **139 passed, 3 skipped in 31.34s**.
