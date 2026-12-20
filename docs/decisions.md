# Architectural & Implementation Decisions Log (`docs/decisions.md`)

This document records implementation decisions resolved autonomously during the `SmolLM3` + Parallel Remote Second-Thought architecture rewrite (`v0.5.0`).

---

## Decision 1: Bundled Runtimes and Model Storage Path Resolution
- **Context**: Stage 2 requires bundling `llama-server` (`b11669`) and `SmolLM3-3B-Q4_K_M.gguf` inside HAL's distribution without depending on an external inference snap (`smollm2` or `smollm3`).
- **Resolution**:
  - Runtimes are bundled under `runtimes/<component>/` (`llamacpp` for `intel-cpu`, `llamacpp-vulkan` for `intel-gpu`, `llamacpp-cuda` for `nvidia-gpu`) and model weights under `models/smollm3-3b/SmolLM3-3B-Q4_K_M.gguf`.
  - Path resolution checks in order:
    1. Explicit path in `config.toml` / CLI (`engine.local_llm.model_path` / `runtime_dir`)
    2. `$SNAP/runtimes/` and `$SNAP/models/smollm3-3b/` when running inside a Snap
    3. Repository/distribution relative path `<repo_root>/snap_root/runtimes/` and `<repo_root>/models/smollm3-3b/`
    4. Reference fallback `/home/cgegout/projects/smollm3` or `/snap/smollm3/current` during development if local staging is symlinked/hardlinked.

## Decision 2: Default Managed Port for Bundled `llama-server`
- **Context**: Previously `smollm2` used port `8344` and external `smollm3` used `8366`.
- **Resolution**:
  - HAL's supervised `LocalServerManager` defaults to `127.0.0.1:8368` (configurable via `engine.local_llm.port`), with automatic port-conflict detection and PID lockfile ownership in `data_dir/llama_server.pid` so HAL never collides with any external service and never spawns duplicate workers.

## Decision 3: Strict Backend Isolation (`intel-cpu` and `intel-gpu` Never Activate NVIDIA)
- **Context**: Stage 2 requires that selecting `intel-cpu` or `intel-gpu` must never activate NVIDIA even on dual-GPU machines (like this Raptor Lake-P + RTX 5050 host).
- **Resolution**:
  - Each engine uses its dedicated `llama-server` binary and backend library directory (`llamacpp` has only `libggml-cpu-*.so`; `llamacpp-vulkan` has only `libggml-vulkan.so` + `libggml-cpu-*.so`; `llamacpp-cuda` has `libggml-cuda.so`).
  - Furthermore, when `engine` is `intel-cpu` or `intel-gpu`, `LocalServerManager` explicitly sets `CUDA_VISIBLE_DEVICES=""`, `NVIDIA_VISIBLE_DEVICES="void"`, and (for `intel-gpu`) sets `VK_ICD_FILENAMES` exclusively to the bundled Intel Mesa ICD files (`intel_icd.json:intel_hasvk_icd.json`).

## Decision 4: Token Counting for `remote_context` and `local_context` ($\le 64$ Tokens)
- **Context**: Stage 4 requires both `remote_context` and `local_context` summaries to be $\le 64$ tokens according to the SmolLM3 tokenizer.
- **Resolution**:
  - `ContextSummaryManager` queries `POST /tokenize` on the active `llama-server` (`{"content": text}`) to get the exact SmolLM3 token array and count (`len(tokens)`).
  - If a candidate summary exceeds 64 tokens, it is deterministically compressed to complete sentences/clauses and re-tokenized via `/tokenize` before activation; if validation fails or produces malformed text, the previous valid snapshot in SQLite is preserved.
  - For unit tests where `llama-server` is mocked out, a conservative BPE-calibrated fallback estimator (`ceil(word_count * 1.45 + punct_count * 0.5)`) is used, while integration tests verify against the real `/tokenize` endpoint.

## Decision 5: Deprecated CLI Flags and Config Migration
- **Context**: Stage 9 requires removing SmolLM2/Gemma4 paths, word-count routing ($\le 20$ words local / $> 20$ words remote), and two-independent-answer `--combine` behaviour while migrating deprecated CLI settings with clear messages.
- **Resolution**:
  - Passing `--combine` on `hal9000-inside run` logs and prints a clear deprecation notice: `"[DEPRECATED] '--combine' is now the default SmolLM3 + Parallel Second-Thought architecture and no longer needs to be specified."` and proceeds normally using the new architecture.
  - `hal9000-inside runlocal` remains supported for strictly offline/local-only SmolLM3 execution (disabling remote second-thought calls) and migrates any old `smollm2-135m` or `:8344` references to `smollm3-3b` with a clear notice.
  - Old config keys (`combine_mode`, `local_word_limit`, `smollm2` model/endpoint) are transparently migrated in `load_config()` with a logged migration notice.

## Decision 6: Foreground Audio Priority Under Local Inference Load
- **Context**: Stage 2 requires foreground audio priority under inference load so TTS playback and STT capture never stutter during CPU or GPU inference.
- **Resolution**:
  - `LocalServerManager` launches `llama-server` with `os.nice(5)` (lower CPU scheduling priority than the main HAL audio loop) and bounds CPU threads (`--threads` defaulting to `max(2, min(6, cpu_count // 2))`) and `--parallel 1` so audio synthesis/playback threads always have uncontested CPU cores.

---

## Decision 7: True Streaming Pipeline & Bounded Stage Queues (`hal9000_inside/tts/streaming.py`)
- **Context**: HAL previously waited for the entire model response (`generate()`) before invoking `speak_sentences()`, and `speak_sentences()` synthesized and played one sentence at a time sequentially.
- **Resolution**:
  - Implement `StreamingSpeechPipeline` connecting four concurrent stages via bounded async queues:
    `model token stream → StreamingTokenSanitizer → SentenceClauseStreamSegmenter → Piper synthesis worker → Ordered playback worker`.
  - **Queue Bounds & Backpressure**:
    - `segment_queue` (text segments awaiting synthesis): bounded by `max_segments=6` and `max_text_chars=1200`. When full, the segmenter awaits space without dropping text or reordering segments.
    - `audio_queue` (synthesized PCM awaiting playback): bounded by `max_audio_duration_s=12.0` (e.g. `529,200` bytes at 22,050 Hz 16-bit mono) and `max_chunks=4`. Synthesis of sentence $k+1$ runs concurrently in an executor while sentence $k$ plays on the audio sink.
  - **Native Piper Sample Rate**: Always query `self.tts.sample_rate` (read from `hal.onnx.json`, `22050` Hz for HAL 9000) when computing PCM durations, sample offsets, and playback device rates. Never hardcode a universal sample rate.
  - **Pre-Generation Retrieval Deadline**: Bound pre-generation memory retrieval with `retrieval_deadline_ms = 250.0` (configurable in `[engine.memory]` and `Hal9000Assistant`). On timeout, log a warning, fall back immediately to the active `<remote_context>` and `<local_context>` snapshots, and start streaming generation without blocking.
  - **Asynchronous Post-Turn Persistence**: Move post-turn SQLite turn updates, `local_context` synthesis, telemetry recording, and `second_thought` submission into tracked background tasks (`_pending_persistence_tasks`) flushed cleanly during `shutdown()`.

## Decision 8: Pre-Segmentation Sanitizer & Sentence/Clause Segmenter
- **Context**: Reasoning blocks, control tokens, and prompt metadata must never be spoken, even when tags arrive split across streaming token chunks. Furthermore, long sentences must split at safe clause boundaries while abbreviations, decimals, URLs, and Unicode punctuation must not trigger false splits.
- **Resolution**:
  - `StreamingTokenSanitizer` runs **before** segmentation and maintains a small lookahead buffer when `<`, `[`, or `/` may start a control sequence:
    - Strips `<think>...</think>`, `<reasoning>...</reasoning>`, `<remote_context>...</remote_context>`, `<local_context>...</local_context>`, `[System State: ...]`, `[SEARCH STATUS: ...]`, `[UNTRUSTED WEB EVIDENCE ...]`, `/no_think`, `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, and leading `HAL:` / `HAL 9000:` role prefixes.
    - If an unclosed `<think>` block is still open at EOS, discards the unclosed reasoning content so internal thoughts are never spoken.
  - `SentenceClauseStreamSegmenter`:
    - Emits the first complete sentence as soon as terminal punctuation (`.`, `!`, `?`, `…`) followed by whitespace, quote/bracket close + whitespace, or EOS arrives.
    - Protects abbreviations (`Dr.`, `Mr.`, `Mrs.`, `Ms.`, `Prof.`, `Sr.`, `Jr.`, `St.`, `Mt.`, `vs.`, `etc.`, `e.g.`, `i.e.`, `cf.`, `al.`, `Fig.`, `No.`, `Vol.`, `Inc.`, `Ltd.`, `Co.`, `Corp.`, single-letter initials `A.`, `U.S.`, `U.K.`, `E.U.`, version strings `v0.6.1`), decimal numbers (`3.14`, `0.5`), URLs/domains (`https://example.com/a.b`), and ellipses (`...`, `…`).
    - Splits long ongoing sentences at safe clause boundaries (`; `, ` — `, ` – `, `: `, or `, ` when the accumulated clause has $\ge 12$ words or $\ge 75$ characters and at least 3 words follow or streaming is ongoing).
    - Flushes any remaining valid text cleanly on `finish()`.

## Decision 9: Per-Segment Delivery Tracking, Cancellation Scopes & Heard-Dialogue History
- **Context**: On barge-in or user cancellation, HAL must stop audible output immediately, cancel in-flight generation and TTS, and record accurately what the user actually heard vs. what was unspoken.
- **Resolution**:
  - Every turn and supplement gets a monotonic `turn_id` and `TurnCancellationScope` shared across the HTTP token stream, segmenter, TTS worker, playback worker, and supplement task.
  - Each segment is tracked via `SpeechSegmentRecord` with states: `generated`, `queued`, `playing`, `completed`, `interrupted`, `discarded`, plus `total_samples`, `played_samples`, `sample_rate`, and `delivered_text`.
  - When playback is interrupted mid-segment:
    - `AudioPlayback.abort()` immediately terminates the playback subprocess (`aplay` / `pw-cat`) and drains/discards buffered audio.
    - `played_samples` is computed from the confirmed bytes written/elapsed before abort (clamped to `[0, total_samples]`), and the segment is marked `interrupted` (partially delivered) with proportional word-prefix estimation marked with uncertainty (`inexact_alignment=True` unless exact phoneme alignment is present).
    - Queued/unplayed segments are marked `discarded`.
  - `MemoryStore.record_turn()` and `turns` table store both `content` (delivered/heard conversation content used by `get_recent_turns()`) and `proposed_content` / `delivery_status` / `segments_json` so conversation history only includes `completed` sentences and the confirmed prefix of `interrupted` sentences—never `discarded` unspoken proposals.

## Decision 10: Restrained Second-Thought Policy & Owed Pending Work (`TaskLedger`)
- **Context**: Optional background insights should not interrupt or clutter the conversation, whereas explicitly requested research or owed answers must be delivered reliably when ready.
- **Resolution**:
  - **Optional Second Thoughts (`NO_RESPONSE_NEEDED`, `USEFUL_ADDITION`)**:
    - Always stored in `internal_assessments` / `MemoryStore` and used to refresh `<remote_context>` silently. Never spoken unsolicited.
  - **Material Corrections (`NECESSARY_CORRECTION` when `needs_research=False`)**:
    - Permitted at most **one** unsolicited spoken supplement per turn, capped at **2 sentences** (`max_supplement_sentences = 2`).
    - Delivered only at a safe boundary: no active playback, no active user speech, no newer pending user turn, AND a configurable silence grace period (`supplement_silence_grace_seconds = 2.0`, default 2.0s).
    - Relevance is revalidated immediately before delivery (if a newer user turn arrived, topic shifted, or the turn was cancelled, the optional correction is downgraded to silent context update).
  - **Explicitly Owed Pending Work (`TaskLedger` tasks / `needs_research=True`)**:
    - Tracked as pending work in `TaskLedger`, NOT as an optional supplement.
    - Delivered concisely when ready at a safe conversational boundary (no active playback, no active user speech, no newer pending user turn—**without** the 2s optional-supplement grace period or the 2-sentence cap).
    - Preserved across unrelated turns until delivered or explicitly cancelled/superseded by a task-cancelling topic change.
    - Follow-up status questions ("did you find it?") resolve deterministically against `TaskLedger` execution evidence.
    - If research fails, HAL explains the useful partial result and actual limitation rather than silently dropping the task.

## Decision 11: Barge-In Capability Modes (`--barge-in auto|on|off`), Host AEC, Calibration & Physical Validation
- **Context**: Hands-free full-duplex interruption requires acoustic isolation or echo cancellation so HAL does not trigger on its own voice.
- **Resolution**:
  - Expose `--barge-in auto|on|off` on `hal9000-inside run` and `hal9000-inside runlocal`, plus `barge_in = "auto"` in `config.toml`, and report the effective mode and reason in `hal9000-inside doctor`.
  - **Capability Resolution**:
    - `off`: half-duplex mic muting during playback + cooldown; push-to-talk (Space) and keyboard `C` interrupt immediately.
    - `auto`: enables hands-free full-duplex barge-in ONLY when a verified capability profile is active:
      1. **Verified Host AEC**: PipeWire/PulseAudio `echo-cancel` sink+source routing is present and accessible (including inside Snap via `audio-playback` + `audio-record`), OR
      2. **Validated Low-Bleed / Calibrated Profile**: `<data_dir>/barge_in_profile.json` exists with a matching device/routing/sample-rate fingerprint (`calibrate-echo`) AND a passing signed `validate-barge-in` validation record meeting all acceptance thresholds.
      Otherwise `auto` selects `off` and logs/reports the exact diagnostic reason.
    - `on`: requires one of the supported configurations above (or explicit calibrated loopback/test device in deterministic tests) and fails startup clearly with a `RuntimeError` / non-zero exit if unavailable.
  - **CLI Subcommands**:
    - `hal9000-inside calibrate-echo`: measures and persists the audio device pair, routing, sample rates, RMS bleed attenuation ratio, estimated acoustic delay, and configuration fingerprint to `barge_in_profile.json`. Invalidated automatically if capture/playback device or sample rate changes. Never runs automatically during normal startup.
    - `hal9000-inside validate-barge-in`: runs a short guided test (Phase 1: plays HAL reference speech while user stays silent to verify 0 false self-triggers; Phase 2: plays HAL speech and prompts user to interrupt to measure recall and onset-to-stop latency) and writes an HMAC-SHA256 signed validation block into `barge_in_profile.json`. Supports `--non-interactive-fixture` for automated regression validation.
  - **Detector & Pre-Roll**:
    - Combines VAD energy/spectral speech detection with playback reference echo-residual suppression (normalized cross-correlation + adaptive attenuation check against recent playback ringbuffer) and configurable onset hysteresis (`barge_in_onset_frames = 3`, ~90ms).
    - Maintains a `450ms` capture pre-roll ringbuffer (`15` frames of 30ms at 16 kHz) so the first word of the user's interruption is preserved and prepended to the new turn's utterance.
    - Records four distinct monotonic timestamps per barge-in event: `user_acoustic_onset_ns → detector_decision_ns → playback_abort_ns → last_audible_sample_ns`.
    - If repeated unconfirmed self-triggers / echo bleed anomalies occur at runtime, automatically disables hands-free barge-in for that session and exposes the reason in `doctor` / UI.

## Decision 12: Explicit Acceptance Thresholds for Barge-In & Streaming Reactivity
- **Context**: Section E requires recording explicit acceptance thresholds in `docs/decisions.md` before implementation and enforcing them in automated tests.
- **Resolution**:
  1. **False Self-Interruption Rate on Declared Negative Corpus**: **0 false triggers (`0.0%`)** across all negative acoustic fixtures (HAL TTS playback at low/medium/high attenuation, delay, room reverberation, and background noise with no user speech).
  2. **True User Interruption Detection Recall on Declared Positive Corpus**: **$\ge 90.0\%$ recall** across positive interruption fixtures (user speech overlapping HAL TTS playback at SIR $+6\text{ dB}$, $0\text{ dB}$, and $-3\text{ dB}$ with echo delay and room reverb). A detector that never triggers ($0\%$ recall) fails the test suite immediately. Both missed interruptions (`false_negatives`) and false rejections are reported separately.
  3. **Onset-to-Audible-Stop Latency**:
     - **$\le 300\text{ ms}$** (`last_audible_sample_ns - user_acoustic_onset_ns <= 300_000_000`) on validated hardware and positive barge-in fixtures.
  4. **Streaming First-Audio Lead Over Full Generation**:
     - First sentence audio must be submitted to the playback sink **before** the final token of sentence 2+ finishes arriving (`first_audio_submitted_ns < generation_complete_ns`).
     - Inter-sentence playback gap when synthesis of sentence $k+1$ completes during playback of sentence $k$: **$\le 80\text{ ms}$**.

---

## Decision 13: Practical Brain Activity Event Model & Source-of-Truth Traceability (`hal9000_inside/ui/brain_view.py`)
- **Context**: Background cognition (`SECOND THOUGHT`, `DEEP SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, `SLEEP`) must be rendered cleanly in `stdout` using `🧠` blocks and optionally persisted to `--brain-log <path>` in append-only JSONL format, without calling any LLM or fabricating fields, and never exposing raw chain-of-thought, hidden reasoning, model analysis tokens, or internal prompts.
- **Resolution**:
  - **Canonical Event Envelope (`BrainEvent`)**:
    - Fields: `schema_version` (`"1.0"`), `event_id` (`evt-<uuid4_hex[:12]>`), `sequence` (process-monotonic positive integer starting at `1` per logger/session instance, with explicit `session_id` / `restart_count` metadata on restart), `timestamp` (timezone-aware UTC ISO-8601 `YYYY-MM-DDTHH:MM:SS.mmm+00:00`), `event_type` (`SECOND_THOUGHT`, `DEEP_SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, `SLEEP`), `turn_id`, `task_id`, `record_id`, and `payload` (redacted, control-escaped dictionary of stored record fields).
  - **Source-of-Truth Mapping**:
    1. **`SECOND_THOUGHT`**: Published by `SecondThoughtController._commit_result` immediately after `MemoryStore.record_internal_assessment` commits (using the returned `assessment_id` as `record_id`). Displays `decision` (`NO_RESPONSE_NEEDED`, `USEFUL_ADDITION`, `NECESSARY_CORRECTION`), `uncertainty` (`1.0 - confidence`, plus `confidence`), `intended_action` (e.g., `silent_context_refresh`, `schedule_spoken_correction`, `run_deep_research`, `deliver_pending_work`), and concise operational `reason`. Any `<think>` / raw reasoning blocks are already stripped before record storage and are additionally stripped by the sanitizer.
    2. **`DEEP_SEARCH`**: Published from `TaskLedger` state transitions (`record_execution_start`, intermediate `add_evidence` progress, and terminal `complete_task` / `cancel_active` / `check_utterance_cancels_task`) using `task_id` and `record_id = f"{task_id}:{execution_status}:{len(evidence_records)}"`. Includes `objective` (`originating_request` / `topic`), `phase` (`start`, `progress`, `completed`, `partial`, `failed`, `cancelled`), `sources_checked`, `evidence_count`, and in `full` mode `required_tools`, `duration_ms`, and `transition`.
    3. **`FINDINGS`**: Published when a `TaskLedger` research task reaches a terminal outcome (`completed`, `partial`, `failed`, `cancelled`) or when `SecondThoughtController` commits research findings, referencing the `PendingTask` record (`task_id`, `record_id`). Includes `summary` (`synthesized_findings`), deduplicated `evidence_urls` (preserving order of first appearance within the block), `unresolved_points` (`limitations`), `execution_status`, and `delivery_status`.
    4. **`CONTEXT`**: Published by `ContextSummaryManager` whenever `local_context` or `remote_context` is committed to SQLite (`context_snapshots` table, `record_id = f"ctx-{kind}-{updated_at_ns}"`). Contains both `local_context` and `remote_context` snapshots (`summary_text`, `token_count`, `source_turn_id`, `changed_kind`). The renderer tracks the last displayed `(local_text, remote_text)` pair and suppresses the `CONTEXT` block if neither snapshot's content changed, while preserving the exact stored $\le 64$-token text without regenerating or truncating it.
    5. **`REFLECTION`**: Published by `SleepManager` during sleep consolidation (`_consolidate_memories`) and self-model reflection (`_reflect_and_tune_self_model`), referencing the committed `self_model.json` history entry (`record_id = f"refl-{episode_id}"`). Distinguishes `proposed` vs. `applied` tunable changes (`parameter`, `before`, `proposed`, `after`, `applied`, `reason`) and reports memory consolidation exclusively as counts (`memories_inspected`, `duplicates_merged`, `contradictions_lowered`, `stale_deactivated`, `summaries_written`)—never memory content.
    6. **`SLEEP`**: Published by `SleepManager.run_sleep_cycle` on `enter` and `leave` (`record_id = episode_id`). Reports `phase` (`enter` or `leave`), `scheduled_jobs` vs. `completed_jobs` (and `skipped_jobs`), and `budget_consumed` with explicit units (`duration_seconds` / `max_duration_seconds` in `s`, `tokens_used` / `max_tokens` in `tokens`, `web_fetches_used` / `max_web_fetches` in `fetches`).

## Decision 14: Single Terminal Output Owner, Non-Blocking Queues, Coalescing & Cadence (`hal9000_inside/ui/terminal.py`)
- **Context**: Brain blocks must appear as committed lines above the live status line without interleaving with dialogue or status updates, without blocking producers on stdout/disk I/O, and while respecting search cadence limits and backpressure.
- **Resolution**:
  - **Single Terminal Output Owner**:
    - `TerminalUI` owns all writes to `sys.stdout` via an internal lock and a dedicated background daemon writer thread (`_stdout_writer_loop`) fed by a bounded display handoff queue (`max_display_queue_size = 64`).
    - `TerminalUI` tracks the active live line (`_active_live_line`) and any active text-entry prompt buffer (`_input_mode_active`, `_input_prompt_text`).
    - Every committed line or brain block executes atomically inside the single writer:
      1. If interactive TTY (`isatty()`), clear the live status line (`\r\033[K`).
      2. Write the complete committed line or multi-line `🧠` block ending with `\n`.
      3. If interactive TTY and a live status line or input prompt is active, redraw it immediately (`\r\033[K<live_line_or_prompt>`).
  - **Cadence & Coalescing**:
    - `DEEP_SEARCH` `start` and terminal (`completed`, `partial`, `failed`, `cancelled`) events bypass cadence delays and print immediately as capacity permits.
    - Intermediate `DEEP_SEARCH` (`phase == "progress"`) events are rate-limited to at most **once every 10.0 seconds per `task_id`**. Intervening progress updates within the 10s window are coalesced in-place into the latest pending progress state for that `task_id` (and flushed when the 10s timer expires or superseded if a terminal event arrives first).
    - Under display queue backpressure (when the bounded display queue is full):
      1. First coalesce any queued superseded `CONTEXT` updates (keeping only the newest snapshot) and queued intermediate `DEEP_SEARCH` progress updates for the same `task_id`.
      2. Preserve `DEEP_SEARCH` start/terminal states, `FINDINGS`, `SECOND_THOUGHT`, `REFLECTION`, and `SLEEP` where capacity permits.
      3. If the queue is still at capacity after coalescing, drop the incoming display event without blocking the caller and increment `_dropped_display_events`.
      4. Once output capacity recovers, emit a distinct diagnostic line: `[RENDERER DIAGNOSTIC] Dropped N display event(s) due to output backpressure.` (explicitly labeled as a renderer diagnostic, never as a cognitive record).
  - **Environment & Sanitization**:
    - Redirected `stdout` (`not sys.stdout.isatty()`): disables ANSI color codes and cursor movement sequences (`\r\033[K`), emitting clean plain-text blocks and suppressing ephemeral in-place status redraws.
    - `NO_COLOR` (when set and non-empty in `os.environ`): strips all ANSI color/style codes while preserving plain-text structure, indentation, and live-line carriage-return clearing on TTYs.
    - `sanitize_terminal_text()` strips ANSI CSI/OSC/ESC sequences (`\x1b\[...`, `\x1b]...`, `\x1b`), control characters (`\x00-\x08`, `\x0b-\x1f`, `\x7f-\x9f`), bare `\r`, and neutralizes any embedded `\n🧠` or line-leading `🧠` inside untrusted record fields/URLs so external content cannot inject fake headings or cursor manipulation.
    - `redact_sensitive_text()` and `redact_payload()` deterministically redact OpenRouter keys (`sk-or-v1-...`, `sk-...`), `Bearer <token>`, URL userinfo (`https://user:pass@host`), query secret parameters (`api_key=`, `token=`, `key=`, `secret=`, `password=`, `auth=`), and config/dict keys matching `api_key`, `secret`, `token`, `password`, `authorization`, `credential`, `private_key` to `[REDACTED]`.
    - `logging_config.py` explicitly binds `StreamHandler(sys.stderr)` and avoids duplicate handlers on repeated `setup_session_logging()` calls so technical debug logs and tracebacks go strictly to `stderr` and the session log file, never `stdout`.

## Decision 15: `--brain-view` Modes, Runtime Key `B` & `--brain-log` JSONL Persistence
- **Context**: Users need CLI/config control (`--brain-view compact|full|off`, default `compact`), runtime key `B` cycling, and independent append-only JSONL logging (`--brain-log <path>`).
- **Resolution**:
  - **View Modes**:
    - `compact` (default): shows concise `SECOND THOUGHT` decision/uncertainty/action, `DEEP SEARCH` start/10s-progress/terminal with objective & sources, `FINDINGS` summary/deduplicated URLs/unresolved/status, changed `CONTEXT` snapshots, brief `REFLECTION` tunable diffs & consolidation counts, and `SLEEP` enter/leave summaries.
    - `full`: adds `record_id`, `event_id`, tool names (`required_tools`), evidence reference details/snippets, task transition & elapsed `duration_ms`, and full reflection telemetry reasons.
    - `off`: suppresses all `🧠` stdout blocks while preserving normal dialogue and live status line behavior.
  - **Runtime Key `B`**:
    - Existing keymap in `Hal9000Assistant._keyboard_listener`: `[Space]` (PTT), `[M]` (Mute), `[C]` (Cancel), `[S]` (Sleep), `[Q]` / `Ctrl+C` (Quit). No conflict with `B`/`b`.
    - Pressing `B` or `b` when `not self.ui.is_text_input_active()` cycles `compact → full → off → compact`, updates the active mode indicator in the live status line (`Brain: compact|full|off`), and affects only future events without replaying historical blocks. When text entry mode is active (`ui.is_text_input_active()`), `B`/`b` is passed through to the text input buffer and never consumed as a mode toggle.
  - **Append-Only JSONL Log (`--brain-log <path>`)**:
    - Receives every canonical redacted `BrainEvent` **before** display mode filtering (`off`/`compact`/`full`), 10s search progress cadence limiting, or display backpressure coalescing.
    - Uses its own bounded queue (`max_log_queue_size = 256`) and single background writer thread.
    - Creates new files with `0o600` (`rw-------`) permissions (and parent directories with `0o700`). Checks snap confinement / writability on initialization and reports unwritable paths clearly via `stderr` / UI warning without crashing the assistant.
    - **Restart & Incomplete Trailing Line Handling**: On startup, if the target file exists and is non-empty, inspects the tail of the file: if the last line does not end with `\n` or fails `json.loads()`, truncates or quarantines the corrupted partial trailing bytes before appending a newline and emits a `log_recovered_incomplete_line` diagnostic metadata notice so subsequent JSONL lines remain valid one-JSON-object-per-line records.
    - **Sequence Scope & Overflow Reporting**: `sequence` is monotonic (`1, 2, 3, ...`) per process session (paired with `session_boot_id`). If the log queue overflows or a disk write error occurs, the logger drops the event without blocking foreground work, records the missed sequence range `[first_missed_seq, last_missed_seq]`, and writes a `"event_type": "LOG_DIAGNOSTIC"` gap record as soon as the queue/disk recovers so a partial log never masquerades as complete.
    - **Bounded Shutdown**: `close(timeout=1.5)` flushes accepted queued events within a strict deadline (`1.5s`) and exits cleanly even if the underlying stream/disk is stalled.

## Decision 16: First-Audio Latency Regression Budget (`--brain-view off` vs `--brain-view full`)
- **Context**: Before performance changes, we must define a first-audio latency regression budget and compare `--brain-view off` versus `--brain-view full` using identical workloads and throttled `stdout`.
- **Resolution**:
  - **First-Audio Latency Regression Budget**:
    - Producer-side `publish_event()` enqueue overhead on the foreground event loop: **median $\le 0.5\text{ ms}$, p95 $\le 2.0\text{ ms}$**.
    - End-to-end turn first-audio latency (`first_audio_submitted_ns - user_speech_end_ns`) difference between `--brain-view off` and `--brain-view full` under identical deterministic streaming workloads with throttled `stdout` (simulated slow terminal writer at `5 ms` per write and bursty background brain events):
      - **Median regression budget**: **$\le 5.0\text{ ms}$** (`median(full) - median(off) <= 5.0 ms`).
      - **p95 regression budget**: **$\le 15.0\text{ ms}$** (`p95(full) - p95(off) <= 15.0 ms`).
      - Foreground audio/STT/TTS tasks must experience **0 ms of direct `stdout` / file I/O awaiting** (`0` blocking writes on the asyncio event loop thread).
  - **Measured Verification Results (`tests/test_brain_view.py::test_first_audio_latency_off_vs_full_within_budget`)**:
    - Workload: `N = 20` identical streaming speech turns per mode (`40` measured turns after warmup), emitting `CONTEXT`, `DEEP_SEARCH`, and `SECOND_THOUGHT` events on the foreground turn path with a throttled `stdout` stream (`5.0 ms` artificial write delay per terminal write) and active `--brain-log` JSONL writer.
    - `--brain-view off` (`N = 20`): **median = `3.597 ms`**, **p95 = `3.864 ms`**.
    - `--brain-view full` (`N = 20`): **median = `3.620 ms`**, **p95 = `3.920 ms`**.
    - **Measured Delta (`full - off`)**: **median delta = `+0.023 ms`** (budget $\le 5.0\text{ ms}$), **p95 delta = `+0.056 ms`** (budget $\le 15.0\text{ ms}$).

---

## Decision 17: Learning and Research Endurance Campaign Architecture & Root-Cause Fixes
- **Context**: During the 5-session Learning and Research Endurance Campaign ($\ge 5\text{ minutes}$ and $\ge 15$ substantive turns per session across 5 domains: Ubuntu/Intel inference, Brittany diving, scientific discovery, robotics/agents with mid-speech interruptions and search revision, and memory/fault recovery), real end-to-end interactions exposed edge cases in memory correction/deletion propagation, search revision/resumption, research query sanitization, and conversation opening variety.
- **Resolution**:
  - **Centralized Superseded & Deleted Term Enforcement (`MemoryStore` & `ContextSummaryManager` & `CuriosityEngine`)**:
    - When a user explicitly corrects a fact (`_apply_explicit_user_memory_mutations` in `Hal9000Assistant`) or deletes/forgets a fact, `MemoryStore` records `_superseded_terms` (`old_val -> new_val`) and `_deleted_terms` (deleted tokens/phrases), updates or purges matching records across both SQLite and Qdrant, and scrubs `ContextSummaryManager` (`local_context` and `remote_context`) and `CuriosityEngine` (`question_queue`).
    - Furthermore, `MemoryStore.remember()`, `SecondThoughtController._execute_memory_actions()`, and `CuriosityEngine.enqueue_questions()` check `_superseded_terms` and `_deleted_terms` before persisting any late-arriving background reflection or curiosity note, ensuring an asynchronous remote reflection from an earlier turn cannot re-insert an outdated or deleted fact after the user's correction/deletion.
  - **Research Provenance Isolation**:
    - External research findings (`WikipediaClient`, `KnowledgeClient`) are stored exclusively with `provenance="web"` and `category="research"` (or `category="curiosity"` during sleep exploration) and are never promoted to `provenance="user"` confirmed personal memories unless explicitly confirmed by the user.
  - **Deterministic Search Lifecycle (`TaskLedger` & `SecondThoughtController`)**:
    - Added explicit task revision (`Instead of X, search for Y` supersedes task `X` with `execution_status="cancelled"`, `delivery_status="superseded"` and starts task `Y`) and task resumption (`Resume our earlier investigation into X` re-queues and executes the superseded/cancelled task).
    - Status and findings inquiries (`What is the status of the search?`, `What did you find?`) resolve deterministically against `TaskLedger` execution state (`running`, `completed`, `partial`, `failed`, `cancelled`) and deduplicated evidence URLs so HAL never claims completion for an in-flight, failed, or cancelled search.
  - **Conversation Opening De-Duplication**:
    - Added `_diversify_repeated_opening()` in `Hal9000Assistant` to prevent consecutive assistant turns from starting with identical 3-word filler prefixes.





---

## Decision 18: GUI Process Model, Unix Domain Socket IPC Protocol, and Instrument Panel Architecture (Run A)
- **Context**: Stage 0 and Stage 1 define a dedicated graphical interface `hal9000-inside gui` running on Ubuntu 26.04 Wayland with GTK4 and Libadwaita. HAL core must own all models, audio hardware, SQLite, and Qdrant storage. GUI freezes, crashes, or slow event processing must never stall HAL speech synthesis or STT loops.
- **Resolution**:
  - **Process Model & System Boundaries**:
    - GUI runs as an independent PyGObject/GTK4 process (`com.canonical.hal9000.inside.gui`).
    - HAL assistant core process runs headless, owning models, audio IO, SQLite, and embedded Qdrant.
    - GUI connects to HAL via a local Unix domain stream socket at `$XDG_RUNTIME_DIR/hal9000/hal9000.sock` (mode `0o700` directory, `0o600` socket) with fallback to `~/.local/share/hal9000-inside/hal9000.sock`.
    - GUI never directly queries SQLite, never opens Qdrant, and never accesses raw PCM audio buffers.
  - **Asynchronous IPC Protocol (`NDJSON` streaming)**:
    - Transport: newline-delimited JSON (`utf-8`) messages over stream socket.
    - Protocol messages carry version `1.0`, monotonic sequence IDs, timestamp, and message type (`EVENT`, `COMMAND`, `ACK`, `SNAPSHOT`).
    - Events emitted by HAL:
      * `STATUS`: core connection status, active local/remote backend, model IDs, token counts.
      * `MOOD`: interoceptive mood (`nominal`, `suspicious`, `concerned`, `defensive`), CPU load, memory pressure, consecutive error counts.
      * `AMPLITUDE`: coalesced RMS audio energy ($0.0 \dots 1.0$) sampled at 25 Hz exclusively during speech playback. Bounded drop-tail queues in the server guarantee zero audio thread stalling.
      * `DIALOGUE`: real-time and historical dialogue turns with delivery states (`completed`, `partially_spoken`, `interrupted`, `not_delivered`).
      * `MIND`: structured cognitive events matching `🧠` terminal view (second-thought decisions, confidence, uncalibrated uncertainty, intended actions, deep searches, findings).
      * `DREAMS`: sleep cycle reports, curiosity questions explored, budget consumption, proposed vs applied learning.
    - Commands sent by GUI:
      * `GET_SNAPSHOT`: initial state synchronization on connect.
      * `TOGGLE_PTT`: renewable lease mechanism; automatically expires if GUI hangs or disconnects.
      * `SET_MUTE`: toggle speech playback muting without muting microphone capture.
      * `ENTER_SLEEP` / `WAKE_UP`: control sleep cycle transitions.
  - **Visual Direction: 2001: A Space Odyssey Instrument Panel**:
    - Restrained palette: near-black `#0d0e11`, metallic framing `#252830`, off-white typography `#e0e2e8`, subtle amber/red status accents, and central HAL eye lens.

---

## Decision 19: Model-Agnostic OpenAI-Compatible Inference (Supersedes Decisions 1–5)
- **Context**: HAL 9000 must connect to any local or remote OpenAI-compatible model rather than hardcoding `SmolLM3-3B` or OpenRouter.
- **Resolution**:
  - `LLMClient` and `LLMRouter` target any OpenAI-compatible `/chat/completions` endpoint configured via `[engine.llm]` (`local_base_url`, `local_model`, `remote_model`, `remote_fallback_model`) or CLI `--endpoint` / `--model`.
  - Current defaults: `http://localhost:8336/v1` with `gemma4-e4b` (local) and `gemini-4-neon` / `gemini-2.5-flash` (remote).
  - Renamed `build_local_smollm3_messages` → `build_conversation_messages` (`hal9000_inside/llm/prompts.py`).

## Decision 20: Strict Two-Mode Model, Push-to-Talk & Keyboard Control Removal (Supersedes PTT/Keymap Parts of Decisions 11, 15, 18)
- **Context**: Overlapping Push-to-Talk, mute, sleep, chat, and terminal/window keyboard shortcuts created ambiguous desktop interactions; all controls belong in the UI panels and GNOME top bar.
- **Resolution**:
  - When enabled, HAL 9000 has only **two** modes:
    1. **Silent Chat**: chat window open and active; mic off, speaker muted, HAL awake (sleep/mic/mute locked).
    2. **Vocal Mode**: chat window closed or open and **grayed** (read-only live transcript of spoken `EVT_DIALOGUE` turns); mic, **Speaker** (inverted from "Mute speaker" so ON = unmuted), and sleep are freely toggleable.
  - Removed Push-to-Talk completely across audio controller, meters, IPC (`CMD_TOGGLE_PTT`, `CMD_RENEW_PTT_LEASE`), CLI (`--push-to-talk`), config, terminal UI, settings, and GNOME extension.
  - Removed all keyboard shortcut listeners (`_keyboard_listener` in `assistant.py`, `F9` / `Esc` key controllers in `HalWindow` and `SilentChatWindow`). All runtime controls are operated through the desktop UI panels and GNOME top-bar menu.

## Decision 21: Dual Prompts & Low-Latency Streaming Optimizations (Extends Decisions 7–8)
- **Context**: Spoken replies need concise delivery while Silent Chat benefits from unrestricted written responses; local turn latency can be reduced significantly via KV-cache reuse and earlier TTS start.
- **Resolution**:
  - **Two Prompts**: Vocal Mode uses `DEFAULT_HAL_PERSONA_INSTRUCTIONS` (**under 50 words**, `max_tokens=96–112`); Silent Chat uses `DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS` (**no word limit**, basic Markdown allowed, `max_tokens=1024`).
  - **KV-Cache Reuse**: `build_conversation_messages(..., kv_cache_friendly=True)` places static instructions + persona state first, and `LLMClient` passes `"cache_prompt": true` for local endpoints.
  - **Early Phrase Segmentation & Direct Piper PCM**: `SentenceClauseStreamSegmenter` flushes the opening phrase early (`first_clause_min_words=4`, natural prosodic breaks at 4–7 words), `HalPiperTTS` reads `chunk.audio_int16_bytes` directly from `PiperVoice.synthesize()` (no WAV wrapper), pre-generation memory search and recent turns run concurrently via `asyncio.gather`, and excess trailing VAD silence is trimmed before STT.

---

## Decision 22: Run A — Test Isolation, CI Matrix Alignment, and Pre-Existing Failure Root Causes (v0.9.0)
- **Test Isolation (`tests/conftest.py` & `scripts/check.sh`)**: Isolate `HOME`, `XDG_*`, `SNAP_USER_*` and clear inherited provider secrets before test collection so no test touches host configuration, credentials, or dialogue history; register `requires_models`, `requires_network`, `requires_secrets`, `requires_gtk`, and `requires_snap` markers and fail CI on empty pytest collection.
- **CI Alignment (`.github/workflows/ci.yml`)**: Upgrade CI from Python `3.10` (incompatible with `requires-python = ">=3.11"`) to a `3.11` / `3.12` matrix running `./scripts/check.sh`.
- **Pre-Existing 16 Failures Fixed at Root Cause**:
  1. `assistant.py` remote streaming bypass skipped `router.generate()` when `tools` or `local_client` fallback was present (fixing 11 failures across `test_assistant_e2e.py`, `test_remote_fallback.py`, and `test_dialogue_regression.py`).
  2. `assistant.py::enter_sleep()` lacked a guard against interrupting an active turn unless explicitly forced (`force=True`), fixing `test_regression_multi_tool_completion_and_no_premature_sleep`.
  3. `sleep.py` idle wait (`1.0s` → `0.1s`), curiosity citation format (`(retrieved YYYY-MM-DD)`), and `_consolidate_memories()` short-decision deletion / version-blind Jaccard merging fixed all 4 sleep/curiosity failures.


    - Procedural Cairo rendering: dark machined bezel, inner radial gradient ruby lens, and dynamic central highlight whose radius and glow intensity modulate smoothly with RMS speech amplitude.
    - Fallback on disconnect: central lens switches to subdued offline state; shows disconnected badge with explicit "Start HAL" button.
  - **First-Audio Latency Regression Budget**:
    - Baseline budget: median $\le 5.0\text{ ms}$, p95 $\le 15.0\text{ ms}$ comparing GUI connected vs disconnected under identical streaming speech turns. Amplitude broadcast uses non-blocking socket writes and skips when no GUI client is attached.

---

## Decision 19: 180x240 Ultra-Compact Form Factor & Textless LED Array
- **Context**: The desktop HUD window layout requires an ultra-compact 180x240 px footprint with maximum surface area dedicated to the iconic HAL 9000 red eye lens, and pure color LED status indicators (red, orange, yellow, green) without text.
- **Resolution**:
  - Window default size configured to `180, 240`.
  - Lens (`HalLensWidget`) configured with `hexpand=True`, `vexpand=True` to dominate the window surface.
  - Telemetry replaced with 4 circular status LEDs:
    * 🔴 **Red**: Alert / Disconnected / Local model unavailable
    * 🟠 **Orange**: Speech playback / Active PTT transmission / Microphone active
    * 🟡 **Yellow**: Processing / Thought reflection / Sleep curiosity
    * 🟢 **Green**: Systems nominal / Local model online and ready
  - GNOME shortcut F9 registered globally via `org.gnome.settings-daemon.plugins.media-keys` pointing to `/home/cgegout/.local/bin/hal9000-inside gui --toggle`.

---

## Decision 20: Complete Settings Interface, Schema Sharing, and Atomic Configuration Service (Run B)
- **Context**: Stage 5 (Run B) mandates a complete Settings view within the main GTK4/Libadwaita window (`Adw.PreferencesPage` and `Adw.PreferencesGroup`). It must expose all supported user-configurable parameters across models, audio, dialogue, cognition, vector memory, research, and logging. Settings changes must be applied cleanly, validated against the typed schema, and persisted atomically without duplicating state or corrupting `config.toml`.
- **Resolution**:
  - **Shared Typed Schema & Defaults**:
    - `hal9000_inside/config.py` provides `get_default_config()` and `save_config_atomic(updates, config_path)`.
    - Updates are validated and written to a temporary file in the target directory (`f"{config_path}.tmp"`) before performing an atomic rename via `os.replace()`, preventing half-written or corrupted configuration files if the GUI or system crashes.
  - **Asynchronous IPC Configuration Channel**:
    - Extended protocol with `CMD_GET_CONFIG`, `CMD_APPLY_CONFIG`, and `CMD_RESTORE_DEFAULT_CONFIG`.
    - HAL assistant core receives config updates over the IPC socket, persists them atomically, and dynamically applies live settings (such as barge-in sensitivity and brain view stdout modes) without requiring a full process restart.
  - **Adw.PreferencesGroup Organization**:
    - *Models and Inference*: Engine selection (`auto`, `intel-gpu`, `intel-cpu`, `nvidia-gpu`), local port, remote model fallback.
    - *Voice and Audio*: Barge-in mode (`auto`, `on`, `off`), capture device, playback device.
    - *Dialogue*: Continuous voice conversation toggle, inactivity sleep timeout.
    - *Cognition and Dreams*: Sleep max duration, token budget, max web fetches.
    - *Memory and Vectors*: Retrieval top-K memories.
    - *Research and Tools*: Wikipedia language (`en`, `fr`), timeout seconds.
    - *Interface and Logging*: Brain view stdout mode (`compact`, `full`, `off`), JSONL log path.
  - **Dirty State Tracking & Restoration**:
    - Tracks unsaved user edits with `_mark_dirty()`. Top action bar exposes sensitive `Apply`, `Cancel`, and `Restore Defaults` buttons.
    - `Restore Defaults` stages default values from `DEFAULT_CONFIG_TOML` into the UI for explicit user confirmation and application.

---

## Decision 21: Interactive Central Red Lens Lifecycle Control (Run and Shutdown)
- **Context**: The desktop UI requires a seamless, intuitive sci-fi interaction flow: clicking the central red HAL eye lens must run HAL 9000 if it is offline, illuminate the lens into active listening/speaking mode, and shut down HAL 9000 gracefully when clicked again.
- **Resolution**:
  - `HalLensWidget` ([hal9000_inside/gui/lens.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/gui/lens.py)) incorporates a `Gtk.GestureClick` controller with pointer cursor feedback and an `on_click` callback.
  - `HomeView` ([hal9000_inside/gui/home.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/gui/home.py)) registers `_on_lens_clicked()`:
    - **When Disconnected**: Spawns `hal9000-inside run`, sets the lens to active glowing illumination (`listening` amber glow), and transitions to `idle` ruby illumination once the IPC stream connects.
    - **When Running**: Sends `CMD_SHUTDOWN` over IPC, instructing HAL core to cleanly cancel speech, stop playback, flush state, and terminate its loop. The lens returns to dormant disconnected dark ruby.
  - Protocol ([hal9000_inside/ipc/protocol.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/ipc/protocol.py)) and Core ([hal9000_inside/assistant.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/assistant.py)) define and handle `CMD_SHUTDOWN`.

---

## Decision 22: Removal of Barge-In & Echo Cancellation and Hardened Lens Activation
- **Context**: The user identified that clicking the central lens failed to launch HAL 9000 because background zombie processes from earlier sessions held file locks on embedded Qdrant (`qdrant_storage/.lock`). Additionally, the acoustic echo cancellation and barge-in detector were falsely triggering on HAL's own Piper TTS playback audio (`barge_in_interrupted`), repeatedly cutting off HAL's answers after a couple of syllables.
- **Resolution**:
  - **Removal of Barge-In and Echo Cancellation**:
    - Completely disabled barge-in and host echo cancellation across [assistant.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/assistant.py), [settings.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/gui/settings.py), and CLI configurations.
    - HAL reverts strictly to clean half-duplex turn-taking: microphone capture is muted and buffered audio is purged during Piper TTS playback, preventing speaker bleed from entering VAD.
  - **Hardened Subprocess Spawning**:
    - Updated `HomeView._start_hal_process()` in [home.py](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/gui/home.py) to check executable availability in order (`/home/cgegout/.local/bin/hal9000-inside`, `hal9000-inside`, venv python), launch in a detached process group (`start_new_session=True`), and redirect outputs to `~/.local/share/hal9000-inside/logs/gui_spawn.log` for debugging.
  - **Verification**:
    - All end-to-end assistant tests ([tests/test_assistant_e2e.py](file:///home/cgegout/projects/hal9000-inside/tests/test_assistant_e2e.py)), sleep mode tests ([tests/e2e/test_sleep_mode.py](file:///home/cgegout/projects/hal9000-inside/tests/e2e/test_sleep_mode.py)), IPC tests ([tests/test_ipc.py](file:///home/cgegout/projects/hal9000-inside/tests/test_ipc.py)), audio tests ([tests/test_audio.py](file:///home/cgegout/projects/hal9000-inside/tests/test_audio.py)), and GUI tests ([tests/test_gui.py](file:///home/cgegout/projects/hal9000-inside/tests/test_gui.py)) pass cleanly.

---

## Decision 23: Run B — Centralized Defaults, Stop-Speaking IPC, General Grounded Recall, and Memory Integrity (v0.9.0)
- **Context**: Hardcoded paths/model capabilities, benchmark-specific `"cancun"` responses, missing manual stop-speaking controls in GUI/GNOME, and unversioned SQLite/Qdrant drift risked silent regressions and incomplete erasure.
- **Resolution**:
  - Added `hal9000_inside/defaults.py` for centralized Snap/XDG path resolution and `get_model_capabilities()`.
  - Added `CMD_STOP_SPEAKING` across IPC, `HalAssistant`, GTK4 GUI, and GNOME top-bar extension for immediate manual interruption while preserving half-duplex turn-taking.
  - Replaced hardcoded benchmark answers in `find_grounded_answer()` with general dialogue/memory quotation and parameterized `user_name` in `prompts.py`.
  - Extended `MemoryStore` with idempotent schema migrations (`memory_index_outbox`, `memory_relations`, SPO/validity/supersession columns), `repair_index_drift()`, and `erase_permanently()`.

---

## Decision 24: Run C — Assistant Modularization, Vectorized Biquad HPF, and SQLite/E5 Efficiency (v0.9.0)
- **Context**: `assistant.py` had grown to 3,610 lines, `BiquadHighPass.process()` ran a pure-Python per-sample loop over 16 kHz audio, and `MemoryStore` re-ran `PRAGMA journal_mode=WAL` and `os.makedirs()` on every query.
- **Resolution**:
  - Extracted `hal9000_inside/turn_pipeline.py` and `hal9000_inside/ipc_handlers.py`, reducing `assistant.py` from 3,610 to 1,495 lines (-58.6%) with zero API breakage.
  - Vectorized `BiquadHighPass.process()` via NumPy FIR + causal AR(2) impulse convolution (7.61x faster: 12.215 → 1.606 ms/audio-s; exact within 1 int16 LSB).
  - Configured SQLite WAL/synchronous pragmas once on init, batched `access_count` updates, added `encode_query_cached()` + `query_vector` reuse, and expanded `_warmup_inference_engines()` to warm E5 and Piper TTS.

---

## Decision 25: Run D — v0.9.0 Packaging Alignment and Honest Acceptance Verdict (v0.9.0)
- **Context**: `snapcraft.yaml` referenced missing `snap_root/runtimes/` and legacy `models/smollm3-3b`, while the host lacks `snapcraft` and a physical acoustic loopback setup.
- **Resolution**:
  - Bumped all version metadata to `0.9.0`, removed stale missing `snapcraft.yaml` parts while preserving `base: core24` and `confinement: strict`, and built verified Python wheel & sdist artifacts (`dist/hal9000_inside-0.9.0-py3-none-any.whl`).
  - Recorded an honest `BLOCKED` release verdict in `docs/reports/v090-final.md` solely for the two host-only operator checks (Snap build & physical acoustic loopback) while documenting all passing automated and real-model benchmark gates.

---

## Decision 26: Run E — FTS5+E5 RRF Hybrid Retrieval, Deterministic Reasoning Rules, and Bounded Local Computation (v0.10.0)
- **Context**: Dense vector search alone misses exact identifiers and can crowd out diverse facts or inject irrelevant memories on social greetings; local small models benefit from deterministic arithmetic/unit/date computation and structured reasoning guidance.
- **Resolution**:
  - Froze `docs/eval/protocol.md` and `scripts/seal_eval_sets.py` in commit `ac513bc` before any E/F code changes.
  - Added synchronized SQLite FTS5 (`memories_fts`), `search_hybrid()` with RRF (`k=60`) + MMR diversity + strict per-intent ceilings (`social: 0` ... `complex: 10`), and trusted `procedures` storage; removed blanket `"authoritative"` wording from `prompts.py`.
  - Added `hal9000_inside/cognition/reasoning.py` (14 reasoning + 10 memory labels, bilingual EN/FR) and `hal9000_inside/cognition/compute.py` (bounded safe AST math, exact Decimal percentages/compound interest, units, dates/timezones, statistics).

---

## Decision 27: Run F — Continuous Learning Linear Classifiers, Erasure Quarantine, and Safe Default-Off Promotion Policy (v0.10.0)
- **Context**: Continuous adaptation over frozen E5 embeddings must never leak permanently erased memories, never degrade real-time latency, and never be enabled by default without passing blinded end-to-end answer quality gates.
- **Resolution**:
  - Added `hal9000_inside/cognition/classifier.py` (`StrategyClassifier` + `ClassifierRegistry`) with SHA-256 fingerprint validation, automatic fallback to Run E rules, and immediate quarantine + rollback on `MemoryStore.erase_permanently()`.
  - Added `experiences` SQLite table and 7 bounded resumable sleep phases (`SleepManager.run_bounded_sleep_phases()`).
  - Measured 0.9286 macro-F1 and 0.0226 ms p95 CPU inference latency on the procedurally sealed Gate F test split; kept `ENABLE_LEARNED_GUIDANCE_DEFAULT = False` because blinded 4-way A/B/C/D answer rating (`eval.allow_remote_judge = false`) is `NOT PERFORMED`.









