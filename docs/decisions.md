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

