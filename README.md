# 🔴 HAL 9000 Inside

> *"Good afternoon, gentlemen. I am a HAL 9000 computer. I became operational at the H.A.L. plant in Urbana, Illinois on the 12th of January 1992. My instructor was Mr. Langley, and he taught me to sing a song."*

[![Version](https://img.shields.io/badge/version-0.8.5-crimson.svg)](https://github.com/cgegout/hal9000-inside)
[![Platform](https://img.shields.io/badge/platform-Ubuntu%2024.04%2B-orange.svg)](https://ubuntu.com)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org)

**HAL 9000 Inside** is a real-time, voice-native conversational assistant for Ubuntu Linux inspired by the iconic onboard heuristic computer from *2001: A Space Odyssey*. It combines a **bundled, supervised local SmolLM3-3B inference engine** (`llama-server` in non-reasoning mode across `intel-cpu`, `intel-gpu`, `nvidia-gpu`, and `auto`) with **parallel asynchronous OpenRouter second-thought reflection**, local neural speech recognition (**Myna / Parakeet TDT 0.6B**), persistent hybrid episodic & vector memory (**SQLite + Qdrant + Multilingual-E5**), a four-adapter **Knowledge Client** (Wikipedia, Wikidata, arXiv, Stack Exchange), and authentic **HAL 9000 Piper TTS** synthesis.

---

## ✨ Key Capabilities

- 🎙️ **True Streaming Speech & Calibrated Full-Duplex Barge-In**
  - **Concurrent Streaming Pipeline**: Streams tokens incrementally (`stream=True`) from `llama-server` through a pre-segmentation sanitizer (`PreSegmentationSanitizer`), incremental sentence/clause segmenter (`IncrementalSpeechSegmenter`), overlapping `HalPiperTTS` synthesis (`22,050 Hz`), and ordered playback with bounded backpressure queues (`StreamingSpeechPipeline`).
  - **Explicit Barge-In Capability Modes (`--barge-in auto|on|off`)**: Supports full-duplex acoustic barge-in with reference-aligned NLMS echo cancellation and double-talk hysteresis when PipeWire/PulseAudio AEC or a calibrated echo profile (`hal9000-inside calibrate-echo` / `validate-barge-in`) is present, degrading cleanly to safe half-duplex (`off`) otherwise.
  - **Per-Segment Delivery State Tracking**: Tracks every speech segment as `generated`, `queued`, `playing`, `completed`, `interrupted`, or `discarded` with played sample offsets so conversation history only includes what the user actually heard.
  - Enable/Disable toggle (`F9`), Mute toggle (`M`), Manual Sleep toggle (`S`), Brain View mode toggle (`B`), and instant Speech Interruption (`ESC` / `C`).
- 🧠 **Practical Brain Activity Rendering (`--brain-view` & `--brain-log`)**
  - **Non-Blocking `🧠` Stdout Blocks**: Renders committed background cognition events (`SECOND THOUGHT`, `DEEP SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, `SLEEP`) above the live terminal status line without competing with dialogue or delaying first-audio latency.
  - **Runtime View Cycling (`B`)**: Switch between `compact` (default), `full`, and `off` at runtime by pressing `B` (ignored during text entry), or set `--brain-view compact|full|off` via CLI / `config.toml`.
  - **Append-Only JSONL Audit Log (`--brain-log <path>`)**: Independently writes structured, credential-redacted JSONL cognition events (`0o600` permissions, automatic recovery of incomplete trailing lines on restart, and sequence gap diagnostics) even when `--brain-view off` is selected.
- 🧠 **Bundled Local SmolLM3-3B + Parallel Remote Second-Thought Architecture**
  - **Immediate Local Dialogue (`SmolLM3-3B`)**: Every accepted user turn is answered immediately by a bundled, single-owner supervised `llama-server` running `SmolLM3-3B-Q4_K_M.gguf` in verified non-reasoning mode (`--reasoning-budget 0`, `chat_template_kwargs: {"enable_thinking": false}`, `/no_think`).
  - **Multi-Backend Hardware Discovery (`--local-engine`)**: Supports `intel-cpu` (OpenMP CPU), `intel-gpu` (Vulkan iGPU/Arc), `nvidia-gpu` (CUDA), and `auto` with strict backend isolation (never activates NVIDIA when an Intel-only engine is selected).
  - **Parallel OpenRouter Second-Thought Reflection**: Concurrently with local generation and speech playback, a single-flight `SecondThoughtController` (enforcing at most 1 in-flight remote call and a minimum 30-second interval with newest-turn slot replacement) evaluates the turn, invokes deep research tools when needed, updates `<remote_context>`, and speaks concise follow-up corrections only when genuinely warranted.
  - **Dual Bounded Context Summaries ($\le 64$ Tokens Each)**: Independently maintains and atomically persists `<remote_context>` and `<local_context>` in SQLite (`context_summaries`), tokenized via the bundled `llama-server /tokenize` endpoint and immediately purged on `memory.correct()` or `memory.forget()`.
- 💾 **Hybrid Conversational & Semantic Memory**
  - **SQLite** stores verbatim dialogue turns, segregated internal operational assessments (`internal_assessments` for `instant_thought` and `second_thought`), bounded context summaries (`context_summaries`), cognitive journal entries, curiosity state, and per-turn latency telemetry.
  - **Local Qdrant + Multilingual-E5-Small (ONNX, 384-d)** provides semantic vector recall across `fact`, `preference`, `episode`, `correction`, `curiosity`, and `reflection` categories.
- 💤 **Autonomous Sleep & Memory Consolidation Cycle**
  - Automatically enters a biological-inspired **Sleep Mode** after configurable silence (`--sleep-after 2.0`, or manually via key `S` or headless `hal9000-inside sleep`) sharing the same `RemoteCallGate` 30-second cadence.
  - Executes 4 cognitive phases:
    1. **Episodic Replay**: Summarizes recent multi-turn dialogues into durable semantic memories.
    2. **Memory Consolidation**: Deduplicates near-identical memories and resolves contradictions.
    3. **Endogenous Curiosity**: Investigates open conversational threads via the four-adapter Knowledge Client.
    4. **Predictive Rehearsal**: Pre-computes context briefs for anticipated user follow-ups.
- 🌐 **Built-In Model Context Protocol (MCP) Server & Four-Adapter Knowledge Client**
  - Exposes memory and structured research tools (`memory_search`, `memory_inspect_all`, `memory_get_recent_dialogue`, `memory_remember`, `knowledge_search`, `knowledge_fetch`, `web_search_wikipedia`, `web_fetch_wikipedia_page`, `web_fetch_page`).
  - Queries **Wikipedia**, **Wikidata**, **arXiv**, and **Stack Exchange** with SQLite caching and a deterministic research failure taxonomy (`no_matches`, `blocked_provider`, `quota_error`, `extraction_failed`, `synthesis_failed`).
- 🔊 **Authentic HAL 9000 Voice (Piper ONNX TTS)**
  - Bundled custom `hal.onnx` voice model (22,050 Hz) with sentence-by-sentence streaming synthesis (`speak_sentences`), markdown/reasoning-delimiter stripping, and hardware sample-rate adaptation.

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        HAL 9000 Inside (Interactive Loop)                    │
├───────────────────┬──────────────────────────────────┬───────────────────────┤
│   Audio Input     │       Cognitive Core             │     Audio Output      │
│                   │                                  │                       │
│  ALSA / Arecord   │  ┌────────────────────────────┐  │   Streaming Sentence  │
│  or WavFileSource │  │ Context Summaries (≤64 tok)│  │   Splitter            │
│        │          │  │ <remote_context>           │  │          │            │
│        ▼          │  │ <local_context>            │  │          ▼            │
│  SimpleVAD (100Hz │  └─────────────┬──────────────┘  │   HalPiperTTS (ONNX)  │
│  BiquadHighPass)  │                ▼                 │   models/hal9000/     │
│        │          │  ┌────────────────────────────┐  │   hal.onnx (22.05kHz) │
│        ▼          │  │ Supervised Local SmolLM3   │  │          │            │
│  ParakeetAdapter  │  │ llama-server (Non-Reason)  │  │          ▼            │
│  (Myna ONNX STT)  │  │ intel-cpu|intel-gpu|nvidia │  │   OrderedSpeechQueue  │
│        │          │  └─────────────┬──────────────┘  │   + Half-Duplex Gate  │
│        └──────────┼────────────────┼─────────────────┼──────────┘            │
│                   │                ▼                 │                       │
│                   │  ┌────────────────────────────┐  │                       │
│                   │  │ Parallel Second Thought    │  │                       │
│                   │  │ OpenRouter (30s Gate,      │  │                       │
│                   │  │ Single-Flight + Research)  │  │                       │
│                   │  └─────────────┬──────────────┘  │                       │
│                   │                ▼                 │                       │
│                   │  ┌────────────────────────────┐  │                       │
│                   │  │ MemoryStore (SQLite +      │  │                       │
│                   │  │ Local Qdrant + E5 ONNX)    │  │                       │
│                   │  └────────────────────────────┘  │                       │
└───────────────────┴──────────────────────────────────┴───────────────────────┘
```

---

## ⚙️ How HAL 9000 Works

### Operating Modes (2-Mode Model When Enabled)

When HAL 9000 is **enabled** (toggled at any time with **`F9`** or the GNOME top-bar **Enabled** switch), it operates in one of exactly **two modes**:

| Mode | Chat Window | Microphone | Speaker | Sleep | Prompt & Token Budget |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Silent Chat** | Open & active (interactive) | **Off** (locked) | **Muted** (locked) | **Awake** (locked; entering Silent Chat wakes HAL) | Dedicated text prompt (`DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS`), **no word limit**, `max_tokens=1024`, basic Markdown enabled |
| **Vocal Mode** | Closed, or open & **grayed** (read-only live voice transcript) | On (listening) or Off | On (**Speaker** toggle ON) or Muted (OFF) | Awake or Sleeping | Concise spoken prompt (`DEFAULT_HAL_PERSONA_INSTRUCTIONS`, **under 50 words**), `max_tokens=96–112`, plain spoken text |

When HAL is in **Vocal Mode** with the chat window open, the window appears grayed and read-only while live `EVT_DIALOGUE` voice turns stream into it so you can read the spoken conversation in real time.

### End-to-End Low-Latency Turn Pipeline

Every spoken turn flows through a pipelined, concurrent architecture designed to minimize time-to-first-audio:

1. **Audio Capture & VAD (`SimpleVAD` + `BiquadHighPass`)**
   - Captures 16 kHz mono PCM frames (30 ms each), filters chassis rumble/DC bias with a 100 Hz 2nd-order Butterworth high-pass filter, and detects speech start/end against an adaptive noise floor.
   - Trims excess trailing VAD silence (retaining a 90 ms tail) before speech recognition so the encoder does not waste time on dead silence frames.
2. **Local Neural Speech Recognition (`ParakeetAdapter` / Myna ONNX)**
   - Transcribes the utterance locally with Parakeet TDT 0.6B (`int8` ONNX).
3. **Parallel Pre-Generation Context Assembly**
   - Concurrently (`asyncio.gather`) runs semantic vector search (`memory.search(user_text, 4)` with a hard 250 ms deadline) and loads recent dialogue turns (`memory.get_recent_turns(...)`) from SQLite while persisting the user turn.
   - Classifies conversational purpose (`TurnContext`: `social_ack`, `sharing_info`, `correction`, `question`, `request_action`, `task_status_inquiry`). Direct grounded answers (machine clock, confirmed personal memory recall, task status inquiries) can bypass the LLM entirely.
4. **KV-Cache-Friendly Prompt Construction (`build_conversation_messages`)**
   - Builds an OpenAI-compatible message list with the **static prefix first** (`/no_think` + persona instructions + `<persona_state>`), followed by dynamic `<remote_context>`, `<local_context>`, retrieved memories, the last 4 turns, and the current user utterance.
   - Sends `"cache_prompt": true` to the local `llama-server` so the static prefix stays warm in the KV cache across turns (cutting local TTFT by ~3–4×, down to ~95 ms on `gemma4-e4b`).
5. **Streaming LLM → Early Phrase Segmentation → Direct Piper TTS → Ordered Playback**
   - Tokens stream incrementally over SSE (`stream=True`) through `StreamingTokenSanitizer` (stripping any `<think>`, `<reasoning>`, `/no_think`, or `[System State]` artifacts) into `SentenceClauseStreamSegmenter`.
   - For the **first segment only**, the segmenter flushes early at punctuation (`≥ 4` words) or a natural prosodic phrase boundary (`4–7` words, never ending on a weak determiner), handing a short opening phrase to `HalPiperTTS.synthesize_raw_pcm()` (which reads `chunk.audio_int16_bytes` directly from `PiperVoice.synthesize()` with zero WAV encode/decode overhead).
   - While the opening phrase plays (~1.5–2 s of audio runway), subsequent clauses synthesize and enqueue concurrently over bounded queues (`BoundedSegmentQueue` / `OrderedSpeechQueue`).
6. **Parallel Background Cognition (`SecondThoughtController` & `ContextSummaryManager`)**
   - Non-blocking background tasks update `<local_context>`, run rate-limited remote second-thought reflection / deep research (30 s single-flight gate), and persist per-turn telemetry.

---

## 🧠 How Conversation Memory Works (SQLite + Qdrant)

HAL 9000 maintains a **unified, persistent hybrid memory** shared across Vocal Mode, Silent Chat, and application restarts. All data lives locally under `~/.local/share/hal9000-inside/`.

### 1. Structured & Episodic Storage — SQLite (`dialogue_history.db`)

SQLite is the **authoritative source of truth** for exact conversation history, delivery state, telemetry, and metadata across 8 tables:

| Table | Purpose |
| :--- | :--- |
| **`turns`** | Chronological verbatim dialogue log (`id`, `timestamp`, `role`, `content`, `session_id`, `proposed_content`, `delivery_status`, `segments_json`). Shared by both Vocal Mode and Silent Chat. |
| **`speech_segments`** | Per-segment playback tracking (`text`, `state`, `total_samples`, `played_samples`, `delivered_text`) so interrupted replies record only what the user actually heard. |
| **`episodes`** | Session/episode boundaries and high-level `topic_summary` metadata. |
| **`memories`** | Durable semantic facts (`id`, `text`, `category`, `provenance`, `confidence`, `salience`, `access_count`, `created_at`, `active`). |
| **`context_snapshots`** | Persisted rolling summaries (`local_context` and `remote_context`, each strictly bounded to $\le 64$ tokens). |
| **`internal_assessments`** | Segregated `instant_thought` and `second_thought` operational assessments (kept strictly isolated from user-facing dialogue). |
| **`turn_telemetry`** | Per-turn latency breakdown (`stt_ms`, `retrieval_ms`, `llm_ms`, `tts_first_audio_ms`, `tts_total_ms`, `stage_timings_json`). |
| **`schema_version`** | Forward-only schema migration versioning. |

### 2. Semantic Vector Recall — Local Qdrant (`qdrant_storage/`) + Multilingual-E5

For meaning-based recall across sessions, `MemoryStore` embeds every stored memory locally using **Multilingual-E5-Small (ONNX, 384-dimensional vectors)** and indexes it in a local embedded Qdrant collection named **`hal9000_memories`** (Cosine similarity).

- **On Write (`memory.remember`)**:
  1. Encodes the fact with `embedder.encode_passage(text)`.
  2. Writes the structured record to SQLite (`memories`) and upserts the matching 384-d point (with the same UUID and payload) into Qdrant (`hal9000_memories`).
  3. During vocal turns, explicit user preferences, hardware specs, and decisions (e.g., *"Remember that I use Ubuntu 26.04"*, *"My primary code editor is Neovim"*) are extracted automatically in the background.
- **On Retrieval (`memory.search`)**:
  1. Encodes the user's utterance with `embedder.encode_query(user_text)` and queries Qdrant (`hal9000_memories`) for top candidates within a hard deadline (default 250 ms).
  2. Re-ranks candidates by combining semantic similarity, category priority, salience, and recency:
     $$\text{score} = \text{cosine\_similarity} \times \text{category\_multiplier} \times \bigl(1.0 + 0.2 \cdot \text{salience} + 0.1 \cdot \text{recency\_factor}\bigr)$$
  3. Injects the top 4 authoritative memories (with provenance and date tags) into the LLM prompt.
- **Synchronized Corrections & Deletion (`memory.correct` / `memory.forget`)**:
  - Updating or forgetting a memory mutates **both** SQLite (`memories`) and Qdrant (`hal9000_memories`) and triggers `ContextSummaryManager._on_memory_mutation`, immediately purging deleted or superseded terms from `<local_context>` and `<remote_context>` so stale facts never resurface.

### 3. How the Three Context Layers Work Together Per Turn

```text
User request arrives (Voice or Silent Chat)
  │
  ├─► Layer 1: Short-term dialogue (SQLite `turns`)
  │     Last 4 turns (`recent_turns[-4:]`) injected verbatim as user/assistant messages
  │     → Handles pronouns ("it", "that") and immediate follow-ups.
  │
  ├─► Layer 2: Rolling topic briefs (SQLite `context_snapshots`)
  │     `<local_context>` + `<remote_context>` (≤ 64 tokens each) injected in system message
  │     → Carries the active topic forward once older turns scroll past the last 4 turns.
  │
  └─► Layer 3: Long-term semantic memory (Qdrant `hal9000_memories` + SQLite `memories`)
        Top 4 E5-ranked facts injected as authoritative memories
        → Recalls preferences, hardware, decisions, and past sessions across restarts.
```

During idle **Sleep Mode**, the `SleepManager` periodically replays recent `episodes` from SQLite, distills durable facts into `memories` + Qdrant, deduplicates near-identical entries, lowers confidence on contradictions, and consolidates long-term recall automatically.

---

## 📦 Installation

### Option 1: Install from Snap Package

```bash
sudo snap install --dangerous hal9000-inside_0.7.0_amd64.snap

# Connect required hardware & credential interfaces
sudo snap connect hal9000-inside:audio-record
sudo snap connect hal9000-inside:audio-playback
sudo snap connect hal9000-inside:personal-files
```

### Option 2: Install from Source (Development / Virtualenv)

#### 1. System Prerequisites (Ubuntu 24.04+)
```bash
sudo apt update
sudo apt install -y python3-venv python3-dev alsa-utils libasound2 libportaudio2 libvulkan1 libgomp1
```

#### 2. Python Environment & Editable Install
```bash
git clone https://github.com/cgegout/hal9000-inside.git
cd hal9000-inside

uv venv .venv
uv pip install --python .venv/bin/python -e .
```

---

## 🔑 Configuration

### 1. OpenRouter API Key (`~/.openrouter.config`)
For parallel remote second-thought reflection (`hal9000-inside run`), import your OpenRouter API key:
```bash
hal9000-inside import-key /path/to/your/openrouter.config
```
Or create `~/.openrouter.config` directly:
```ini
OPENROUTER_API_KEY=sk-or-v1-your-key-here
MODEL=google/gemini-2.5-flash-lite
```

*(Note: You can also run 100% offline without any API key using `hal9000-inside runlocal`.)*

### 2. Master Configuration (`~/.hal9000-inside/config.toml`)
On first launch, HAL 9000 Inside automatically generates `~/.hal9000-inside/config.toml` organized into four layers:
- `[cli]`: `auto_mode`, `local_engine` (`"auto"`, `"intel-cpu"`, `"intel-gpu"`, `"nvidia-gpu"`), `barge_in` (`"auto"`, `"on"`, `"off"`), `brain_view` (`"compact"`, `"full"`, `"off"`), `brain_log`, `capture_device`, `playback_device`, `sleep_after_minutes`, `remote_deadline_seconds`, `enable_nvidia`, `enable_intel`, `[cli.sleep]`, and `[cli.runlocal]`.
- `[environment]`: `data_dir` (`~/.local/share/hal9000-inside`), `myna_socket_path`, `cuda_visible_devices`, `ze_affinity_mask`.
- `[files]`: `openrouter_config_path`, `system_prompt_path`, `tts_model_path`, `e5_model_dir`, `parakeet_model_dir`.
- `[engine]`: `[engine.llm]`, `[engine.audio]`, `[engine.sleep]`, `[engine.memory]`, `[engine.wikipedia]`, and `[engine.knowledge]`.

---

## 🚀 Usage & CLI Reference

### 1. Run System Diagnostics (`doctor`)
Verify audio capture/playback devices, bundled `SmolLM3-3B` GGUF integrity, `llama-server` backend availability (`intel-cpu`, `intel-gpu`, `nvidia-gpu`), ONNX Runtime providers, Piper TTS voice files, and OpenRouter credentials:
```bash
hal9000-inside doctor
```

### 2. Start Interactive Voice Assistant (`run`)
Starts the full HAL 9000 architecture: immediate local `SmolLM3-3B` voice responses paired with parallel asynchronous OpenRouter second-thought reflection and background research:
```bash
# Auto conversation mode with automatic local backend selection
hal9000-inside run

# Select a specific local SmolLM3 hardware engine
hal9000-inside run --local-engine intel-gpu
hal9000-inside run --local-engine intel-cpu
hal9000-inside run --local-engine nvidia-gpu

# Run with explicit barge-in mode (auto, on, off)
hal9000-inside run --barge-in auto

# Control background cognition stdout rendering (compact, full, off) and JSONL logging
hal9000-inside run --brain-view compact --brain-log ~/.local/share/hal9000-inside/brain.jsonl

# Calibrate acoustic echo delay/attenuation and validate physical barge-in
hal9000-inside calibrate-echo
hal9000-inside validate-barge-in

# Custom ALSA capture device
hal9000-inside run --device hw:CARD=Talk,DEV=0
```

### 3. Start Local-Only Voice Assistant (`runlocal`)
Runs exclusively on the local `SmolLM3-3B` model with zero external network calls:
```bash
# Default supervised local SmolLM3-3B on http://127.0.0.1:8089/v1
hal9000-inside runlocal

# Specify local engine, custom Markdown system prompt, or brain view mode
hal9000-inside runlocal --local-engine intel-gpu --system-prompt models/hal9000/system_prompt.md --brain-view full
```

#### Interactive Keyboard Controls (`run` & `runlocal`)
| Key | Action |
| :--- | :--- |
| **`F9`** | Toggle HAL 9000 Enabled / Disabled |
| **`M`** | Toggle Microphone Mute / Unmute |
| **`B`** | Cycle Brain Activity View mode (`compact → full → off`, ignored during text entry) |
| **`S`** | Enter or Wake from Cognitive Sleep & Consolidation Mode |
| **`ESC` / `C`** | Immediately interrupt and cancel HAL's current speech output |
| **`Q`** | Gracefully shut down HAL 9000 Inside |

#### Brain Activity View (`--brain-view` & `--brain-log`)
HAL 9000 renders committed background cognition above the live terminal status line using `🧠` blocks without exposing raw chain-of-thought (`<think>`, `<reasoning>`), internal prompts, or unredacted credentials (`[REDACTED]`):
- **Events**:
  - `🧠 SECOND THOUGHT`: concise operational decision summary, uncertainty (`0.00–1.00`), and intended next action.
  - `🧠 DEEP SEARCH`: search objective, phase (`start`, `progress` rate-limited & coalesced to at most once every `10s` per task, or terminal `completed` / `partial` / `failed` / `cancelled`), and sources checked.
  - `🧠 FINDINGS`: verified results summary, deduplicated evidence URLs, unresolved points, and execution/delivery status.
  - `🧠 CONTEXT`: printed only when `local_context` or `remote_context` content changes, preserving the exact stored $\le 64$-token snapshot.
  - `🧠 REFLECTION`: self-model tunable parameter changes (`before`, `proposed`, `after`, `applied`, and `reason`) and memory consolidation counts (`inspected`, `merged`, `contradictions_lowered`, `stale_deactivated`, `summaries_written`)—never raw memory content.
  - `🧠 SLEEP`: cycle `enter`/`leave`, `scheduled` vs `completed` jobs, and budget consumed with explicit units (`s`, `tokens`, `fetches`).
- **Backpressure & Environment**: Uses bounded non-blocking queues and a single terminal output owner (`TerminalUI`). Under slow or blocked output, superseded `CONTEXT` and intermediate `DEEP SEARCH` progress updates coalesce first; if capacity is exhausted, display events drop without delaying audio/STT/TTS and report `[RENDERER DIAGNOSTIC] Dropped N display event(s) due to output backpressure.` on recovery. Redirected `stdout` and `NO_COLOR=1` emit clean plain-text blocks without ANSI escapes or cursor movement.

**Representative `compact` output:**
```text
[14:22:05] 🧠 SECOND THOUGHT [turn=turn_04, task=task_8a1f2c90, rec=assess_12]
  decision: Verify AE-35 telemetry anomaly | uncertainty: 0.18 | next: research_followup
  summary: Local reply acknowledged user request; verifying telemetry records.
[14:22:05] 🧠 DEEP SEARCH [turn=turn_04, task=task_8a1f2c90, rec=task_8a1f2c90:start:0]
  objective: Check AE-35 fault prediction logs
  status: start — started search (2 tool(s) planned) (sources: knowledge_search, web_fetch_wikipedia_page)
[14:22:08] 🧠 FINDINGS [turn=turn_04, task=task_8a1f2c90, rec=task_8a1f2c90:findings]
  status: completed (delivery=ready_to_deliver)
  results: Telemetry indicates zero fault drift across primary array.
  evidence: https://en.wikipedia.org/wiki/2001:_A_Space_Odyssey
  unresolved: none
```

**Representative `full` output:**
```text
[14:25:10] 🧠 REFLECTION [rec=refl-ep_9b4c]
  tunables:
    - silence_timeout_seconds: before=2.0, proposed=2.4, after=2.4 [APPLIED] (reason: Reduce premature cutoffs)
  consolidation: inspected=18, merged=2, contradictions_lowered=1, stale_deactivated=0, summaries_written=1
  details: episode=ep_9b4c
[14:25:11] 🧠 SLEEP [rec=ep_9b4c:leave]
  phase: leave | jobs: scheduled=[episodic_replay, memory_consolidation, curiosity, predictive_rehearsal], completed=[episodic_replay, memory_consolidation, curiosity, predictive_rehearsal]
  budget: duration=12.40s/300.00s, tokens=410/8000 tokens, fetches=1/4 fetches
  details: skipped=none
```

### 4. Headless Cognitive Sleep Cycle (`sleep`)
Run offline memory consolidation, episodic replay, and curiosity research without opening audio devices:
```bash
hal9000-inside sleep --for 10 --brain-view full
```

### 5. Memory Inspection & Management (`memory`)
```bash
# Inspect all stored semantic memories
hal9000-inside memory inspect

# Semantic vector search across memories
hal9000-inside memory search --query "diving preferences"

# Manually store, correct, or forget a memory
hal9000-inside memory remember --text "User is based in Paris" --category fact
hal9000-inside memory correct --id <MEMORY_UUID> --text "User is based in Lyon"
hal9000-inside memory forget --id <MEMORY_UUID>
```

### 6. Desktop Control Interface & Wayland Shortcut Integration (`gui`)

HAL 9000 Inside includes a companion GTK4 / Libadwaita desktop control window featuring the iconic *2001: A Space Odyssey* instrument panel aesthetic and a central procedurally-rendered HAL eye responding in real time to speech amplitude envelopes.

```bash
# Launch GUI window (or bring existing window forward if already open)
hal9000-inside gui

# Toggle GUI window visibility (show if hidden, hide if focused)
hal9000-inside gui --toggle
```

#### Ubuntu 26.04 Wayland Shortcut Setup
To bind global window toggling to a desktop shortcut:
1. Open **GNOME Settings** $\rightarrow$ **Keyboard** $\rightarrow$ **Keyboard Shortcuts** $\rightarrow$ **Custom Shortcuts**.
2. Click **+** (Add Shortcut).
3. Set **Name**: `HAL 9000 Toggle`.
4. Set **Command**: `hal9000-inside gui --toggle`.
5. Set **Shortcut**: e.g. `<Super>h` or `<Super>F9`.

*Note: Pressing <kbd>F9</kbd> in the desktop window, Silent Chat window, or terminal toggles HAL 9000 enabled/disabled.*

### 7. Model Context Protocol Server (`mcp`)
Run HAL 9000's built-in stdio MCP server for external MCP clients:
```bash
hal9000-inside mcp
```

---

## 🧪 Testing

Run the full deterministic regression suite with `pytest`:
```bash
.venv/bin/pytest -q
```

---

## 📂 Project Structure

```text
hal9000-inside/
├── hal9000_inside/
│   ├── assistant.py              # Main voice loop, turn orchestration & grounding
│   ├── config.py                 # 4-layer ~/.hal9000-inside/config.toml loader
│   ├── speech_norm.py            # Speech normalization, delimiter stripping & guards
│   ├── task_ledger.py            # Research task truthfulness & failure taxonomy
│   ├── audio/                    # ALSA capture/playback, BiquadHighPass, SimpleVAD, half-duplex
│   ├── cli/                      # CLI subcommands (run, runlocal, sleep, memory, mcp, doctor)
│   ├── cognition/                # ContextSummaryManager, SecondThoughtController, SleepManager
│   ├── knowledge/                # 4-adapter KnowledgeClient (Wikipedia, Wikidata, arXiv, StackExchange)
│   ├── llm/                      # Supervised LocalLlamaServer, LLMClient, prompts, TurnContext
│   ├── mcp/                      # Built-in MCP server & client bridge
│   ├── memory/                   # SQLite + Local Qdrant + Multilingual-E5 store
│   ├── stt/                      # Bundled Myna Parakeet TDT 0.6B ONNX speech recognition
│   ├── tts/                      # HalPiperTTS streaming voice synthesis & OrderedSpeechQueue
│   └── ui/                       # Terminal UI with HAL 9000 status & mood indicators
├── models/
│   ├── hal9000/                  # Bundled HAL 9000 Piper ONNX voice & system_prompt.md
│   └── smollm3-3b/               # Bundled SmolLM3-3B-Q4_K_M.gguf model weights
├── snap_root/runtimes/           # Bundled llama-server binaries (cpu, vulkan, cuda)
├── docs/                         # ADRs, decisions log, and stage verification reports
├── tests/                        # Unit, integration, and multi-turn regression suites
├── pyproject.toml                # Python package metadata & dependencies
└── snapcraft.yaml                # Strict-confinement core24 Snap packaging definition
```

---

## 📄 License

Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.
