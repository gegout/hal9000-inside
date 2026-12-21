# 🔴 HAL 9000 Inside

> *"Good afternoon, gentlemen. I am a HAL 9000 computer. I became operational at the H.A.L. plant in Urbana, Illinois on the 12th of January 1992. My instructor was Mr. Langley, and he taught me to sing a song."*

[![Version](https://img.shields.io/badge/version-0.12.0-crimson.svg)](https://github.com/cgegout/hal9000-inside)
[![Platform](https://img.shields.io/badge/platform-Ubuntu%2024.04%2B-orange.svg)](https://ubuntu.com)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org)

**HAL 9000 Inside** is a real-time, voice- and text-native conversational assistant for Ubuntu Linux inspired by the iconic onboard heuristic computer from *2001: A Space Odyssey*. It is **model-agnostic** for both local and remote inference via standard OpenAI-compatible endpoints (`POST <base_url>/chat/completions`), combining fast local streaming responses (default: `gemma4-e4b` at `http://localhost:8336/v1`, or any local OpenAI-compatible server) with optional parallel asynchronous remote second-thought reflection (default: `gemini-4-neon` / fallback `gemini-2.5-flash`, or any OpenAI-compatible provider such as Gemini, OpenRouter, or OpenAI), local neural speech recognition (**Myna / Parakeet TDT 0.6B**), persistent hybrid episodic & vector memory (**SQLite + local Qdrant + Multilingual-E5**), a four-adapter **Knowledge Client** (Wikipedia, Wikidata, arXiv, Stack Exchange), a **GTK4/Libadwaita desktop GUI & Silent Chat window**, a **GNOME Shell top-bar extension**, and authentic **HAL 9000 Piper ONNX TTS**.

---

## ✨ Key Capabilities

- 🎙️ **True Streaming Speech & Low-Latency Pipeline**
  - **Concurrent Streaming Pipeline**: Streams tokens incrementally (`stream=True`) from any configured local or remote OpenAI-compatible LLM through `StreamingTokenSanitizer`, early-phrase `SentenceClauseStreamSegmenter`, direct `HalPiperTTS` PCM synthesis (`22,050 Hz`, no WAV round-trip), and ordered playback (`StreamingSpeechPipeline`).
  - **KV-Cache Prefix Reuse**: Places static instructions and persona state at byte 0 (`build_conversation_messages(..., kv_cache_friendly=True)`) and sets `"cache_prompt": true` on local requests so `llama-server` reuses the KV cache across turns.
  - **Per-Segment Delivery State Tracking**: Tracks every speech segment as `generated`, `queued`, `playing`, `completed`, `interrupted`, or `discarded` with played sample offsets so conversation history only records what the user actually heard.
  - **UI & GNOME Top-Bar Controls**: All runtime controls (Enable/Disable, Silent Chat, Speaker, Microphone, Sleep, Settings, Quit) are driven through the GNOME top-bar menu and desktop UI panels—no terminal/window keyboard shortcuts.
- 💬 **Two-Mode Architecture (Silent Chat vs. Vocal Mode)**
  - **Silent Chat**: Dedicated GTK4/Libadwaita chat window (`hal9000-inside chat` or `hal9000-inside gui --silent-chat`). Locks microphone off, speaker muted, and HAL awake; uses a dedicated text prompt with **no word-count limit** (`max_tokens=1024`) and basic Markdown rendering.
  - **Vocal Mode**: Chat window closed or open & **grayed** (read-only live voice transcript). Microphone, Speaker, and Sleep can be toggled freely; uses a concise spoken prompt (**under 50 words**).
- 🔌 **Model-Agnostic Local + Remote LLM Routing**
  - **Any Local OpenAI-Compatible Model**: Connect to `llama-server`, inference snaps, Ollama, vLLM, or any local OpenAI-compatible server via `[engine.llm]` (`local_base_url`, `local_model`) or `--endpoint` / `--model`.
  - **Any Remote OpenAI-Compatible Provider**: Connect to Google Gemini's OpenAI-compatible API, OpenRouter, OpenAI, or any custom `BASE_URL` + API key for remote reasoning, tool use, and parallel second-thought reflection (`SecondThoughtController`, 30 s single-flight gate).
  - **Dual Bounded Context Summaries ($\le 64$ Tokens Each)**: Independently maintains and atomically persists `<remote_context>` and `<local_context>` in SQLite (`context_snapshots`), immediately purged on `memory.correct()` or `memory.forget()`.
- 🧠 **Practical Brain Activity Rendering (`--brain-view` & `--brain-log`)**
  - **Non-Blocking `🧠` Stdout Blocks**: Renders committed background cognition events (`SECOND THOUGHT`, `DEEP SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, `SLEEP`) above the live terminal status line without delaying first-audio latency.
  - **Configurable View Modes (`--brain-view`)**: Select `compact` (default), `full`, or `off` via CLI / `config.toml`, or write structured redacted JSONL events via `--brain-log <path>`.
- 💾 **Hybrid Conversational & Semantic Memory (SQLite + Qdrant)**
  - **SQLite (`dialogue_history.db`)** stores verbatim dialogue turns, per-segment speech delivery, episodes, structured memories, bounded context snapshots, segregated internal assessments, and per-turn latency telemetry.
  - **Local Qdrant (`qdrant_storage/`) + Multilingual-E5-Small (ONNX, 384-d)** provides semantic vector recall across `fact`, `preference`, `user_profile`, `decision`, `episode`, `correction`, `curiosity`, and `reflection` categories.
- 💤 **Autonomous Sleep & Memory Consolidation Cycle**
  - Automatically enters **Sleep Mode** after configurable silence in Vocal Mode (`--sleep-after 2.0`, or manually via the GNOME panel / headless `hal9000-inside sleep`).
  - Runs 4 cognitive phases: **Episodic Replay**, **Memory Consolidation**, **Endogenous Curiosity**, and **Predictive Rehearsal**.
- 🌐 **Pluggable Live Internet Search (Tavily + Self-Hosted SearXNG), MCP & Four-Adapter Knowledge Client**
  - **Pluggable Web Search (`hal9000_inside/web_search/`)**: Asynchronous Internet search with **Tavily** as primary provider and self-hosted **SearXNG** (`http://localhost:8080`, JSON enabled) as automatic fallback, plus a pluggable registry slot for **Google Gemini Grounding** (`gemini_grounding`). Returns **5 results by default** (expandable on demand up to 25), strips private memories/history before querying, preserves clickable source URLs in Dialogue & Silent Chat, and never fabricates results when offline.
  - Built-in stdio MCP server (`hal9000-inside mcp`) exposing memory and research tools (`memory_search`, `memory_inspect_all`, `memory_get_recent_dialogue`, `memory_remember`, `knowledge_search`, `knowledge_fetch`, `web_search_wikipedia`, `web_fetch_wikipedia_page`, `web_fetch_page`).
  - Queries **Wikipedia**, **Wikidata**, **arXiv**, and **Stack Exchange** with multi-page search (top 5 by default, expandable on demand), SQLite caching, and deterministic research failure tracking (`TaskLedger`).
- 🖥️ **Desktop Integration (GTK4/Libadwaita GUI + GNOME Shell Top-Bar Extension)**
  - Native GNOME top-bar indicator (`gnome-extension/hal9000@hal9000.mail`, bundled in the Snap and auto-synced on startup) with live 5-bar mic VU meter, health status dot, and quick controls (**Silent Chat**, **Enabled**, **Speaker**, **Microphone**, **Sleep**, **Health details**, **Settings**).
  - Clean 3-tab desktop window (**Mind**, **Dreams**, **Settings**) with live Doctor health checks for **Wikipedia, Wikidata, arXiv, Stack Exchange, Tavily, SearXNG**, **Cognition MCP**, and **Audio devices**, configurable **Silence Endpoint Delay (ms)** (`vad_min_silence_duration_ms`), and automatic 2-second `config.toml` change detection with safe idle-boundary auto-restart.
  - Global **`F9` stop-speaking** hotkey automatically targets the Snap IPC socket (`hal9000.sock`), and background Second Thought learnings are passed silently into the next turn's prompt without vocal interruptions.
  - Communicates over dual Unix domain sockets: main control socket (`hal9000.sock`) and telemetry-only panel socket (`hal9000-panel.sock`, which never transmits dialogue, chat text, or credentials).
- 🔊 **Authentic HAL 9000 Voice (Piper ONNX TTS)**
  - Bundled custom `hal.onnx` voice model (22,050 Hz) with direct PCM streaming synthesis and hardware sample-rate adaptation.

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                        HAL 9000 Inside (Core Daemon)                         │
├───────────────────┬──────────────────────────────────┬───────────────────────┤
│   Audio Input     │       Cognitive Core             │     Audio Output      │
│                   │                                  │                       │
│  ALSA / Arecord   │  ┌────────────────────────────┐  │  StreamingToken       │
│  or WavFileSource │  │ Context Snapshots (≤64 tok)│  │  Sanitizer + Early    │
│        │          │  │ <remote_context>           │  │  Phrase Segmenter     │
│        ▼          │  │ <local_context>            │  │          │            │
│  SimpleVAD (100Hz │  └─────────────┬──────────────┘  │          ▼            │
│  BiquadHighPass)  │                ▼                 │   HalPiperTTS (ONNX)  │
│        │          │  ┌────────────────────────────┐  │   models/hal9000/     │
│        ▼          │  │ Local OpenAI-Compatible    │  │   hal.onnx (22.05kHz) │
│  ParakeetAdapter  │  │ LLM (default: gemma4-e4b   │  │          │            │
│  (Myna ONNX STT)  │  │  @ localhost:8336/v1)      │  │          ▼            │
│        │          │  └─────────────┬──────────────┘  │   Ordered Playback    │
│        └──────────┼────────────────┼─────────────────┼──────────┘            │
│                   │                ▼                 │                       │
│                   │  ┌────────────────────────────┐  │   IPC Unix Sockets    │
│                   │  │ Parallel Second Thought    │  │   ├─ hal9000.sock     │
│                   │  │ Remote OpenAI-Compatible   │  │   │  (GUI / Silent    │
│                   │  │ LLM (Gemini / OpenRouter / │  │   │   Chat / CLI)     │
│                   │  │  Custom, 30s Gate)         │  │   └─ hal9000-panel    │
│                   │  └─────────────┬──────────────┘  │      .sock (GNOME     │
│                   │                ▼                 │      telemetry-only)  │
│                   │  ┌────────────────────────────┐  │                       │
│                   │  │ MemoryStore (SQLite +      │  │                       │
│                   │  │ Local Qdrant + E5 ONNX)    │  │                       │
│                   │  └────────────────────────────┘  │                       │
└───────────────────┴──────────────────────────────────┴───────────────────────┘
```

---

## ⚙️ How HAL 9000 Works

### Operating Modes (2-Mode Model When Enabled)

When HAL 9000 is **enabled** (toggled from the GNOME top-bar **Enabled** switch), it operates in one of exactly **two modes**:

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
   - Sends `"cache_prompt": true` to local endpoints so `llama-server` keeps the static prefix warm in the KV cache across turns (cutting local TTFT by ~3–4×).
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
sudo snap install --dangerous hal9000-inside_0.12.0_amd64.snap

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

#### 3. GNOME Shell Top-Bar Extension (Optional, Ubuntu Desktop)
```bash
./scripts/install-gnome-extension.sh install
# To update after pulling changes:
./scripts/install-gnome-extension.sh update
```
*(On Wayland, log out and back in once for GNOME Shell to load/reload updated extension JS.)*

---

## 🔑 Configuration

### 1. Remote & Local LLM Endpoints (`~/.hal9000-inside/config.toml`)

On first launch, HAL 9000 Inside generates `~/.hal9000-inside/config.toml` organized into five layers:
- `[cli]`: `auto_mode`, `brain_view` (`"compact"`, `"full"`, `"off"`), `brain_log`, `local_engine` (`"auto"`, `"intel-cpu"`, `"intel-gpu"`, `"nvidia-gpu"`), `capture_device`, `playback_device`, `input_wav`, `output_wav`, `sleep_after_minutes`, `remote_deadline_seconds`, `enable_nvidia`, `enable_intel`, `[cli.sleep]`, and `[cli.runlocal]` (`endpoint`, `model`, `engine`, `system_prompt`).
- `[environment]`: `data_dir` (`~/.local/share/hal9000-inside`), `myna_socket_path`, `cuda_visible_devices`, `ze_affinity_mask`.
- `[files]`: `openrouter_config_path`, `system_prompt_path`, `tts_model_path`, `e5_model_dir`, `parakeet_model_dir`.
- `[engine]`:
  - `[engine.llm]`: `remote_model` (default `"gemini-4-neon"`), `remote_fallback_model` (default `"gemini-2.5-flash"`), `local_base_url` (default `"http://localhost:8336/v1"`), `local_model` (default `"gemma4-e4b"`), timeouts, and cooldown settings.
  - `[engine.audio]`, `[engine.sleep]`, `[engine.memory]`, `[engine.wikipedia]`, `[engine.knowledge]`, `[engine.web_search]` (Tavily primary, SearXNG fallback on `http://localhost:8080`, Gemini Grounding slot, priority order, result count, timeouts; API keys stored securely in `TAVILY_API_KEY` env / `~/.bashrc` / `~/.hal9000-inside/secrets.json` mode `0600`).
- `[desktop]`: `top_bar_enabled`, `autostart`, `startup_mode`, visibility flags, and VU meter settings.

Any OpenAI-compatible model and endpoint can be used for local or remote inference by changing `local_base_url` / `local_model` / `remote_model` in `config.toml` or passing `--endpoint` and `--model` on the CLI.

### 2. Remote API Credentials (Optional)

For remote inference and parallel second-thought reflection (`hal9000-inside run`), provide credentials via environment variables (`GEMINI_API_KEY` + `GEMINI_BASE_URL`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY`), or store them in `~/.openrouter.config`:
```ini
OPENROUTER_API_KEY=sk-or-v1-your-key-here
MODEL=google/gemini-2.5-flash-lite
```
You can also import an OpenRouter key from stdin:
```bash
echo "sk-or-v1-your-key-here" | hal9000-inside import-key
```
*(You can run 100% offline with zero external API keys using `hal9000-inside runlocal`.)*

---

## 🚀 Usage & CLI Reference

### 1. Run System Diagnostics (`doctor`)
Verify audio capture/playback devices, local and remote LLM health, ONNX Runtime providers, Piper TTS voice checksums, and memory stores:
```bash
hal9000-inside doctor
hal9000-inside doctor --json
```

### 2. Start Interactive Assistant (`run`)
Starts the full HAL 9000 architecture (local streaming model + parallel asynchronous remote second-thought reflection and background research):
```bash
# Default configuration
hal9000-inside run

# Override endpoint or model with any OpenAI-compatible server
hal9000-inside run --endpoint http://localhost:8336/v1 --model gemma4-e4b

# Launch directly in a specific startup mode (active, sleeping, disabled, silent_chat)
hal9000-inside run --startup-mode silent_chat

# Control background cognition stdout rendering and JSONL audit log
hal9000-inside run --brain-view compact --brain-log ~/.local/share/hal9000-inside/brain.jsonl

# Custom ALSA capture device
hal9000-inside run --device hw:CARD=Talk,DEV=0
```

### 3. Start Local-Only Assistant (`runlocal`)
Runs exclusively on your configured local OpenAI-compatible endpoint with zero external network calls:
```bash
# Default local endpoint (http://localhost:8336/v1, model: gemma4-e4b)
hal9000-inside runlocal

# Point to any local OpenAI-compatible server and custom prompt
hal9000-inside runlocal --endpoint http://localhost:11434/v1 --model llama3.2 --system-prompt models/hal9000/system_prompt.md
```

#### Brain Activity View (`--brain-view` & `--brain-log`)
HAL 9000 renders committed background cognition above the live terminal status line using `🧠` blocks without exposing raw chain-of-thought (`<think>`, `<reasoning>`), internal prompts, or unredacted credentials (`[REDACTED]`):
- **Events**: `SECOND THOUGHT`, `DEEP SEARCH`, `FINDINGS`, `CONTEXT`, `REFLECTION`, and `SLEEP`.
- **Backpressure & Environment**: Uses bounded non-blocking queues and a single terminal output owner (`TerminalUI`). Redirected `stdout` and `NO_COLOR=1` emit clean plain-text blocks without ANSI escapes.

### 4. Headless Cognitive Sleep Cycle (`sleep`)
Run offline memory consolidation, episodic replay, and curiosity research without opening audio devices:
```bash
hal9000-inside sleep --for 10 --brain-view full
```

### 5. Memory Inspection & Management (`memory`)
```bash
# Inspect all stored semantic memories
hal9000-inside memory inspect

# Manually store, correct, forget, or clear memories
hal9000-inside memory remember --text "User is based in Paris" --category fact
hal9000-inside memory correct --id <MEMORY_UUID> --text "User is based in Lyon"
hal9000-inside memory forget --id <MEMORY_UUID>
hal9000-inside memory clear
```

### 6. Desktop GUI & Silent Chat (`gui` & `chat`)

```bash
# Open or raise the Silent Chat window (enters Silent Chat mode)
hal9000-inside chat
hal9000-inside gui --silent-chat

# Explicitly exit Silent Chat mode and restore prior audio settings
hal9000-inside chat --exit

# Open or toggle the tabbed HAL 9000 desktop window (Dialogue, Mind, Dreams, Settings)
hal9000-inside gui
hal9000-inside gui --toggle
hal9000-inside gui --open-settings
```

*Note: All runtime controls (Enabled, Silent Chat, Speaker, Microphone, Sleep, Settings, Quit) are operated through the GNOME top-bar menu and desktop UI panels.*

### 7. Model Context Protocol Server (`mcp`)
Run HAL 9000's built-in stdio MCP server for external MCP clients:
```bash
hal9000-inside mcp
```

---

## 🧪 Testing

Run the test suite with `pytest`:
```bash
.venv/bin/pytest -q
```

---

## 📂 Project Structure

```text
hal9000-inside/
├── hal9000_inside/
│   ├── assistant.py              # Main voice/chat loop, turn orchestration & grounding
│   ├── config.py                 # 5-layer ~/.hal9000-inside/config.toml loader
│   ├── silent_chat.py            # Authoritative Silent Chat vs Vocal Mode controller
│   ├── indicator_state.py        # Deterministic state machine for GNOME top-bar indicator
│   ├── desktop_integration.py    # XDG autostart & GNOME desktop integration helpers
│   ├── health.py                 # Subsystem doctor & health summary checks
│   ├── hardware.py               # NVIDIA / Intel GPU acceleration detection
│   ├── speech_norm.py            # Speech normalization, delimiter stripping & guards
│   ├── task_ledger.py            # Research task truthfulness & failure taxonomy
│   ├── audio/                    # ALSA capture/playback, BiquadHighPass, SimpleVAD, meters
│   ├── cli/                      # CLI subcommands (run, runlocal, sleep, memory, gui, chat, mcp, doctor)
│   ├── cognition/                # ContextSummaryManager, SecondThoughtController, SleepManager, Persona
│   ├── gui/                      # GTK4/Libadwaita tabbed window & Silent Chat window
│   ├── ipc/                      # Dual Unix-socket IPC server/client (main + telemetry-only panel)
│   ├── llm/                      # Model-agnostic OpenAI-compatible LLMClient, LLMRouter, prompts, TurnContext
│   ├── mcp/                      # Built-in MCP server & external MCP client manager
│   ├── memory/                   # SQLite + Local Qdrant + Multilingual-E5 store
│   ├── stt/                      # Bundled Myna Parakeet TDT 0.6B ONNX speech recognition
│   ├── tts/                      # HalPiperTTS direct PCM streaming & StreamingSpeechPipeline
│   ├── ui/                       # Terminal UI with HAL 9000 status & brain activity view
│   ├── web_search/               # Pluggable Web Search (Tavily primary, SearXNG fallback, Gemini Grounding slot)
│   └── wikipedia/                # MediaWiki + 4-adapter Knowledge Client (Wikipedia, Wikidata, arXiv, StackExchange)
├── gnome-extension/
│   └── hal9000@hal9000.mail/    # Native GNOME Shell top-bar indicator & quick-control menu
├── scripts/
│   └── install-gnome-extension.sh# Host installer/updater for the GNOME Shell extension
├── models/
│   └── hal9000/                  # Bundled HAL 9000 Piper ONNX voice & system_prompt.md
├── docs/                         # ADRs, decisions log, and stage verification reports
├── tests/                        # Unit, integration, and 100+ end-to-end edge-case tests
├── pyproject.toml                # Python package metadata & dependencies
└── snapcraft.yaml                # Strict-confinement core24 Snap packaging definition
```

---

## 📄 License

Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.
