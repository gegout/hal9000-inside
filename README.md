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
  - Push-to-Talk (`SPACE`), Mute toggle (`M`), Manual Sleep toggle (`S`), Brain View mode toggle (`B`), and instant Speech Interruption (`ESC` / `C`).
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
- `[cli]`: `auto_mode`, `push_to_talk`, `local_engine` (`"auto"`, `"intel-cpu"`, `"intel-gpu"`, `"nvidia-gpu"`), `barge_in` (`"auto"`, `"on"`, `"off"`), `brain_view` (`"compact"`, `"full"`, `"off"`), `brain_log`, `capture_device`, `playback_device`, `sleep_after_minutes`, `remote_deadline_seconds`, `enable_nvidia`, `enable_intel`, `[cli.sleep]`, and `[cli.runlocal]`.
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

# Push-to-talk mode with custom ALSA capture device
hal9000-inside run --push-to-talk --device hw:CARD=Talk,DEV=0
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
| **`SPACE`** | Trigger Push-to-Talk recording (when in PTT mode) |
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

*Note: In-window, pressing <kbd>F9</kbd> toggles window visibility directly. In the terminal session, pressing <kbd>F9</kbd> will launch or toggle the GUI window.*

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
