# ADR-0002: Model-Agnostic OpenAI-Compatible Inference, Two-Mode Architecture, and Low-Latency Streaming Pipeline

- **Status**: Accepted
- **Date**: 2026-12-20
- **Supersedes (in part)**: [ADR-0001](./smollm3-second-thought.md)
- **Context**: `hal9000-inside` v0.8.5

---

## 1. Context & Drivers

Since ADR-0001 (`v0.5.0`), HAL 9000 Inside evolved beyond a single bundled `SmolLM3-3B` + OpenRouter setup into a general-purpose desktop voice and text assistant on Ubuntu Wayland:
1. Users need to connect HAL 9000 to **any** local or remote OpenAI-compatible LLM (e.g., `gemma4-e4b`, `llama-server`, Ollama, vLLM, Google Gemini OpenAI-compatible API, OpenRouter, or custom endpoints) without model names hardcoded into function signatures or docs.
2. Desktop usage revealed confusion between overlapping audio/UI states (Push-to-Talk, mute, sleep, and chat windows).
3. Real-world telemetry showed ~1.0–1.2 s speech-end-to-first-audio latency driven by KV-cache prefix invalidation on every turn, full-sentence waiting before TTS, WAV encode/decode overhead in Piper, and serial pre-generation memory queries.

---

## 2. Decisions

### 2.1 Model-Agnostic OpenAI-Compatible Local & Remote Inference
- Both local and remote inference use `LLMClient` (`POST <base_url>/chat/completions`) and `LLMRouter` (`hal9000_inside/llm/client.py`, `router.py`).
- **Defaults** (`hal9000_inside/config.py`):
  - Local: `local_base_url = "http://localhost:8336/v1"`, `local_model = "gemma4-e4b"`.
  - Remote: `remote_model = "gemini-4-neon"`, `remote_fallback_model = "gemini-2.5-flash"` (configurable to Gemini, OpenRouter, OpenAI, or any custom `BASE_URL` + API key).
- The shared prompt builder is model-agnostic: `build_conversation_messages(...)` (`hal9000_inside/llm/prompts.py`), replacing the legacy `build_local_smollm3_messages` name.

### 2.2 Strict Two-Mode Architecture When Enabled (and Removal of Push-to-Talk)
When HAL 9000 is **enabled**, there are only **two** operating modes (`hal9000_inside/silent_chat.py`, `assistant.py`, `gui/silent_chat.py`):
1. **Silent Chat Mode (`silent_chat_active = True`)**:
   - Chat window is open and active (interactive).
   - Microphone is forced off (`mic_enabled = False`), speaker is forced muted (`muted = True`), and HAL is forced awake (`is_sleeping = False`; entering Silent Chat wakes HAL and locks `CMD_ENTER_SLEEP`, `CMD_SET_MUTE`, and `CMD_SET_MIC_ENABLED`).
   - Prior audio settings (`muted`, `mic_enabled`) are saved once on entry and restored cleanly on exit or disable.
2. **Vocal Mode (`silent_chat_active = False`)**:
   - Chat window is closed, or open and **grayed** (read-only).
   - Microphone can be toggled on/off, **Speaker** can be toggled on (unmuted) or off (muted), and HAL can sleep or remain awake.
   - When the chat window is open and grayed in Vocal Mode, live `EVT_DIALOGUE` turns are appended so the user can read spoken interactions in real time.
- **Push-to-Talk & Keyboard Controls Removed**: All PTT state, IPC commands (`CMD_TOGGLE_PTT`, `CMD_RENEW_PTT_LEASE`), lease timers, CLI flags (`--push-to-talk`), config keys, GNOME switch/icons, and terminal/window keyboard shortcuts (`_keyboard_listener`, `F9`, `Esc`, `M`, `B`, `S`, `C`, `Q`) are removed. All runtime interaction is driven exclusively through the desktop UI panels and the GNOME top-bar extension.

### 2.3 Separate Prompts & Token Budgets for Vocal Mode vs. Silent Chat
- **Vocal Mode (`silent_chat=False`)**: Uses `DEFAULT_HAL_PERSONA_INSTRUCTIONS` (and `models/hal9000/system_prompt.md`) with a **50-word** spoken conciseness rule and `max_tokens = 96` (`local_only`) / `112` (streaming).
- **Silent Chat Mode (`silent_chat=True`)**: Uses `DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS` with **no word-count limit**, basic Markdown support (`**bold**`, `*italic*`, `` `code` ``, links, concise lists), and `max_tokens = 1024`.

### 2.4 Low-Latency Streaming & KV-Cache Optimizations
- **KV-Cache Prefix Reuse**: `build_conversation_messages(..., kv_cache_friendly=True)` places static instructions + `<persona_state>` at byte 0 of `messages[0]` and appends dynamic `<remote_context>` / `<local_context>` after them; `LLMClient` sets `"cache_prompt": true` for local endpoints (~3–4× faster local TTFT).
- **Early First-Phrase Streaming**: `SentenceClauseStreamSegmenter` flushes the first segment early at punctuation (`≥ 4` words, lookahead 1) or natural prosodic phrase boundaries (`4–7` words, never ending on weak determiners) so Piper starts synthesizing ~60 ms after the first token.
- **Direct Piper PCM Streaming**: `HalPiperTTS.synthesize_raw_pcm()` and `synthesize_stream_pcm()` consume `chunk.audio_int16_bytes` directly from `PiperVoice.synthesize()`, eliminating the in-memory WAV encode/decode round-trip.
- **Parallel Pre-Generation Retrieval & Trailing Silence Trim**: `memory.search(...)` and `memory.get_recent_turns(...)` execute concurrently via `asyncio.gather`, and excess trailing VAD silence (beyond a 90 ms tail) is trimmed before Parakeet STT.

### 2.5 Unified Hybrid Memory & Dual-Socket IPC Privacy
- **Unified Memory (`MemoryStore`)**: Vocal Mode and Silent Chat share `~/.local/share/hal9000-inside/dialogue_history.db` (8 SQLite tables: `turns`, `speech_segments`, `episodes`, `memories`, `context_snapshots`, `internal_assessments`, `turn_telemetry`, `schema_version`) and embedded Qdrant collection `hal9000_memories` (384-d Multilingual-E5-Small, cosine + salience + recency ranking).
- **Dual-Socket IPC**: Main socket (`hal9000.sock`) serves the GTK4 GUI, Silent Chat, and CLI; telemetry-only panel socket (`hal9000-panel.sock`) serves the GNOME Shell extension and strictly blocks all chat/dialogue/mind/dream events and config/chat commands.

---

## 3. Consequences
- Switching local or remote models requires only changing config/CLI flags—zero code changes.
- End-to-end local `gemma4-e4b` + Piper steady-state first-audio latency dropped from ~569–870 ms to ~313 ms (~2–3× faster) with TTFT ~97 ms.
- State transitions between Silent Chat, Vocal Mode, Sleep, and Disabled are deterministic and covered by 100+ end-to-end edge-case tests (`tests/test_e2e_100_edge_cases.py`).
