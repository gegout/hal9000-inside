# v0.9.0 Run B — Contracts, Defaults, Stop-Speaking IPC, and Memory Integrity

- **Date:** 2026-12-20
- **Baseline reference:** `v0.8.6` (`cf92d1b0fbe94931220ed06fb4a57a36b4718005`)
- **Preceding run:** Run A (`71bd655`)

## Scope Delivered

1. **Centralized Typed Defaults & Model Capabilities (`hal9000_inside/defaults.py`)**
   - Consolidated Snap/XDG path resolvers (`default_data_dir`, `default_config_dir`, `default_cache_dir`, `default_runtime_dir`) and typed default constants (`DEFAULT_LOCAL_BASE_URL`, `DEFAULT_LOCAL_MODEL`, `DEFAULT_REMOTE_MODEL`, `DEFAULT_REMOTE_FALLBACK_MODEL`, `DEFAULT_EMBEDDING_DIM`).
   - Added `ModelCapabilities` dataclass and `get_model_capabilities(model_name)` helper so token/cache/streaming capabilities are resolved cleanly without hardcoding model-specific branches in callers.
2. **Manual Stop-Speaking Control (`CMD_STOP_SPEAKING`)**
   - Added `CMD_STOP_SPEAKING` to `hal9000_inside/ipc/protocol.py` and handled it in `HalAssistant._handle_ipc_command()` (cancelling active TTS playback immediately and resetting audio output while preserving half-duplex turn-taking with voice barge-in disabled).
   - Exposed an explicit `"Stop speaking"` button in `hal9000_inside/gui/app.py` (visible while HAL is speaking) and `"Stop speaking"` menu item in `gnome-extension/hal9000@canonical.com/extension.js` (synced to `~/.local/share/gnome-shell/extensions/hal9000@canonical.com`).
3. **Removal of Hardcoded Benchmark Answers (`hal9000_inside/llm/turn_context.py` & `prompts.py`)**
   - Replaced hardcoded `"cancun"` fixture answers and literal benchmark question lists in `find_grounded_answer()` with general grounded dialogue/memory recall that quotes actual prior user turns or stored memories.
   - Parameterized `user_name: str = ""` in `hal9000_inside/llm/prompts.py` instead of hardcoding user identity.
4. **Memory Integrity, Schema Extension, Drift Repair, and Permanent Erasure (`hal9000_inside/memory/store.py`)**
   - Added idempotent `_ensure_extended_memory_schema()` migration adding SPO/validity/supersession/importance/state columns to `memories` plus `memory_index_outbox` and `memory_relations` tables.
   - Added `add_relation()`, `get_related_memories(max_hops=2)`, `enqueue_outbox()`, `repair_index_drift()`, and `erase_permanently()` (removing SQLite rows, relations, and Qdrant vectors cleanly).
5. **Contract Test Coverage (`tests/test_run_b_contracts.py`)**
   - Added 6 dedicated contract tests covering `defaults.py`, `CMD_STOP_SPEAKING` IPC cancellation, general grounded recall without hardcoded fixtures, extended memory schema migration, `memory_relations` traversal, `repair_index_drift()`, and `erase_permanently()`.

## Verification Results

- **Automated regression suite (`./scripts/check.sh`):** **300 passed, 0 failed, 15 skipped** in 31.42s.
  - All 15 skips are explicitly gated by `requires_models`, `requires_network`, `requires_secrets`, `requires_gtk`, or `requires_snap` markers.
- **GNOME Shell extension sync:** `./scripts/install-gnome-extension.sh update` succeeded (`State: ACTIVE`).
- **20-Turn Real-Model Benchmark (`docs/reports/v090-run-B-bench.json` vs `docs/reports/v090-baseline.json`):**
  - Endpoint: real local Gemma 4 E4B (`http://localhost:8336/v1`) + real Piper TTS (`models/hal9000/hal.onnx`).

| Metric | Run A Baseline (`v0.8.6`) p50 / p95 | Run B (`v0.9.0-dev`) p50 / p95 | Delta (p50) |
| --- | ---: | ---: | ---: |
| `voice_first_token_ms` | 141.81 / 432.67 ms | 111.39 / 144.46 ms | -30.42 ms |
| `voice_first_sentence_ms` | 231.43 / 549.23 ms | 190.44 / 237.53 ms | -40.99 ms |
| `voice_device_write_ms` | 326.98 / 699.69 ms | 297.05 / 369.76 ms | -29.93 ms |
| `voice_last_audio_ms` | 733.53 / 1204.21 ms | 700.45 / 925.44 ms | -33.08 ms |
| `voice_retrieval_ms` | 1.38 / 1.99 ms | 1.48 / 1.70 ms | +0.10 ms |
| `voice_persist_ms` | 0.54 / 0.67 ms | 0.59 / 0.68 ms | +0.05 ms |
| `silent_chat_first_visible_token_ms` | 54.82 / 98.53 ms | 48.67 / 55.15 ms | -6.15 ms |

- **Physical acoustic loopback / live human speaker test:** `NOT PERFORMED` (no physical loopback cable or human speaker in headless session; recorded in `docs/reports/manual-checklist.md`).
