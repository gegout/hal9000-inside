# HAL 9000 Inside — v0.9.0 Run A Report (Isolation, CI, Pre-Existing Fixes & Baseline)

- **Baseline SHA:** `cf92d1b0fbe94931220ed06fb4a57a36b4718005` (`v0.8.6`, preserved untouched in `/tmp/hal9000-baseline-v086`)
- **Date:** 2026-12-20
- **Gate A Verdict:** **PASS (Harness & Clean Tests)** / **BLOCKED (Physical Acoustic Loopback Real Sessions)**

## 1. Isolation & CI Fixes
- Added [tests/conftest.py](file:///home/cgegout/projects/hal9000-inside/tests/conftest.py) isolating `HOME`, `XDG_*`, `SNAP_USER_*` and clearing provider secrets (`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `GEMINI_BASE_URL`, `GEMINI_API_URL`) before collection and in an autouse fixture.
- Registered pytest markers: `requires_models`, `requires_network`, `requires_secrets`, `requires_gtk`, `requires_snap`.
- Updated [.github/workflows/ci.yml](file:///home/cgegout/projects/hal9000-inside/.github/workflows/ci.yml) from Python `3.10` to a `3.11` + `3.12` matrix.
- Updated [scripts/check.sh](file:///home/cgegout/projects/hal9000-inside/scripts/check.sh) to run isolated full `pytest` discovery with `--strict-markers` and fail on empty collection.
- Split key-loader coverage in `tests/test_llm.py` to use an isolated temporary config file instead of `~/.openrouter.config`.

## 2. Pre-Existing Failure Root Causes & Fixes
Reproduced all 16 pre-existing failures (`tests/e2e/test_sleep_mode.py`: 4, `test_remote_fallback.py`: 4, `test_dialogue_regression.py`: 6, `test_assistant_e2e.py`: 2) plus isolation-exposed failures in `test_llm.py`, `test_memory.py`, `test_search_mcp_integration.py`, and `test_snap_confinement_smoke.py`:
1. **`assistant.py` remote streaming bypass:** Previously bypassed `LLMRouter.generate()` when `tools` or `local_client` fallback was configured, breaking remote-to-local fallback, cooldown, fallback acknowledgments, and in-process MCP tool calls (fixed 11 failures).
2. **`assistant.py::enter_sleep()`:** Added `force: bool = False` guard so inactivity sleep never interrupts an active turn (`_turn_active`) or playback unless explicitly forced by user command (fixed `test_regression_multi_tool_completion_and_no_premature_sleep`).
3. **`cognition/sleep.py`:** Fixed sleep idle wait (`1.0s` → `0.1s`), curiosity citation format (`(retrieved YYYY-MM-DD)`), and `_consolidate_memories()` short-decision deletion / version-blind merging (fixed all sleep & curiosity failures).

## 3. Reproducible 20-Turn Real Baseline (`docs/reports/v090-baseline.json`)
Measured on the untouched `cf92d1b` snapshot using [scripts/benchmark_20_turns.py](file:///home/cgegout/projects/hal9000-inside/scripts/benchmark_20_turns.py) against real **Piper HAL 9000 (`hal.onnx`)** and real **Gemma 4 E4B (`http://localhost:8336/v1`)** (utterances SHA256: `2da708112b8d4ac57a95f82611226354bc324d342d981609a045724573fa5095`):

| Metric | n | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| `voice_first_token_ms` | 20 | 141.81 | 432.67 | 4655.93 | 416.81 |
| `voice_first_sentence_ms` | 20 | 231.43 | 549.23 | 4761.01 | 500.98 |
| `voice_legacy_first_audio_submitted_ms` | 20 | 326.41 | 699.55 | 4880.50 | 603.91 |
| `voice_device_write_ms` | 20 | 326.98 | 699.69 | 4880.63 | 604.22 |
| `voice_last_audio_ms` | 20 | 733.53 | 1204.21 | 5070.25 | 994.30 |
| `voice_retrieval_ms` | 20 | 1.44 | 1.55 | 1.80 | 1.43 |
| `voice_persist_ms` | 20 | 0.56 | 0.59 | 0.65 | 0.55 |
| `silent_chat_first_visible_token_ms` | 5 | 54.82 | 98.53 | 107.19 | 63.25 |
| `silent_chat_completion_ms` | 5 | 637.78 | 1170.13 | 1272.75 | 737.69 |
| `stop_to_silence_control_ms` | 5 | 0.00 | 0.00 | 0.00 | 0.00 |

- Resources: `wall=23.59s`, `cpu_user=201.72s`, `cpu_sys=1.05s`, `max_rss=512.09 MB`.

## 4. Blocked Checks & Recovery
- **Real physical speaker→microphone loopback sessions (5×5 min EN/FR):** **BLOCKED** — no calibrated physical acoustic loopback cable or live microphone playback rig is attached to this headless execution session. Tracked in `docs/reports/manual-checklist.md` as `NOT PERFORMED`.
  - **Recovery command:** Connect calibrated loopback cable on the target Intel laptop with fixed gain/volume/power profile and run paired sessions against `/tmp/hal9000-baseline-v086` (`cf92d1b`) and candidate builds.
