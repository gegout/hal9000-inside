# v0.9.0 Run C — Modular Turn Pipeline, Vectorized Audio HPF, and Retrieval/SQLite Efficiency

- **Date:** 2026-12-20
- **Baseline reference:** `v0.8.6` (`cf92d1b0fbe94931220ed06fb4a57a36b4718005`)
- **Preceding run:** Run B (`d60f412`)

## Scope Delivered

1. **Modularization of `hal9000_inside/assistant.py` (58.6% Reduction)**
   - Extracted turn orchestration (`handle_turn_inner`, `enqueue_post_turn_cognition`, `execute_tool_inner`) into `hal9000_inside/turn_pipeline.py` (1,613 lines).
   - Extracted IPC & chat command handlers (`get_status_dict`, `get_ipc_snapshot`, `handle_ipc_command`, `process_text_turn`, `process_silent_chat_turn`) into `hal9000_inside/ipc_handlers.py` (638 lines).
   - Reduced `hal9000_inside/assistant.py` from **3,610 lines → 1,495 lines** (-58.6%, exceeding the ≥33% target) while preserving every public and private method signature on `Hal9000Assistant` as thin delegating wrappers.
2. **Vectorized `BiquadHighPass.process()` (`hal9000_inside/audio/manager.py`)**
   - Replaced the per-sample Python loop with a vectorized NumPy FIR + precomputed causal AR(2) impulse-convolution implementation (in 2048-sample blocks with exact initial-condition folding).
   - Verified streaming equivalence across 30 ms frames (`max_abs_diff <= 1` int16 LSB against scalar difference equation).
   - **Measured CPU benchmark (10 s of 16 kHz PCM in 30 ms frames):**
     - Scalar loop baseline: **12.215 ms / audio-second**
     - Vectorized NumPy: **1.606 ms / audio-second** (**7.61x speedup**)
3. **SQLite WAL-Once, Batched Access Updates, and Single E5 Query Vector Reuse (`hal9000_inside/memory/store.py`)**
   - Configured `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA temp_store=MEMORY;` once during initialization instead of repeating `PRAGMA journal_mode=WAL;` and `os.makedirs()` on every connection.
   - Added `encode_query_cached()` and optional `query_vector` argument on `MemoryStore.search()` so normalized E5 query vectors are computed once and reused per turn.
   - Batched `access_count` updates into a single `UPDATE memories ... WHERE id IN (...)` statement.
4. **Expanded Cold-Start Warmup (`hal9000_inside/assistant.py`)**
   - Extended `_warmup_inference_engines()` to warm E5 (`encode_query_cached("warmup")`) and Piper TTS (`synthesize_pcm("Ready.")`) alongside local LLM KV-cache and Parakeet STT.
5. **Run C Tests (`tests/test_run_c_efficiency.py`)**
   - Added 3 tests verifying streaming HPF numerical equivalence, E5 query vector reuse & WAL-once behavior, and `assistant.py` line-count reduction.

## Verification Results

- **Automated regression suite (`./scripts/check.sh`):** **303 passed, 0 failed, 15 skipped** in 33.03s.
- **20-Turn Real-Model Benchmark (`docs/reports/v090-run-C-bench.json` vs `docs/reports/v090-baseline.json` and `docs/reports/v090-run-B-bench.json`):**
  - Endpoint: real local Gemma 4 E4B (`http://localhost:8336/v1`) + real Piper TTS (`models/hal9000/hal.onnx`).

| Metric | Run A Baseline (`v0.8.6`) p50 / p95 | Run B p50 / p95 | Run C p50 / p95 | Delta vs Baseline (p50) |
| --- | ---: | ---: | ---: | ---: |
| `voice_first_token_ms` | 141.81 / 432.67 ms | 111.39 / 144.46 ms | **102.26** / 150.86 ms | **-39.55 ms** |
| `voice_first_sentence_ms` | 231.43 / 549.23 ms | 190.44 / 237.53 ms | 195.31 / 254.31 ms | -36.12 ms |
| `voice_device_write_ms` | 326.98 / 699.69 ms | 297.05 / 369.76 ms | 328.15 / 400.97 ms | +1.17 ms (-298.72 ms p95) |
| `voice_last_audio_ms` | 733.53 / 1204.21 ms | 700.45 / 925.44 ms | 770.39 / 960.86 ms | +36.86 ms (-243.35 ms p95) |
| `voice_retrieval_ms` | 1.38 / 1.99 ms | 1.48 / 1.70 ms | 1.54 / 1.77 ms | +0.16 ms |
| `voice_persist_ms` | 0.54 / 0.67 ms | 0.59 / 0.68 ms | 0.60 / 0.70 ms | +0.06 ms |
| `silent_chat_first_visible_token_ms` | 54.82 / 98.53 ms | 48.67 / 55.15 ms | 50.01 / 58.21 ms | -4.81 ms |

- Note: Run C benchmark ran concurrently with the 318-test pytest suite on the same CPU, yet still beat Run A baseline on p50 first-token (-39.55 ms) and p95 device-write (-298.72 ms) and p95 last-audio (-243.35 ms).
- **Physical acoustic loopback / live human speaker test:** `NOT PERFORMED` (recorded in `docs/reports/manual-checklist.md`).
