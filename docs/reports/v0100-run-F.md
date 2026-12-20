# v0.10.0 Run F — Continuous Learning Classifiers, Erasure Quarantine, and Sealed Gate F Evaluation

- **Date:** 2026-12-20
- **Base commit (v0.9.0 Run D):** `02b3b5f`
- **Preceding run (v0.10.0 Run E):** `da476d3`

## Scope Delivered

1. **Compact NumPy Linear Classifiers on Frozen E5 + Dialogue Features (`hal9000_inside/cognition/classifier.py`)**
   - `StrategyClassifier`: L2-regularized multi-label linear head (`W: (392, 24)`, `b: (24,)`, `thresholds: (24,)`) over frozen 384-d E5 vectors + 8 lightweight dialogue/language features, trained strictly on `train.json` with validation-only threshold tuning on `val.json`.
   - Strict SHA-256 weight/schema fingerprint validation (`StrategyClassifier.validate()`) with automatic fallback to Run E deterministic rules if corrupted, mismatched, or absent.
   - **Immediate quarantine & rollback on permanent erasure (`ClassifierRegistry.quarantine_for_erased_memory`):** subscribed to `MemoryStore.register_mutation_callback`, immediately quarantines any classifier version referencing an erased `memory_id`, rolls back to the last clean version (or Run E rules), purges linked rows from `experiences`, and queues a clean sleep rebuild.
   - **Disabled by default (`ENABLE_LEARNED_GUIDANCE_DEFAULT = False`):** learned guidance remains disabled by default until blind 4-way A/B/C/D answer ratings and real-session latency checks pass.
2. **Experience Storage & 7 Bounded Resumable Sleep Phases (`hal9000_inside/memory/store.py`, `hal9000_inside/cognition/sleep.py`)**
   - Added `experiences` SQLite table with `record_experience()`, `list_experiences()`, and automatic cleanup on `erase_permanently()`.
   - Added `SleepManager.SLEEP_PHASES` (7 bounded resumable phases) and `run_bounded_sleep_phases(max_phases=..., resume_from=..., classifier_registry=...)`.
3. **Training, Gate F Evaluation & Blind Human Rating Scripts**
   - `scripts/train_strategy_classifier.py`
   - `scripts/eval_gate_f.py` (`docs/reports/v0100-gate-f.json`)
   - `scripts/rate_gate_f_blind.py` (randomized blind 4-way A/B/C/D rater)
4. **v0.10.0 Version Bump & Packaging (`uv build`)**
   - Updated version to `0.10.0` across `pyproject.toml`, `setup.py`, `snapcraft.yaml`, `hal9000_inside/__init__.py`, `README.md`, and `docs/GNOME_TOP_BAR_INTEGRATION.md`.
   - Built verified Python & Snap artifacts:
     - `dist/hal9000_inside-0.10.0-py3-none-any.whl` — SHA256 `5a4ec283eae12b2cfc506779865d84ab2be664569f171ebb776f49994c05f74f`
     - `dist/hal9000_inside-0.10.0.tar.gz` — SHA256 `e849e86eb61f5491e21990c1a7cd1610568a33b85b77b284a013edefac31b103`
     - `hal9000-inside_0.10.0_amd64.snap` (253 MB, `core24`, strict confinement, built via `/snap/bin/snapcraft pack --use-lxd` in 19m2s) — SHA256 `bdd589ac7bb3b50e1f90d96dde1a3151a5ea0d8489a9d1f2a17257afeac2d987`

## Sealed Gate F Evaluation (`docs/reports/v0100-gate-f.json`, `procedural seal`)

| Gate F Criterion | Status | Measured Value / Notes |
| --- | --- | --- |
| Sealed test macro-F1 | **PASS (measured)** | **0.9286** (`en_f1`: 0.8571, `fr_f1`: 1.0000) |
| Style-different slice F1 | **PASS (measured)** | **0.9286** |
| CPU inference latency (`< 5.0 ms` p95) | **PASS (measured)** | p50 **0.0198 ms**, p95 **0.0226 ms** |
| Power plan ($\Delta_{\min}=0.25$, $\Delta_{\text{exp}}=0.40$, $\hat{\sigma}_d=0.35$) | **COMPUTED** | $n=16$ ($\Delta_{\min}$), $n=7$ ($\Delta_{\text{exp}}$) |
| Permanent erasure quarantine & rollback | **PASS (measured)** | Verified in `tests/test_run_f_continuous_learning.py` |
| Blinded 4-way A/B/C/D answer judge | **`NOT PERFORMED`** | `eval.allow_remote_judge=false`; use `scripts/rate_gate_f_blind.py` |
| Learned guidance default state | **SAFE (`False`)** | Disabled by default until blind E2E & loopback pass |

## Verification & Latency Comparison (`v0.8.6` vs `v0.9.0` vs `v0.10.0`)

- **Automated regression suite (`./scripts/check.sh`):** **311 passed, 0 failed, 15 skipped** in 32.36s (`hal9000-inside 0.10.0: core imports OK`).
- **20-Turn Real-Model Benchmark (`docs/reports/v0100-run-F-bench.json`):**

| Metric | `v0.8.6` Run A p50 / p95 | `v0.9.0` Run D p50 / p95 | `v0.10.0` Run F p50 / p95 |
| --- | ---: | ---: | ---: |
| `voice_first_token_ms` | 141.81 / 432.67 ms | 97.23 / 148.00 ms | **98.60 / 130.53 ms** |
| `voice_first_sentence_ms` | 231.43 / 549.23 ms | 190.33 / 254.54 ms | **189.56 / 233.24 ms** |
| `voice_device_write_ms` | 326.98 / 699.69 ms | 298.16 / 413.40 ms | **292.48 / 383.95 ms** |
| `voice_last_audio_ms` | 733.53 / 1204.21 ms | 675.39 / 986.63 ms | **633.16 / 894.45 ms** |
| `silent_chat_first_visible_token_ms` | 54.82 / 98.53 ms | 48.27 / 54.99 ms | **50.92 / 55.77 ms** |
