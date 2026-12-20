# v0.9.0 Final Acceptance Report

- **Date:** 2026-12-20
- **Baseline reference:** `v0.8.6` (`cf92d1b0fbe94931220ed06fb4a57a36b4718005`)
- **Local commit chain:**
  - Run A: `71bd655` (`v0.9.0 run A: test isolation, CI matrix, pre-existing fixes, and baseline capture`)
  - Run B: `d60f412` (`v0.9.0 run B: contracts, defaults, stop-speaking IPC, and memory integrity`)
  - Run C: `86e8bc6` (`v0.9.0 run C: modular turn pipeline, vectorized audio HPF, and retrieval/SQLite efficiency`)
  - Run D: pending commit of this report (`v0.9.0 run D: packaging alignment and v0.9.0 acceptance report`)
- **Release Verdict:** **`BLOCKED` (for public release until host-only checks run)** — **All automated software, contract, efficiency, real-model benchmark, and Python wheel packaging gates PASSED (`303 passed, 0 failed`).** Two operator-only hardware/host checks could not be executed in this headless session and remain `BLOCKED` / `NOT PERFORMED`:
  1. **Snap pack & strict-confinement install smoke (`BLOCKED`)**: `snapcraft` is not installed on this host.
  2. **Physical speaker→mic acoustic loopback & live human voice check (`NOT PERFORMED`)**: No physical loopback cable or human speaker available in this headless session (see `docs/reports/manual-checklist.md`).

## Measured Evidence Summary (`v0.9.0` vs `v0.8.6`)

| Gate / Criterion | Status | Measured Evidence |
| --- | --- | --- |
| Isolated offline regression suite (`./scripts/check.sh`) | **PASS (measured)** | 303 passed, 0 failed, 15 marker-gated skips |
| Pre-existing 16 test failures fixed at root cause | **PASS (measured)** | All 16 fixed in Run A without disabling assertions |
| `assistant.py` modularization (≥33% reduction) | **PASS (measured)** | 3,610 → 1,495 lines (-58.6%) |
| `BiquadHighPass` vectorization | **PASS (measured)** | 12.215 → 1.606 ms/audio-s (**7.61x speedup**), max diff ≤ 1 LSB |
| Manual stop-speaking IPC/GUI/GNOME (`CMD_STOP_SPEAKING`) | **PASS (measured)** | Unit + IPC contract tests + GNOME extension active |
| Memory integrity (`repair_index_drift`, `erase_permanently`, relations) | **PASS (measured)** | Verified in `tests/test_run_b_contracts.py` |
| 20-turn real Gemma 4 E4B + Piper latency (`voice_first_token_ms`) | **PASS (measured)** | p50: 141.81 → **97.23 ms** (-31.4%); p95: 432.67 → **148.00 ms** |
| 20-turn real Gemma 4 E4B + Piper latency (`voice_device_write_ms`) | **PASS (measured)** | p50: 326.98 → **298.16 ms** (-8.8%); p95: 699.69 → **413.40 ms** |
| Python wheel & sdist build | **PASS (measured)** | `hal9000_inside-0.9.0-py3-none-any.whl` (`4c44666b...`) |
| Snap build & confinement install | **BLOCKED** | Requires `sudo snap install snapcraft --classic && snapcraft pack` |
| Physical acoustic loopback & live human voice | **NOT PERFORMED** | See `docs/reports/manual-checklist.md` |

## Rollback Procedure

```bash
git checkout cf92d1b0fbe94931220ed06fb4a57a36b4718005
./scripts/install-gnome-extension.sh update
```
