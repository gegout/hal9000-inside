# v0.10.0 Final Acceptance Report

- **Date:** 2026-12-20
- **Baseline References:**
  - Reviewed `v0.8.6` baseline: `cf92d1b0fbe94931220ed06fb4a57a36b4718005`
  - Local `v0.9.0` Run D release point: `02b3b5f`
- **v0.10.0 Local Commit Chain:**
  - Protocol freeze (pre-E/F code): `ac513bc` (`v0.10.0 protocol: freeze Gate E/F evaluation protocol and sealing script`)
  - Run E: `da476d3` (`v0.10.0 run E: FTS5+E5 RRF retrieval, deterministic reasoning rules, and local computation`)
  - Run F: pending commit of this report (`v0.10.0 run F: continuous learning classifiers, erasure quarantine, and v0.10.0 final report`)
- **Release Verdict:**
  - **Core v0.10.0 software (Run E hybrid retrieval + deterministic reasoning + local compute + Run F safe disabled-by-default continuous learning infrastructure):** **ALL AUTOMATED, GATE E, GATE F CLASSIFICATION/LATENCY, REAL-MODEL BENCHMARK, AND WHEEL PACKAGING GATES PASSED (`311 passed, 0 failed`).**
  - **Full public release & learned-guidance promotion:** **`BLOCKED`** pending operator-only checks that require sudo, hardware, or human blind rating:
    1. **Blinded 4-way A/B/C/D answer quality rating (`NOT PERFORMED`)**: `eval.allow_remote_judge` is `false` and no human blind ratings were supplied. Therefore **`ENABLE_LEARNED_GUIDANCE_DEFAULT` remains `False`**.
    2. **Snap strict-confinement install smoke (`BLOCKED` — build PASSED, install needs `sudo`)**: `hal9000-inside_0.10.0_amd64.snap` (253 MB) built cleanly via `/snap/bin/snapcraft pack --use-lxd` (`core24`, strict confinement); installing it requires operator `sudo`.
    3. **Physical speaker→mic acoustic loopback & live human voice check (`NOT PERFORMED`)**: No physical loopback cable or human speaker available (see `docs/reports/manual-checklist.md`).

## Consolidated Measured Comparison (`v0.8.6` → `v0.9.0` → `v0.10.0`)

| Metric / Gate | `v0.8.6` (Run A) | `v0.9.0` (Run D) | `v0.10.0` (Run F) | Status |
| --- | ---: | ---: | ---: | --- |
| `./scripts/check.sh` passed / failed | 294 / 0 | 303 / 0 | **311 / 0** | **PASS (measured)** |
| `assistant.py` line count | 3,610 | 1,495 (-58.6%) | **1,495 (-58.6%)** | **PASS (measured)** |
| `BiquadHighPass` CPU (ms / audio-s) | 12.215 | 1.606 (7.61x) | **1.606 (7.61x)** | **PASS (measured)** |
| `voice_first_token_ms` p50 / p95 | 141.81 / 432.67 | 97.23 / 148.00 | **98.60 / 130.53** | **PASS (measured)** |
| `voice_device_write_ms` p50 / p95 | 326.98 / 699.69 | 298.16 / 413.40 | **292.48 / 383.95** | **PASS (measured)** |
| `voice_last_audio_ms` p50 / p95 | 733.53 / 1204.21 | 675.39 / 986.63 | **633.16 / 894.45** | **PASS (measured)** |
| Gate E confirmed / corrected / bilingual recall | — | — | **1.00 / 1.00 / 1.00** | **PASS (measured)** |
| Gate E forgotten resurfacing / social injection | — | — | **0.00 / 0.00** | **PASS (measured)** |
| Gate E bounded local computation accuracy | — | — | **1.0000** | **PASS (measured)** |
| Gate F classifier macro-F1 / p95 latency | — | — | **0.9286 / 0.0226 ms** | **PASS (measured)** |
| Gate F blind 4-way A/B/C/D answer judge | — | — | `NOT PERFORMED` | **BLOCKED** (default `False`) |
| Snap build (`core24`, strict confinement) | — | — | **253 MB (`bdd589ac…`)** | **PASS (measured)** |
| Snap install & strict confinement smoke | — | `BLOCKED` | `BLOCKED` (`sudo`) | **BLOCKED** (operator `sudo`) |
| Physical acoustic loopback & live voice | `NOT PERFORMED` | `NOT PERFORMED` | `NOT PERFORMED` | **BLOCKED** (hardware) |

## Built Artifacts (`v0.10.0`)

- `dist/hal9000_inside-0.10.0-py3-none-any.whl` — SHA256 `5a4ec283eae12b2cfc506779865d84ab2be664569f171ebb776f49994c05f74f`
- `dist/hal9000_inside-0.10.0.tar.gz` — SHA256 `e849e86eb61f5491e21990c1a7cd1610568a33b85b77b284a013edefac31b103`
- `hal9000-inside_0.10.0_amd64.snap` (253 MB, `core24`, strict confinement) — SHA256 `bdd589ac7bb3b50e1f90d96dde1a3151a5ea0d8489a9d1f2a17257afeac2d987`

## Rollback Procedure

- Roll back to local `v0.9.0`: `git checkout 02b3b5f`
- Roll back to reviewed `v0.8.6`: `git checkout cf92d1b0fbe94931220ed06fb4a57a36b4718005`
