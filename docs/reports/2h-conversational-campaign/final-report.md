# HAL 9000 Inside — 2-Hour Real Acoustic Conversational Campaign Final Report

- **Date**: 2026-12-21
- **Baseline Reference**: `v0.11.0` (commit `f5531499ffb756c97b7758c09e8b48dc3dd7d3ad`, Snap SHA256 `e254ced56de6c252c3d843135de39d841d5aa423abb082063dccca7a35b7c612`)
- **Rollback Snap Preserved**: `v0.10.0` (`hal9000-inside_0.10.0_amd64.snap`, SHA256 `bdd589ac7bb3b50e1f90d96dde1a3151a5ea0d8489a9d1f2a17257afeac2d987`)
- **Final Validated Build**: `v0.11.3` (installed Snap rev `x12`, `hal9000-inside_0.11.3_amd64.snap`, SHA256 `17bd05fac72c8ae476cf8855768576ffbf89438fe1268779f44ea886add57a81`)
- **Overall Verdict**: **PASS**

---

## 1. Executive Summary

HAL 9000 Inside `v0.11.3` completed one uninterrupted **7,215.94-second (2 hours 0 minutes 16 seconds)** real-world acoustic conversational campaign through the **installed strict-confined production Snap** (`/snap/bin/hal9000-inside`), using physical speakers (`pw-play` / `hal-say`) → room air → physical USB microphone (`KLIM Talk`) → production VAD + Parakeet TDT 0.6B STT + Gemma 4 E4B (`http://localhost:8336/v1`) + streaming Piper HAL TTS, inside an isolated synthetic profile (`~/snap/hal9000-inside/common/hal9000-2h-campaign/...`) without touching personal user data (`~/.local/share/hal9000-inside`).

During the campaign and its preceding calibration/repair iterations, **three real production defects** in the strict Snap build were uncovered, diagnosed, fixed, rebuilt, and verified:

1. **`v0.11.0` → `v0.11.2` (Strict-Snap ALSA/PulseAudio Capture & Playback)**: The `v0.11.0` Snap lacked `libasound2-plugins`, `libportaudio2`, `pulseaudio-utils`, `etc/asound.conf` PulseAudio routing, `$SNAP/usr/lib/x86_64-linux-gnu/pulseaudio` in `LD_LIBRARY_PATH`, and `PULSE_SERVER: unix:/run/user/$SNAP_UID/pulse/native`, causing `No ALSA capture devices detected` and 0/2 turns heard. Fixed in `snapcraft.yaml`.
2. **`v0.11.2` → `v0.11.3` (`tokenizers==1.0.0` Breaking API Crash in Snap)**: Unpinned `tokenizers` in `snapcraft.yaml` pulled `tokenizers==1.0.0`, which removed `Tokenizer.encode_batch()`, silently breaking `MultilingualE5Embedder` semantic memory recall and crashing HAL at 61 minutes (`3670.5s`, Turn 136 `t5_orion_forget`). Fixed by pinning `tokenizers<1.0.0` (`0.23.3` installed in `v0.11.3`).
3. **`v0.11.2` → `v0.11.3` (MCP Routing False Positive on Memory Forgetting)**: `_CMD_REMOVE_ROUTING_RE` in `hal9000_inside/cognition/mcp_routing.py` matched `"Delete ... from memory."` without requiring `mcp`/`routing`/`server`. Fixed by excluding `"memory"` targets unless `mcp`/`routing`/`server` is explicitly mentioned.

---

## 2. Final 2-Hour Uninterrupted Acoustic Campaign (`v0.11.3`)

- **Artifact Directory**: `docs/reports/2h-conversational-campaign/v0.11.3-full-20261221T030507Z/`
- **Raw Data**: `turns.jsonl`, `resource-monitoring.csv`, `hal_snap.log`, `summary.json`

### 2.1 Headline Metrics
| Metric | Value |
| --- | --- |
| Total uninterrupted duration | `7215.94 s` (2h 0m 16s) |
| Total spoken turns | `292` |
| Completed turns | `289 / 292` (`98.97%`) |
| Missed turns | `3 / 292` (`1.03%`) |
| Crashes / unhandled exceptions | `0` |
| Pooled `p50` end-of-speech-to-reply latency | `768.64 ms` |
| Pooled `p95` end-of-speech-to-reply latency | `1016.32 ms` |
| Pooled `p99` end-of-speech-to-reply latency | `2280.66 ms` |
| Hour 1 `p50` latency (`n = 141`) | `780.5 ms` |
| Hour 2 `p50` latency (`n = 141`) | `761.3 ms` (`-19.2 ms` vs Hour 1, zero drift) |

### 2.2 Per-Topic Breakdown (8 × 15-Minute Topics)
| Topic | Turns | Missed | Positive `p50` Latency |
| --- | ---: | ---: | ---: |
| Topic 1 (Ubuntu Pro & Canonical Business Model) | 38 | 0 | `783.6 ms` |
| Topic 2 (Ubuntu Pro Security & Livepatch) | 36 | 1 | `779.7 ms` |
| Topic 3 (Canonical Kubernetes & Cloud Native) | 36 | 0 | `781.0 ms` |
| Topic 4 (OpenStack, MicroCloud & VMware Migration) | 37 | 1 | `751.0 ms` |
| Topic 5 (MAAS, Juju & Bare-Metal Operations) | 36 | 0 | `753.6 ms` |
| Topic 6 (Ubuntu Core, IoT & Edge Computing) | 36 | 1 | `753.5 ms` |
| Topic 7 (AI/ML Infrastructure & Data Fabric) | 37 | 0 | `762.5 ms` |
| Topic 8 (Enterprise Strategy & 2029 Outlook) | 36 | 0 | `780.0 ms` |

### 2.3 Resource Stability (1,439 Samples at 5s Intervals)
- **RSS**: `20.0 MB` (startup) → `2854.3 MB` (midpoint, ~60m) → `2876.7 MB` (end, ~120m), **Peak `2876.7 MB`** (`+22.4 MB` across the entire second hour — stable steady state, no memory leak).
- **CPU**: Median `74.8%`, Peak `176.0%` (multi-core STT/LLM/TTS bursts).
- **Open File Descriptors**: `5` (startup) → `29` (end), Peak `31` (**zero FD leak**).

### 2.4 Cognitive & Functional Probes
- **Semantic Memory & Updates**: `t2_orion_corr1` recorded budget update; `t4_orion_45m` recalled `"The current configuration utilizes four availability zones..."`; `t5_orion_forget` handled `"Delete ... from memory"` cleanly with zero crash; `t8_orion_final` summarized remaining context.
- **Calculations**: `t1_calc_1`, `t3_calc_2` (`"You removed one hundred eighty servers"`), and `t7_calc_4` answered accurately (`t4_calc_3` was 1 of the 3 missed acoustic turns).

---

## 3. Non-Regression Verification

- **Full Automated Test Suite (`./scripts/check.sh`) on `v0.11.3`**: **345 passed, 0 failed, 15 skipped** (`29.53s`).
- **Deterministic Latency Baseline (`v0.10.0` vs `v0.11.0`, `docs/reports/v0110-bench.json`)**: Passed with zero regression (`voice_first_token_ms` p50 `112.75 → 101.67 ms`, `voice_device_write_ms` p50 `294.06 → 283.84 ms`, `voice_last_audio_ms` p50 `678.28 → 622.32 ms`). `v0.11.3` introduced zero hot-path latency changes (only Snap ALSA/PulseAudio packaging, `tokenizers<1.0.0` pin, and a single regex guard in `mcp_routing.py`).
- **Personal User Data**: `~/.local/share/hal9000-inside` remained completely untouched throughout all runs.
- **Speaker Volume**: Restored to `0.50` after campaign completion.
