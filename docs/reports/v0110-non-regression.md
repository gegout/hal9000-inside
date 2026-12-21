# v0.11.0 Non-Regression & Latency Verification Report (Section 8.1)

- **Date:** 2026-12-21
- **Preserved Rollback Snap:** `hal9000-inside_0.10.0_amd64.snap` (SHA256 `bdd589ac7bb3b50e1f90d96dde1a3151a5ea0d8489a9d1f2a17257afeac2d987`, untouched)
- **Immutable Baseline Reference:** `docs/reports/v090-baseline.json` (`v0.9.0` Run D) and `docs/reports/v0100-run-F-bench.json` (`v0.10.0` Run F, HEAD `6cc9264`)
- **Current Build:** `v0.11.0` (pluggable Web Search: Tavily primary + self-hosted SearXNG fallback on `http://localhost:8080` + Google Gemini Grounding slot, multi-page Wikipedia search, honest-unknown offer/confirmation flow, Settings panel & doctor health)

## Section 8.1 Verdict

- **Automated Functional Non-Regression (`./scripts/check.sh`):** **PASS** — `345 passed, 0 failed, 15 skipped` (up from `311 passed, 0 failed` in `v0.10.0`).
- **Paired 20-Turn Real-Model Latency Non-Regression (`scripts/benchmark_20_turns.py`):** **PASS** — no p50/p95 conversational latency regression vs. both `v0.9.0` immutable baseline and paired `v0.10.0` HEAD (`6cc9264`).
- **Live Provider Verification (Tavily + SearXNG):** **PASS** — `tvly auth --json` authenticated, `TavilySearchProvider` live search OK, self-hosted `searxng.service` JSON API healthy at `http://localhost:8080`, `hal9000-inside doctor --json` reports `web_search: healthy`.
- **Full Section 8.1 Final Release Sign-Off:** **BLOCKED (Honest Gate)** — The mandatory **one complete uninterrupted 120-minute physical acoustic campaign** has **NOT YET BEEN PERFORMED** (requires physical speaker→microphone acoustic loopback or live 2-hour session). Therefore, per Section 8.1, full release PASS is not declared and `hal9000-inside_0.10.0_amd64.snap` is retained for rollback.

## Paired 20-Turn Real-Model Latency Comparison (`gemma4-e4b` @ `localhost:8336/v1` + Piper ONNX)

| Metric | `v0.9.0` Baseline | `v0.10.0` Paired (`6cc9264`) | `v0.11.0` Paired | Delta (`v0.11.0` vs `v0.10.0` Paired) |
| --- | ---: | ---: | ---: | ---: |
| `voice_first_token_ms` p50 / p95 / p99 | 141.81 / 432.67 / — | 112.75 / 135.95 / 165.60 | **101.67 / 137.18 / 145.49** | **-11.08 ms p50**, +1.23 ms p95, **-20.11 ms p99** |
| `voice_first_sentence_ms` p50 / p95 / p99 | — | 190.91 / 252.57 / 258.88 | **185.46 / 234.09 / 234.28** | **-5.45 ms p50, -18.48 ms p95, -24.60 ms p99** |
| `voice_device_write_ms` p50 / p95 / p99 | 326.98 / 699.69 / — | 294.06 / 364.26 / 403.24 | **283.84 / 382.71 / 391.31** | **-10.22 ms p50**, +18.45 ms p95, **-11.93 ms p99** |
| `voice_last_audio_ms` p50 / p95 / p99 | 733.53 / 1204.21 / — | 678.28 / 919.02 / 934.00 | **622.32 / 880.11 / 985.66** | **-55.96 ms p50, -38.91 ms p95** |
| `voice_retrieval_ms` p50 / p95 / p99 | — | 1.50 / 1.59 / 1.60 | **1.51 / 1.62 / 1.62** | +0.01 ms |
| `voice_persist_ms` p50 / p95 / p99 | — | 0.61 / 0.65 / 0.65 | **0.62 / 0.67 / 0.67** | +0.01 ms |
| `silent_chat_first_visible_token_ms` p50 | — | 49.63 ms | **49.85 ms** | +0.22 ms |
| `stop_to_silence_control_ms` p50 / p95 / p99 | — | 0.0 / 0.0 / 0.0 | **0.0 / 0.0 / 0.0** | 0.0 ms |

## Rollback & Artifacts

- **Candidate Snap (`v0.11.0`):** `hal9000-inside_0.11.0_amd64.snap` — SHA256 `e254ced56de6c252c3d843135de39d841d5aa423abb082063dccca7a35b7c612`
- **Preserved Rollback Snap (`v0.10.0`):** `hal9000-inside_0.10.0_amd64.snap` — SHA256 `bdd589ac7bb3b50e1f90d96dde1a3151a5ea0d8489a9d1f2a17257afeac2d987` (untouched; commit `6cc9264`)
