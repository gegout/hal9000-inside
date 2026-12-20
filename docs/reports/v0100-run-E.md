# v0.10.0 Run E — FTS5+E5 RRF Retrieval, Deterministic Reasoning Rules, and Bounded Local Computation

- **Date:** 2026-12-20
- **Base commit (v0.9.0 Run D):** `02b3b5f`
- **Frozen protocol commit (committed before E/F code):** `ac513bc` (`docs/eval/protocol.md`, `scripts/seal_eval_sets.py`)

## Scope Delivered

1. **Frozen Evaluation Protocol & Procedural Sealing (`docs/eval/protocol.md`, `scripts/seal_eval_sets.py`)**
   - Committed 80/10/10 disjoint EN/FR scenario-family split rules, Gate E/F metric definitions, primary answer score rubric, and statistical power plan BEFORE implementing any E/F code.
   - Sealed sets written with SHA-256 manifest labeled **`"procedural seal"`** (`HAL_SEAL_RECIPIENT` unset).
2. **SQLite FTS5 + E5 Reciprocal Rank Fusion (RRF), MMR Diversity, Per-Intent Ceilings & Trusted Procedures (`hal9000_inside/memory/store.py`, `hal9000_inside/llm/prompts.py`)**
   - Added `memories_fts` FTS5 virtual table kept strictly synchronized on `remember()`, `correct()`, `forget()`, `clear()`, and `erase_permanently()`.
   - Added `search_hybrid()` combining Qdrant E5 dense hits + FTS5 BM25 lexical hits via RRF (`k=60`), MMR diversity reranking (`mmr_lambda=0.75`), and strict per-intent ceilings (`social: 0, general: 2, personal: 4, diagnosis: 6, decisions: 5, strategy: 8, complex: 10`).
   - Added `procedures` table with `save_procedure()` and `search_procedures()`.
   - Removed blanket `"authoritative"` memory prompt wording in `hal9000_inside/llm/prompts.py`.
3. **Deterministic ReasoningContext & MemoryContext (`hal9000_inside/cognition/reasoning.py`)**
   - Implemented deterministic bilingual (EN/FR) rules covering all **14 reasoning labels** and **10 memory labels** behind feature flags (`enable_reasoning_guidance`, `enable_memory_guidance`), rendering compact bounded guidance (≤ 45 words).
4. **Bounded Safe Local Computation (`hal9000_inside/cognition/compute.py`)**
   - Implemented safe AST arithmetic (node cap 128, exponent cap 1000, strictly no `eval()`/`exec()`/shell), exact `Decimal` percentages, compound interest, unit conversions (length, mass, temperature, data, speed), date differences, `zoneinfo` timezone conversions, and descriptive statistics.

## Sealed Gate E Evaluation (`docs/reports/v0100-gate-e.json`, `procedural seal`)

| Gate E Metric | Target | Measured | Status |
| --- | ---: | ---: | --- |
| `confirmed_recall` | ≥ 0.95 | **1.0000** | **PASS** |
| `corrected_recall` | ≥ 0.95 | **1.0000** | **PASS** |
| `forgotten_resurfacing` | **0.00** | **0.0000** | **PASS** |
| `bilingual_recall_at_5` | ≥ 0.85 | **1.0000** | **PASS** |
| `irrelevant_injection_rate` (`social`) | **0.00** | **0.0000** | **PASS** |
| `computation_accuracy` | ≥ 0.98 | **1.0000** | **PASS** |
| `style_different_accuracy` | ≥ 0.80 | **1.0000** | **PASS** |

## Verification & Latency Comparison (`v0.8.6` vs `v0.9.0` vs Run E)

- **Automated regression suite (`./scripts/check.sh`):** **307 passed, 0 failed, 15 skipped** in 32.31s.
- **20-Turn Real-Model Benchmark (`docs/reports/v0100-run-E-bench.json`):**

| Metric | `v0.8.6` Run A p50 / p95 | `v0.9.0` Run D p50 / p95 | `v0.10.0` Run E p50 / p95 |
| --- | ---: | ---: | ---: |
| `voice_first_token_ms` | 141.81 / 432.67 ms | 97.23 / 148.00 ms | **94.12 / 131.29 ms** |
| `voice_first_sentence_ms` | 231.43 / 549.23 ms | 190.33 / 254.54 ms | **188.63 / 249.86 ms** |
| `voice_device_write_ms` | 326.98 / 699.69 ms | 298.16 / 413.40 ms | **299.87 / 375.98 ms** |
| `voice_last_audio_ms` | 733.53 / 1204.21 ms | 675.39 / 986.63 ms | **651.28 / 960.39 ms** |
| `silent_chat_first_visible_token_ms` | 54.82 / 98.53 ms | 48.27 / 54.99 ms | 50.42 / 92.78 ms |
