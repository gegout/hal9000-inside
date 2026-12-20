# HAL 9000 v0.10.0 Evaluation Protocol (Frozen Before Runs E & F)

- **Protocol Version:** `1.0`
- **Frozen At Base Commit:** `02b3b5f` (`v0.9.0 run D`)
- **Scope:** Governs Gate E (hybrid retrieval, deterministic reasoning/memory rules, bounded local computation) and Gate F (continuous linear classifiers on frozen E5 + 4-way A/B/C/D answer quality).

## 1. Scenario-Family Split Rules (80 / 10 / 10 Disjoint)

1. All evaluation scenarios are grouped by **scenario family** (`family_id`, e.g., `travel_plan`, `hardware_diag`, `budget_calc`, `pref_override`, `bilingual_schedule`, `erasure_privacy`).
2. Splits are assigned strictly at the **family** level:
   - **Train:** 80% of families (used for offline training of Run F linear classifiers).
   - **Validation:** 10% of families (used ONLY for calibration, threshold selection, and pilot variance estimation).
   - **Sealed Test:** 10% of families (held out completely; never read during training or threshold tuning).
3. Both **English (`en`)** and **French (`fr`)** utterances appear in every split, including an explicit **style-different slice** (terse voice phrasing, colloquial phrasing, French/English code-switching, and formal written Silent Chat phrasing) to measure generalization beyond template wording.

## 2. Sealing Rules (`scripts/seal_eval_sets.py`)

- Sealed evaluation sets are written under `<data_dir>/eval/sealed/` alongside a `manifest.sha256.json` containing SHA-256 digests of every split file and the protocol document.
- If `HAL_SEAL_RECIPIENT` is configured (e.g., an age/GPG public key recipient), the sealed test archive is encrypted to that recipient and labeled `"cryptographic seal"`.
- If `HAL_SEAL_RECIPIENT` is unset, the manifest is written in plaintext with SHA-256 integrity hashes and explicitly labeled **`"procedural seal"`** (never misrepresented as cryptographic sealing).

## 3. Gate E Metrics (Retrieval, Reasoning Rules, Local Computation)

| Metric | Definition | Target |
| --- | --- | --- |
| `confirmed_recall` | Fraction of active confirmed facts retrieved in top-k | ≥ 0.95 |
| `corrected_recall` | Fraction of superseded/corrected facts where the NEW value ranks above the old value and old value is suppressed | ≥ 0.95 |
| `forgotten_resurfacing` | Fraction of permanently erased facts that reappear in any retrieval result (FTS5 or Qdrant) | **0.00 (strict zero)** |
| `bilingual_recall_at_5` | Recall@5 on cross-lingual EN↔FR query/memory pairs | ≥ 0.85 |
| `irrelevant_injection_rate` | Fraction of `social` intent turns injecting non-zero memories | **0.00** |
| `computation_accuracy` | Exact-tolerance accuracy on bounded arithmetic, percentage, compound interest, unit, date/timezone, and stats tasks | ≥ 0.98 |
| `style_different_accuracy` | Accuracy of deterministic reasoning/memory label assignment on the style-different EN/FR slice | ≥ 0.80 |

## 4. Gate F Metrics, Primary Answer Score, and Power Plan

- **Classification metrics:** Macro-F1 across reasoning and memory labels on the sealed test split, per-language (EN/FR) F1, style-different slice F1, and inference latency p95 (`< 5.0 ms` per turn on CPU).
- **Primary Answer Score (`S_primary`):** Composite 0–5 rubric score averaging (1) factual/memory grounding, (2) reasoning appropriateness, (3) conciseness/mode adherence, and (4) absence of hallucination or leakage.
- **4-Way A/B/C/D Answer Comparison:**
  - **A:** `v0.9.0` baseline (no Run E/F guidance)
  - **B:** Run E deterministic rules + hybrid retrieval + local compute
  - **C:** Run F learned classifier guidance (frozen E5 linear heads)
  - **D:** Run F hybrid (learned classifier with deterministic rule fallback + confidence gating)
- **Statistical Power Plan:**
  - Minimum detectable effect: $\Delta_{\min} = +0.25$ points on the 0–5 `S_primary` scale ($\alpha = 0.05$, power $1 - \beta = 0.80$, paired two-sided test).
  - Expected effect: $\Delta_{\text{expected}} = +0.40$ points.
  - Required paired sample size computed from validation pilot standard deviation $\hat{\sigma}_d$: $n = \lceil ((z_{1-\alpha/2} + z_{1-\beta}) \cdot \hat{\sigma}_d / \Delta_{\min})^2 \rceil$.
- **Blinded Judge Policy:**
  - Remote LLM judging is **disabled by default** (`eval.allow_remote_judge = false`). If disabled and no human blind ratings are provided, blind answer quality evaluation is explicitly marked **`BLOCKED` / `NOT PERFORMED`**, an interactive blind-rating script (`scripts/rate_gate_f_blind.py`) is provided, and learned classifier guidance **remains disabled by default** (`enable_learned_guidance = false`) until all Gate F criteria pass.
