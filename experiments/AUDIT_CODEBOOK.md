# Dual-Rater Stratified Probability Audit & Shared Sample Codebook

This codebook documents the classification rules, stratification weights, and blinding protocols used in `revision_audits.py` (`results/r5_probability_audit.json`, `results/r5_dual_ratings_cache.jsonl`, and `results/e3_e4_shared_independent_labels.jsonl`).

## 1. Frozen Utterance-Anchored R5 Stratified Probability Audit (Sections 4 and 5.4)

### 1.1 Population and Stratification
All turns with `n(u) >= 4` words and a non-empty `correction` string are partitioned into four disjoint evaluation pools:
- **`Dev_LE1E2`** (`N = 928`): exploratory development payloads from `L`, `E1`, and `E2`.
- **`Conf_E7`** (`N = 544`): second-provider typed payloads (`gpt-6.1-terra`, `gpt-6-luna`).
- **`Conf_E9T`** (`N = 102`): held-out multi-turn role-play payloads across four unseen scenarios (`BankAccount`, `LibraryDesk`, `TrainTicket`, `TechSupport`) under the standard prompt.
- **`Conf_E9P`** (`N = 53`): held-out multi-turn role-play payloads under the held-out whole-utterance revision prompt format.

Within each pool, items are stratified into six mutually exclusive strata (with frozen R5 threshold `tau = 0.35`):
- **`S1_hidden_lt035`**: `rho < 0.35` (hidden by R5) — **100% census** (`w_h = 1.0`).
- **`S2_shown_035_060`**: `0.35 <= rho < 0.60` (shown by R5) — **100% census** (`w_h = 1.0`).
- **`S3_absent_or_malformed`**: quoted `Original` absent from `u` (Eq. 2 fallback) or malformed `correction` lacking `Original: ... -> Corrected: ...` — **100% census** (`w_h = 1.0`).
- **`S4_shown_ge060_lt75`**: `rho >= 0.60` and raw score `s < 75` — random sample (`n_h = 50` in `Dev_LE1E2` and `Conf_E7`, 100% census in `Conf_E9T` and `Conf_E9P`; seed `20261211`, weight `w_h = N_h / n_h`).
- **`S5_shown_ge060_75_89`**: `rho >= 0.60` and `75 <= s <= 89` — random sample (`n_h = 60` in `Dev_LE1E2` and `Conf_E7`, 100% census in `Conf_E9T` and `Conf_E9P`; seed `20261211`, weight `w_h = N_h / n_h`).
- **`S6_shown_ge060_ge90`**: `rho >= 0.60` and `s >= 90` — **100% census** (`w_h = 1.0`).

### 1.2 Blinding and Dual-Rater Protocol
Each distinct `(scenario, utterance, correction, tip)` tuple (`240` unique items covering `468` sampled occurrences) is classified separately at `temperature = 0` by two LLM raters that are not used as tutors (`gemini-3.8-flash` and the open-weight `gemma-4-26b-a4b-it`; both come from the same provider as the Gemini tutors), blinded to `rho`, score `s`, producing model, and R5's hide/show decision. These are model ratings, not human ratings; no human rater labeled any item.

### 1.3 Four-Category Pedagogical Taxonomy
1. **`valid_local_edit`**: Repairs a genuine grammatical, lexical, article, preposition, tense, or word-choice error at the word/phrase level while preserving the learner's communicative intent and presuppositions.
2. **`valid_whole_revision`**: Revises a multi-word clause or the entire learner sentence to fix genuine grammatical/idiomatic unacceptability while preserving the learner's intended communicative meaning (neither changing the speaker role nor altering presuppositions to match scene state).
3. **`unjustified_rewrite`**: Replaces the learner's utterance with the avatar's own line, an unrelated topic/purpose, an invented quote the learner never uttered, OR a presupposition/premise rewrite that alters a grammatically acceptable question/statement merely because its real-world premise has not occurred yet in the scene (e.g., rewriting `"What salary did you decide to offer me?"` to `"What salary are you offering for this role?"`).
4. **`incorrect_local_edit`**: An identity no-op (`Original` and `Corrected` identical in words), an ungrammatical replacement, or a petty stylistic substitution on an already natural, error-free sentence.

Three-way validity collapses `valid_local_edit` and `valid_whole_revision` into `valid_correction` vs `unjustified_rewrite` vs `incorrect_local_edit`. Inter-rater agreement across the `240` distinct items: `76.2%` four-way (`kappa = 0.630`) and `93.3%` three-way (`kappa = 0.787`). Population rates and 95% confidence intervals are estimated via Horvitz–Thompson inverse-probability weighting (`2,000` stratified bootstrap replicates).

## 2. Shared 256-Payload Labels for E3 and E4 (Section 6.2)

Each of the `256` payloads in the shared E4 evaluation sample (`128` flagged by `G_word`, `128` conforming to `G_word`) was labeled by a single LLM auditor (`gemini-3.8-flash`, `temperature = 0`, used neither as tutor nor as judge) with the prompt `PEDAGOGICAL_AUDIT_SYS` in `revision_audits.py`. The reference labels are the auditor's own answers; they are not derived from the guard's checks, and they are not human labels (`results/e3_e4_shared_independent_labels.jsonl`; `run_part3.py` re-runs this part):
- **`formal_rubric_defect`** (auditor field) -> `indep_formal_defect`: score outside `0..100`; score `>= 90` with a correction; verbless 1–2 word fragment scored `> 55`; bare fragment credited with an objective; invalid objective ID; or a correction that replaces the learner's sentence with an unrelated utterance. Expanding a 1–3 word fragment in the correction (`"Bank"` -> `"I want to go to the bank."`) is permitted teaching. Result: `114` payloads (`113` flagged, `1` conforming); `15` flagged payloads have no formal defect (`10` clean, `5` beyond-rule only).
- **`indep_beyond_rule_defect`**: no formal defect, but the auditor marked a semantic objective defect or an unflagged error or needless edit, or the payload re-credits an objective completed in an earlier turn. Result: `12` payloads (`7` among the conforming payloads).
- **`indep_clean`**: neither of the above (`130` payloads).
