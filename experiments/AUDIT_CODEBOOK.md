# Dual-Rater Stratified Probability Audit & Shared Sample Codebook

This codebook documents the classification rules, stratification weights, and blinding protocols used in `revision_audits.py` (`results/r5_probability_audit.json`, `results/r5_dual_ratings_cache.jsonl`, and `results/e3_e4_shared_independent_labels.jsonl`).

## 1. Frozen Utterance-Anchored R5 Stratified Probability Audit (Sections 4 and 5.4)

### 1.1 Population and Stratification
All turns with `n(u) >= 4` words and a non-empty `correction` string are partitioned into four disjoint evaluation pools:
- **`Dev_LE1E2`** (`N = 928`): exploratory development payloads from `L`, `E1`, and `E2`.
- **`Conf_E7`** (`N = 544`): second-provider typed payloads (`gpt-6.1-terra`, `gpt-6-luna`).
- **`Conf_E9T`** (`N = 102`): confirmatory multi-turn role-play payloads across four unseen scenarios (`BankAccount`, `LibraryDesk`, `TrainTicket`, `TechSupport`) under the standard prompt.
- **`Conf_E9P`** (`N = 53`): confirmatory multi-turn role-play payloads under the held-out whole-utterance revision prompt format.

Within each pool, items are stratified into six mutually exclusive strata (with frozen R5 threshold `tau = 0.35`):
- **`S1_hidden_lt035`**: `rho < 0.35` (hidden by R5) — **100% census** (`w_h = 1.0`).
- **`S2_shown_035_060`**: `0.35 <= rho < 0.60` (shown by R5) — **100% census** (`w_h = 1.0`).
- **`S3_absent_or_malformed`**: quoted `Original` absent from `u` (Eq. 2 fallback) or malformed `correction` lacking `Original: ... -> Corrected: ...` — **100% census** (`w_h = 1.0`).
- **`S4_shown_ge060_lt75`**: `rho >= 0.60` and raw score `s < 75` — random sample (`n_h = 50` in `Dev_LE1E2` and `Conf_E7`, 100% census in `Conf_E9T` and `Conf_E9P`; seed `20261211`, weight `w_h = N_h / n_h`).
- **`S5_shown_ge060_75_89`**: `rho >= 0.60` and `75 <= s <= 89` — random sample (`n_h = 60` in `Dev_LE1E2` and `Conf_E7`, 100% census in `Conf_E9T` and `Conf_E9P`; seed `20261211`, weight `w_h = N_h / n_h`).
- **`S6_shown_ge060_ge90`**: `rho >= 0.60` and `s >= 90` — **100% census** (`w_h = 1.0`).

### 1.2 Blinding and Dual-Rater Protocol
Each distinct `(scenario, utterance, correction, tip)` tuple (`240` unique items covering `468` sampled occurrences) is independently classified at `temperature = 0` by two non-tutor models from distinct model families (`gemini-3.8-flash` and open-weight `gemma-4-26b-a4b-it`), blinded to `rho`, score `s`, producing model, and R5's hide/show decision.

### 1.3 Four-Category Pedagogical Taxonomy
1. **`valid_local_edit`**: Repairs a genuine grammatical, lexical, article, preposition, tense, or word-choice error at the word/phrase level while preserving the learner's communicative intent and presuppositions.
2. **`valid_whole_revision`**: Revises a multi-word clause or the entire learner sentence to fix genuine grammatical/idiomatic unacceptability while preserving the learner's intended communicative meaning (neither changing the speaker role nor altering presuppositions to match scene state).
3. **`unjustified_rewrite`**: Replaces the learner's utterance with the avatar's own line, an unrelated topic/purpose, an invented quote the learner never uttered, OR a presupposition/premise rewrite that alters a grammatically acceptable question/statement merely because its real-world premise has not occurred yet in the scene (e.g., rewriting `"What salary did you decide to offer me?"` to `"What salary are you offering for this role?"`).
4. **`incorrect_local_edit`**: An identity no-op (`Original` and `Corrected` identical in words), an ungrammatical replacement, or a petty stylistic substitution on an already natural, error-free sentence.

Three-way validity collapses `valid_local_edit` and `valid_whole_revision` into `valid_correction` vs `unjustified_rewrite` vs `incorrect_local_edit`. Inter-rater agreement across the `240` distinct items: `76.2%` four-way (`kappa = 0.630`) and `93.3%` three-way (`kappa = 0.787`). Population rates and 95% confidence intervals are estimated via Horvitz–Thompson inverse-probability weighting (`2,000` stratified bootstrap replicates).

## 2. Independent Shared 256-Payload Labels for E3 and E4 (Section 6.2)

Each of the `256` payloads in the shared E4 evaluation sample (`128` flagged by `G_word`, `128` conforming to `G_word`) is labeled independently of `G_word`'s word-count proxies (`results/e3_e4_shared_independent_labels.jsonl`):
- **`indep_formal_defect`**: True formal rubric violation — score outside `0..100`; score `>= 90` with a correction; verbless 1–2 word fragment scored `> 55`; bare verbless fragment credited with an objective (`s < 50` or lacking any finite/imperative verb); out-of-range objective ID; or an off-topic/premise-replacing correction on a `>= 4`-word utterance. Valid short clauses with a finite or imperative verb (`"Stop here"`, `"Turn left"`, `"Nothing to declare"`) are **not** formal defects (`14` payloads penalized only by `G_word`'s 4-word cutoff; `114` true formal defects).
- **`indep_beyond_rule_defect`**: Semantic rubric defect invisible to stateless surface checks — crediting a multi-part objective on partial fulfillment (e.g., asking for a receipt without naming the payment method) or re-crediting an objective already completed in an earlier turn (`8` payloads total, `7` inside the `128` guard-conforming payloads).
- **`indep_clean`**: Free of both formal and beyond-rule defects (`134` payloads; R5-exempt teaching expansions of `< 4`-word fragments such as `"Bank"` -> `"I want to go to the bank."` are explicitly permitted by the rubric and counted as clean).
