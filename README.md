# Deterministic Client-Side Guardrails for LLM-Based English Role-Play Assessment

Code, schemas, prompts, recorded payloads, and audit labels (release `v2.0.5-ijies-r2`, which the manuscript cites; `v2.0.0-ijies-r1` is the first revision release and `v2.0.4-ijies-r1` the second) for the manuscript:

> P. Kamin, A. Nimkoompai, and P. Sirikongtham, "Deterministic Client-Side Guarding of Large Language Model
> Assessment and Objective Tracking in Role-Play English Speaking Practice" (*International Journal of Intelligent
> Engineering and Systems*, Major Revision).

A speaking-practice application asks a multimodal large language model to score a learner's utterance, correct it,
and decide whether a role-play objective has been met, in one schema-constrained JSON response (`experiments/CoachTurnSchema.json`).
A deterministic guard on the learner's device enforces five rubric rules on that response before it is displayed:

| Rule | Shipped policy (`G_word`, `guard.py`) | Comparative policies (`policies.py`) |
|---|---|---|
| R1 | A score outside 0–100 is treated as absent (clamped in legacy tagged fallback) | Identical across `G_simple`, `G_word`, `G_verb`, `G_ctx` |
| R2 | A corrected turn cannot score 90 or more (lowered to 89) | Identical across all local policies |
| R3 | A 1–2 word fragment (no apostrophe, not in 39-verb imperative list) is capped at 55 | `G_simple`: none; `G_verb`: verbless utterance capped at 55 (UD or lexical, excluding possessive `'s` and `to`-infinitives); `G_ctx`: `G_verb` + licenses `>= 2`-word elliptical replies after avatar `?` |
| R4 | Objective credit requires `s >= 50`, `n(u) >= 4` words, and ID in `1..3` | `G_simple`: `s >= 50` & `1..3`; `G_verb`: `s >= 50`, finite/imperative verb, & `1..3`; `G_ctx`: `G_verb` (or elliptical reply after `?`) intersected with `Q_avail \ Q_done` |
| R5 | On `n(u) >= 4`, a correction keeping `< 35%` of `u` (Eq. 1; Eq. 2 fallback) is hidden | Frozen `tau = 0.35` across `G_word`, `G_verb`, `G_ctx`; `G_ctx` also clears `betterPhrasing` when it duplicates an R5-hidden replacement |

`experiments/guard.py` is the line-for-line Python reference port of the deployed C# class (`ParsedResponse.cs` at
application commit `204cd21`), and `experiments/policies.py` implements the three comparative deterministic local
policies (`G_simple`, `G_verb` in both Universal Dependencies `spaCy` and zero-dependency lexical modes, and `G_ctx`).
`experiments/regression_suite.py` verifies **0 mismatches across 4,386 cases** (`26` unit edge-case fixtures +
`3,280` `L/E1/E2` payloads + `1,080` `E8` payloads; cached C# runner output in `results/port_cs_4386.csv`).

## Experiments and files

Some earlier script and result filenames reflect pre-manuscript numbering:

| Paper | Experiment | Script | Raw responses / inputs | Summary / outputs |
|---|---|---|---|---|
| L | 512 logged multi-turn application turns (typed) | `analyze.py` | `data/turns_run1.jsonl`, `data/turns_run2.jsonl` | `results/summary.json` (Table 3) |
| E1 | 256 scripted utterances, typed, repeated | `runs.py e1`, `analyze.py` | `results/e1_calls*.jsonl` | `results/summary.json` (Tables 3–4, Fig. 2) |
| E2 | 90 objective-specific probes across all 30 objectives | `runs.py e2`, `analyze.py` | `results/e2_calls*.jsonl`, `results/e2_paths.json` | `results/summary.json` (Table 3, Fig. 3) |
| E3 | Repair by re-prompting (per-request & tail latency, playback conflict) | `baseline_repair.py`, `revision_audits.py` | `results/e3_repair.jsonl` | `results/e3_summary.json`, `results/revision_audits.json` (Table 10) |
| E4 | Second-model validators (4 judges) on shared 256-payload sample | `validator_e6.py`, `judge_openai.py`, `revision_audits.py` | `results/e6_judge.jsonl`, `results/e6_judge_openai.jsonl` | `results/e6_summary*.json`, `results/e3_e4_shared_independent_labels.jsonl` (Table 11) |
| E5 | Synthesized speech (256 utterances × 3, macro/micro WER, 3-stage audit) | `synth_sapi.ps1`, `speech_e4.py`, `revision_audits.py` | `results/e4_calls*.jsonl` | `results/e4_summary.json`, `results/revision_audits.json` (Table 13) |
| E6 | Real learner speech (`SpeechOcean762`, 100 recordings across 62 speakers) | `speechocean_e5.py`, `revision_audits.py` | `results/e5_calls*.jsonl`, `results/e5_sample.json`, `results/e6_recording_identifiers.json` | `results/e5_summary.json`, `results/revision_audits.json` (Table 14) |
| E7 | Second provider (`gpt-6.1-terra`, `gpt-6-luna`) on E1 & E2 | `openai_e7.py` | `results/e7_e1_calls_*.jsonl`, `results/e7_e2_calls_*.jsonl` | `results/e7_summary.json` (Table 7) |
| E8 | 90 boundary probes (short clauses, 4-word phrases, multi-error) across 30 objectives | `e8_short.py`, `revision_audits.py` | `probes_e8.json`, `results/e8_calls_*.jsonl` | `results/e8_summary.json`, `results/e8_by_objective.csv` (Table 8) |
| E9 | Held-out multi-turn & spoken (synthesized speech) role-plays on 4 unseen scenarios + whole-utterance prompt (`E9-T`, `E9-P`, `E9-S`) | `e9_heldout_multiturn.py` | `probes_e9.json`, `results/e9_calls.jsonl`, `results/e9_repair.jsonl`, `results/e9_validator.jsonl` | `results/e9_summary.json` (Table 9) |

Additional analyses and verification files:
- `CoachTurnSchema.json` and `coach_prompt_body.txt`: exact schema and system rubric prompt.
- `regression_suite.py`: 26 deterministic unit/edge-case fixtures (`results/regression_fixtures.json`), 4,386-case C#/Python parity verification (`results/port_cs_4386.csv`), and 8,572-payload empirical branch scan (`results/regression_summary.json`).
- `revision_audits.py` and `AUDIT_CODEBOOK.md`: per-objective E8 breakdown (`results/e8_by_objective.csv`), stratified probability audit of frozen R5 by two LLM raters across the full score and retention range (`results/r5_probability_audit.json`, `results/r5_dual_ratings_cache.jsonl`), shared 256-payload E3/E4 labels from a single LLM auditor, not human labels (`results/e3_e4_shared_independent_labels.jsonl`), and 3-stage speech error decomposition + 62-speaker clustered bootstrap CIs (`results/revision_audits.json`).
- `paired_enforcement_audit.py`: paired quality audit of the displayed output after `G_word` and after E3 repair on the shared 256-payload sample (Section 6.3, Table 12): the same single LLM auditor and criteria as Section 6.2, unflagged payloads unchanged, plus a side-by-side request per flagged output for defects resolved or introduced and valid feedback lost (`results/paired_enforcement_labels.jsonl`, `results/paired_enforcement_audit.json`). From the cached labels it runs offline.
- `sensitivity.py` (Table 6, `results/sensitivity.json`), `ci_extra.py` (`results/ci_extra.json`), `review_extra.py` (`results/review_extra.json`), `figures.py`, and `fig_architecture.py` (Figs. 1–3).

## Reproducing all tables, figures, and regression checks (offline, no API calls)

Python 3.12 or later:

```bash
cd experiments
pip install -r ../requirements.txt
python -m spacy download en_core_web_sm

python regression_suite.py             # 26 unit fixtures + 4,386 C#/Python parity checks + branch scan
python analyze.py                      # L, E1, E2 -> results/summary.json, audit_r4.csv, audit_r5.csv (Tables 3-5)
python verify_port.py                  # Original 3,280-payload C# parity check
python sensitivity.py                  # Threshold sweep (Table 6)
python openai_e7.py analyze            # E7 second provider (Table 7)
python e8_short.py analyze             # E8 raw/G_word summary (Table 8 base)
python e9_heldout_multiturn.py analyze # E9 held-out multi-turn & spoken benchmark (Table 9)
python e9_extra_counts.py           # E9 extra counts in Section 5.9 (unparsed fenced responses, causes of G_ctx credit losses, repair counts)
python baseline_repair.py analyze      # E3 re-prompting repair (Table 10 base)
python validator_e6.py analyze         # E4 Gemini validators (Table 11 base)
python judge_openai.py analyze         # E4 OpenAI validators (Table 11 base)
python speech_e4.py analyze            # E5 synthesized speech (Table 13 base)
python speechocean_e5.py analyze       # E6 real learner speech (Table 14 base)
python ci_extra.py                     # Cluster bootstrap CIs for E3-E6
python revision_audits.py              # Tables 8, 10-14 extended metrics, R5 IPW audit (incl. rate among valid corrections), E8 CSV, speaker CIs
python paired_enforcement_audit.py     # Section 6.3 / Table 12 paired quality audit (from cached labels)
python figures.py                      # Regenerates figures/fig2_scores.png and figures/fig3_credit.png
python fig_architecture.py             # Regenerates figures/fig1_architecture.png
```

Note: `review_extra.py` and `speechocean_e5.py check` additionally read the public `SpeechOcean762` test parquet (see below).

## Rerunning live API experiments

Set `GEMINI_API_KEY` (or place a git-ignored `experiments/gemini.key`) for Gemini/Gemma calls, and `OPENAI_API_KEY` for OpenAI calls:

```bash
python runs.py e1 gemini-3.6-flash 5
python runs.py e2 gemini-3.5-flash-lite 3
python baseline_repair.py run
python validator_e6.py run
powershell -File synth_sapi.ps1               # Windows: synthesizes 16 kHz WAVs with built-in SAPI voices
python speech_e4.py run gemini-3.6-flash 3
python speechocean_e5.py run gemini-3.6-flash 3
python openai_e7.py run gpt-6.1-terra e1 3
python openai_e7.py run gpt-6-luna e2 3
python judge_openai.py run
python e8_short.py run gemini-3.6-flash 3
python e9_heldout_multiturn.py run 8          # Held-out E9-T, E9-P, E9-S + repair & validator controls
```

**SpeechOcean762.** E6 reads the test split of SpeechOcean762 (Zhang et al., Interspeech 2021; Apache 2.0), which is not redistributed here. Download it once:

```bash
huggingface-cli download mispeech/speechocean762 data/test-00000-of-00001.parquet --repo-type dataset
```

or set `SPEECHOCEAN_PARQUET` to the file. `results/e6_recording_identifiers.json` and `results/e5_sample.json` list all 100 utterance IDs, 62 speaker IDs, age groups, read prompts, and expert scores.

## Audit labels and codebook

- `AUDIT_CODEBOOK.md`: full classification rules, stratification weights, and blinding protocols.
- `results/r5_dual_ratings_cache.jsonl` & `results/r5_probability_audit.json`: blinded classifications by two LLM raters (`gemini-3.8-flash` and open-weight `gemma-4-26b-a4b-it`; not human raters, `240` distinct items / `468` occurrences; `76.2%` 4-way agreement, `kappa = 0.630`; `93.3%` 3-way validity agreement, `kappa = 0.787`) and Horvitz–Thompson IPW population estimates.
- `results/e3_e4_shared_independent_labels.jsonl`: formal and beyond-rule defect labels from a single LLM auditor (`gemini-3.8-flash`; not derived from the guard, not human labels) for all `256` payloads in the shared E3/E4 sample; `python run_part3.py` re-runs this part of `revision_audits.py`.
- `audit_labels.json`, `sensitivity_labels.json`, `e4_labels.json`, `short_sentence_labels.json`, `probes_e8.json`, and `probes_e9.json`: stimulus probes and exploratory audit labels. The E9 reference labels in `probes_e9.json` were written by the authors and stored with each request before it was sent; they are not language-assessor labels and were not registered externally.

## Ethics and license

No human participants took part in this study: the role-play utterances were scripted by the authors, synthesized speech was produced with built-in Windows voices, and learner recordings come from the public SpeechOcean762 corpus (Apache 2.0 license). Code and data in this repository are released under the MIT License (`LICENSE`).
