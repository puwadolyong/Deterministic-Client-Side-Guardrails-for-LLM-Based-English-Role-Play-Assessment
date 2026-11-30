# Deterministic Client-Side Guardrails for LLM-Based English Role-Play Assessment

Code, data, and labels for the manuscript

> P. Kamin, A. Nimkoompai, and P. Sirikongtham, "Deterministic Client-Side Guarding of Large Language Model
> Assessment and Objective Tracking in Role-Play English Speaking Practice" (manuscript prepared for the *International
> Journal of Intelligent Engineering and Systems*).

A speaking-practice application asks a multimodal large language model (Gemini) to score a learner's utterance,
correct it, and decide whether a role-play objective has been met, in one schema-constrained JSON response. A
deterministic guard on the learner's device enforces five rubric rules on that response before it is displayed:

| Rule | What it enforces |
|---|---|
| R1 | A score outside 0–100 is treated as absent |
| R2 | A corrected turn cannot score 90 or more (lowered to 89) |
| R3 | A fragment of one or two words is capped at 55 |
| R4 | Objective credit needs a score of at least 50 and an utterance of at least four words |
| R5 | A correction that replaces the learner's sentence (retains under 35% of it) is not shown |

`experiments/guard.py` is the reference implementation in Python. It is a line-for-line port of the deployed C#
class and agrees with it on all 3,280 recorded payloads (`experiments/verify_port.py`,
`experiments/results/port_cs.csv`, written by the C# class at application commit `204cd21`). The C# application
itself is not part of this repository.

## Experiments and files

The scripts were written before the experiments were renumbered for the manuscript, so some file names differ from
the labels in the paper:

| Paper | What | Script | Raw responses | Summary |
|---|---|---|---|---|
| L | 512 logged application turns (typed) | `analyze.py` | `data/turns_run1.jsonl`, `data/turns_run2.jsonl` | `results/summary.json` |
| E1 | 256 scripted utterances, typed, repeated | `runs.py e1`, `analyze.py` | `results/e1_calls*.jsonl` | `results/summary.json` |
| E2 | Objective tracking, 90 probes in dialogue | `runs.py e2`, `analyze.py` | `results/e2_calls*.jsonl`, `results/e2_paths.json` | `results/summary.json` |
| E3 | Repair by re-prompting | `baseline_repair.py` | `results/e3_repair.jsonl` | `results/e3_summary.json` |
| E4 | Second model as validator (Gemini judges) | `validator_e6.py` | `results/e6_judge.jsonl` | `results/e6_summary.json` |
| E4 | Second model as validator (OpenAI judges) | `judge_openai.py` | `results/e6_judge_openai.jsonl` | `results/e6_summary_openai.json` |
| E5 | Synthesized speech | `synth_sapi.ps1`, `speech_e4.py` | `results/e4_calls*.jsonl` | `results/e4_summary.json` |
| E6 | Real learner speech (SpeechOcean762) | `speechocean_e5.py` | `results/e5_calls*.jsonl`, `results/e5_sample.json` | `results/e5_summary.json` |
| E7 | E1 and E2 with a second provider (OpenAI gpt-6.1-terra, gpt-6-luna) | `openai_e7.py` | `results/e7_e1_calls_*.jsonl`, `results/e7_e2_calls_*.jsonl` | `results/e7_summary.json` |
| E8 | Short sentences, four-word phrases, sentences with several errors (`probes_e8.json`), four models | `e8_short.py` | `results/e8_calls_*.jsonl` | `results/e8_summary.json` |

Further analyses: `sensitivity.py` (threshold sweep, `results/sensitivity.json`), `ci_extra.py` (confidence
intervals for E3–E6, `results/ci_extra.json`), and `review_extra.py` (V4 by utterance type, the score condition of R4,
R5 decision paths, resampling baseline, short sentences of SpeechOcean762; `results/review_extra.json`).
In the Gemini `*_calls*.jsonl` files, files without a model suffix hold `gemini-3.6-flash` and files with the suffix
`gemini-3.5-flash-lite` hold the lite model; the E7 files name their OpenAI model.

## Reproducing the analyses (no API calls)

Python 3.12 or later:

```bash
cd experiments
pip install -r ../requirements.txt
python analyze.py                  # L, E1, E2  -> results/summary.json, audit_r4.csv, audit_r5.csv
python verify_port.py              # Python guard vs. the C# guard on all recorded payloads
python sensitivity.py              # threshold sweep
python baseline_repair.py analyze  # E3
python validator_e6.py analyze     # E4
python speech_e4.py analyze        # E5
python speechocean_e5.py analyze   # E6
python openai_e7.py analyze        # E7
python judge_openai.py analyze     # E4, OpenAI judges
python e8_short.py analyze         # E8
python ci_extra.py                 # confidence intervals for E3-E6
python review_extra.py             # additional analyses (needs the SpeechOcean762 test split, see below)
```

The outputs match the files in `results/` (bootstrap intervals use fixed seeds; Clopper–Pearson bounds can differ in
the last floating-point digit between SciPy versions).

## Rerunning the live experiments

The live scripts call the Gemini API (`generateContent`, v1beta) with the application's instruction text
(`coach_prompt_body.txt`), response schema (`exp_common.py`), and scenarios at commit `204cd21`
(`snapshot/BuiltInScenarios_204cd21.cs`). Set `GEMINI_API_KEY`, or put the key in `experiments/gemini.key`
(git-ignored). Responses are nondeterministic and hosted models change, so a rerun will not reproduce the recorded
responses exactly; the analyses above use the recorded ones. E7 calls the OpenAI Chat Completions API with the same
instruction and the schema in strict form; set `OPENAI_API_KEY`.

```bash
python runs.py e1 gemini-3.6-flash 5
python runs.py e2 gemini-3.5-flash-lite 3
python baseline_repair.py run
python validator_e6.py run
powershell -File synth_sapi.ps1               # Windows only: writes audio_sapi/ with the built-in voices
python speech_e4.py run gemini-3.6-flash 3
python speechocean_e5.py run gemini-3.6-flash 3
python openai_e7.py run gpt-6.1-terra e1 3
python openai_e7.py run gpt-6-luna e2 3
python judge_openai.py run
python e8_short.py run gemini-3.6-flash 3     # and the other three models
```

**SpeechOcean762.** E6 and part of `review_extra.py` read the test split of SpeechOcean762 (Zhang et al., Interspeech
2021; Apache 2.0), which is not redistributed here. Download it once:

```bash
huggingface-cli download mispeech/speechocean762 data/test-00000-of-00001.parquet --repo-type dataset
```

or set `SPEECHOCEAN_PARQUET` to the file. `results/e5_sample.json` lists the 100 recordings used (corpus index, read
sentence, and expert scores); `python speechocean_e5.py check` confirms that the selection is reproduced.

## Labels

`audit_labels.json` (corrections hidden by either form of R5), `sensitivity_labels.json` (corrections with
0.35 ≤ ρ < 0.60), `e4_labels.json` (synthesized-speech transcriptions and hidden corrections), and
`short_sentence_labels.json` (complete sentences of fewer than four words in SpeechOcean762), and the
`accomplishes` field of `probes_e8.json` were assigned with an AI
assistant against the written criteria in `audit_labels.json` and checked by the authors. No inter-rater agreement
was measured.

## Data

- `data/study_utterances.txt`: the 256 scripted learner utterances (8 scenarios × 4 classes × 8), written by the
  authors.
- `data/turns_run*.jsonl`: the two logged application runs of 10 Sep 2026 (set L).
- `results/`: every recorded model response, raw and before parsing, and every summary used in the paper.

No human participants were involved: the utterances were scripted by the authors, synthesized speech was produced
with the built-in Windows voices, and the learner recordings come from the public SpeechOcean762 corpus.

## License and patent

The code and data in this repository are released under the MIT License (see `LICENSE`). The guard method is the
subject of a Thai petty patent application by the Thai-Nichi Institute of Technology.
