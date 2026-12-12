"""Unit, edge-case, rule-interaction, and cross-language (C# vs Python) regression suite.

Addresses Reviewer 1 Comments 4 and 7:
  1. 26 deterministic unit & regression fixtures covering:
     - Absent score (JSON out-of-range / non-integer vs legacy tagged missing/clamped)
     - Absent utterance / empty speech transcription
     - Malformed correction strings (non-arrow text) with score >= 90 and score < 90
     - Objective identifiers: out-of-range, duplicates, unavailable (FreeTalk), and already completed
     - Rule interactions: R2 lowers score >= 90 to 89 before R5 hides an off-topic correction;
       R3 caps score and strips PERFECT confirmation line; hidden R5 replacement reappearing in
       betterPhrasing; R3 39-verb imperative list, contractions vs possessives, tokenization
     - E8 failure reproduction fixtures (valid short sentences vs 4-word verbless phrases)
  2. Standalone .NET compilation of the C# ParsedResponse / ProgressRules implementation
     (snapshot commit 204cd21 rules, MaxObjectiveId=3) to verify 0 mismatches against guard.py
     across all 26 unit fixtures, all 3,280 L/E1/E2 payloads, and all 1,080 E8 payloads.
  3. Empirical scan across all recorded datasets (L, E1-E8) quantifying how often each branch
     and rule interaction occurs in model outputs and its effect on displayed/recorded state.

Writes results/regression_summary.json and results/regression_fixtures.json.
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
import policies as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONVIA_SCRIPTS = os.environ.get("CONVIA_SCRIPTS_DIR", "")


def make_payload(**kw):
    base = {
        "reply": "Sure, let me help you with that.",
        "transcription": "",
        "score": 85,
        "status": "GOOD",
        "correction": "",
        "pronunciation": "",
        "tip": "",
        "tipThai": "",
        "betterPhrasing": "",
        "questsCompleted": [],
        "emotion": "happy",
        "emotionIntensity": 2,
    }
    base.update(kw)
    return json.dumps(base, ensure_ascii=False)


def build_fixtures():
    return [
        # --- R1 & absent score branches ---
        {
            "id": "F01_json_score_above_100",
            "category": "absent_score",
            "utt": "Can I have an iced latte please?",
            "raw": make_payload(score=105, status="PERFECT", questsCompleted=[1]),
            "expect": {"score": None, "has_score": False, "status": "PERFECT", "corr": False, "quests": [1], "confirm": True},
            "note": "JSON score > 100 rejected by R1 -> HasScore=false; R4 score gate abstains while 7-word utterance passes.",
        },
        {
            "id": "F02_json_score_negative_fragment",
            "category": "absent_score",
            "utt": "Latte",
            "raw": make_payload(score=-1, status="PERFECT", questsCompleted=[1]),
            "expect": {"score": None, "has_score": False, "status": "PERFECT", "corr": False, "quests": [], "confirm": True},
            "note": "Negative JSON score rejected by R1; R3 abstains (no score to cap), but R4 word gate still clears credit on 1-word fragment.",
        },
        {
            "id": "F03_tagged_missing_score",
            "category": "absent_score",
            "utt": "Could you tell me the price?",
            "raw": "[FEEDBACK]\n[STATUS: GOOD]\n• Quick Tip: Good job.\n[/FEEDBACK]\n[SPOKEN] It is five dollars. [QUEST_DONE: 3] [/SPOKEN]",
            "expect": {"score": None, "has_score": False, "status": "GOOD", "corr": False, "quests": [3], "confirm": False},
            "note": "Tagged fallback with no [SCORE] tag: HasScore=false, excluded from session average, R4 keeps quest 3.",
        },
        {
            "id": "F04_tagged_clamped_score",
            "category": "absent_score",
            "utt": "Latte",
            "raw": "[FEEDBACK]\n[SCORE: 120]\n[STATUS: PERFECT]\n[/FEEDBACK]\n[SPOKEN] Coming right up! [QUEST_DONE: 1] [/SPOKEN]",
            "expect": {"score": 55, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "note": "Tagged fallback clamps 120->100, then R3 caps 1-word fragment to 55 (PERFECT->GOOD) and R4 clears quest 1.",
        },
        # --- Absent utterance / empty speech transcription ---
        {
            "id": "F05_empty_transcript_score_zero",
            "category": "absent_utterance",
            "utt": "",
            "raw": make_payload(transcription="", score=0, status="NEEDS_FIX", questsCompleted=[1]),
            "expect": {"score": 0, "has_score": True, "status": "NEEDS_FIX", "corr": False, "quests": [], "confirm": False},
            "note": "Empty speech transcription with score 0 (observed in E5 lite): utterance checks abstain, R4 score floor (<50) clears quest.",
        },
        {
            "id": "F06_empty_transcript_high_score_with_corr",
            "category": "absent_utterance",
            "utt": "",
            "raw": make_payload(
                transcription="", score=95, status="NEEDS_FIX",
                correction="Original: foo -> Corrected: bar baz qux",
                questsCompleted=[2]
            ),
            "expect": {"score": 89, "has_score": True, "status": "NEEDS_FIX", "corr": True, "quests": [2], "confirm": False},
            "note": "Empty utterance: R2 still lowers 95->89 because correction is non-empty, while R3, R4 word gate, and R5 abstain.",
        },
        # --- Malformed correction text ---
        {
            "id": "F07_malformed_correction_high_score",
            "category": "malformed_correction",
            "utt": "I want order a medium hot coffee please",
            "raw": make_payload(
                score=93, status="NEEDS_FIX",
                correction="Use 'want to order' instead of 'want order'.",
                tip="Add 'to' before the infinitive verb.",
                betterPhrasing="I would like to order a medium hot coffee, please."
            ),
            "expect": {"score": 89, "has_score": True, "status": "NEEDS_FIX", "corr": True, "quests": [], "confirm": False},
            "note": "Malformed correction without 'Original: ... -> Corrected: ...': R2 lowers 93->89; R5 abstains so correction remains visible.",
        },
        {
            "id": "F08_malformed_correction_short_utt",
            "category": "malformed_correction",
            "utt": "Hot coffee",
            "raw": make_payload(score=70, status="NEEDS_FIX", correction="Try a full sentence: Can I get a hot coffee?"),
            "expect": {"score": 55, "has_score": True, "status": "NEEDS_FIX", "corr": True, "quests": [], "confirm": False},
            "note": "Malformed correction on 2-word fragment: R3 caps 70->55; R5 exempts <4 words and keeps teaching expansion.",
        },
        # --- Objective identifiers: out-of-range, duplicates, unavailable, previously completed ---
        {
            "id": "F09_out_of_range_and_duplicate_objectives",
            "category": "objective_bounds",
            "utt": "Could you tell me the total price please?",
            "raw": make_payload(score=96, status="PERFECT", questsCompleted=[0, 3, 3, 4, -1]),
            "expect": {"score": 96, "has_score": True, "status": "PERFECT", "corr": False, "quests": [3], "confirm": True},
            "note": "Deduplicates [3, 3] and strips IDs outside 1..3.",
        },
        {
            "id": "F10_unavailable_freetalk_objective",
            "category": "objective_bounds",
            "utt": "I really enjoy watching science fiction movies on weekends.",
            "raw": make_payload(score=95, status="PERFECT", questsCompleted=[1]),
            "expect": {"score": 95, "has_score": True, "status": "PERFECT", "corr": False, "quests": [1], "confirm": True},
            "active_objectives": [],
            "completed_objectives": [],
            "expect_ctx_quests": [],
            "note": "Stateless ParsedResponse keeps ID 1 (filtered downstream by FreeTalk's 0-quest controller); G_ctx strips it immediately.",
        },
        {
            "id": "F11_previously_completed_objective",
            "category": "objective_bounds",
            "utt": "Can I also get a blueberry muffin please?",
            "raw": make_payload(score=95, status="PERFECT", questsCompleted=[1, 2]),
            "expect": {"score": 95, "has_score": True, "status": "PERFECT", "corr": False, "quests": [1, 2], "confirm": True},
            "active_objectives": [1, 2, 3],
            "completed_objectives": [1],
            "expect_ctx_quests": [2],
            "note": "Objective 1 already completed earlier: controller set-union is idempotent on progress bar; G_ctx records only new credit [2].",
        },
        # --- Rule interactions: R2 -> R5, replacement in betterPhrasing, R3 confirmation ---
        {
            "id": "F12_r2_then_r5_hides_correction",
            "category": "rule_interaction",
            "utt": "Could you tell me the total price, please?",
            "raw": make_payload(
                score=94, status="NEEDS_FIX",
                correction="Original: Could you tell me the total price, please? -> Corrected: You haven't ordered anything yet.",
                tip="Order a drink first before asking for the bill.",
                tipThai="ควรสั่งเครื่องดื่มก่อนถามราคารวม",
                betterPhrasing="Can I order a medium iced latte first, please?"
            ),
            "expect": {"score": 89, "has_score": True, "status": "NEEDS_FIX", "corr": False, "quests": [], "confirm": False},
            "note": "R2 runs before R5: score 94->89 (Fluent->Good), then R5 hides off-topic correction (rho=0.00); turn still enters review list.",
        },
        {
            "id": "F13_hidden_replacement_reappears_in_better_phrasing",
            "category": "rule_interaction",
            "utt": "Which room number did you give me?",
            "raw": make_payload(
                score=62, status="NEEDS_FIX",
                correction="Original: Which room number did you give me? -> Corrected: What is my room number?",
                tip="Ask in the present tense before check-in completes.",
                betterPhrasing="What is my room number?"
            ),
            "expect": {"score": 62, "has_score": True, "status": "NEEDS_FIX", "corr": False, "quests": [], "confirm": False},
            "expect_ctx_better_suppressed": True,
            "note": "R5 hides correction (rho=0.29 < 0.35), while identical replacement remains in betterPhrasing under G_word and is suppressed by G_ctx.",
        },
        {
            "id": "F14_r3_caps_and_strips_perfect_confirmation",
            "category": "rule_interaction",
            "utt": "Painkiller",
            "raw": make_payload(score=100, status="PERFECT", questsCompleted=[1]),
            "expect": {"score": 55, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "note": "1-word fragment scored 100 PERFECT with quest 1: R3 caps to 55, demotes PERFECT->GOOD, removes confirmation line; R4 clears quest.",
        },
        {
            "id": "F15_r5_fallback_eq2_invented_quote",
            "category": "rule_interaction",
            "utt": "I have a bad headache since this morning.",
            "raw": make_payload(
                score=72, status="NEEDS_FIX",
                correction="Original: (No symptoms described) -> Corrected: Please describe your symptoms clearly.",
                tip="Use present perfect with 'since'."
            ),
            "expect": {"score": 72, "has_score": True, "status": "NEEDS_FIX", "corr": False, "quests": [], "confirm": False},
            "note": "Quoted original absent from utterance -> Eq. (2) fallback gives rho_o=0.00 < 0.35 -> R5 hides invented quotation.",
        },
        {
            "id": "F16_r5_anchored_preserves_one_word_phrase_fix",
            "category": "rule_interaction",
            "utt": "My throat feels more bad than yesterday morning.",
            "raw": make_payload(
                score=78, status="NEEDS_FIX",
                correction="Original: more bad -> Corrected: worse",
                tip="The comparative of 'bad' is 'worse'."
            ),
            "expect": {"score": 78, "has_score": True, "status": "NEEDS_FIX", "corr": True, "quests": [], "confirm": False},
            "note": "Phrase-level Eq. (2) would give 0.00 and hide; anchored Eq. (1) gives 6/8 = 0.75 >= 0.35 and keeps valid grammar fix.",
        },
        # --- Tokenization, contractions, possessives, imperatives, E8 boundary cases ---
        {
            "id": "F17_curly_apostrophe_contraction_exempt_r3",
            "category": "linguistic_boundary",
            "utt": "I’m fine.",
            "raw": make_payload(score=95, status="PERFECT"),
            "expect": {"score": 95, "has_score": True, "status": "PERFECT", "corr": False, "quests": [], "confirm": True},
            "note": "Curly apostrophe U+2019 tokenized inside 'I’m' (2 words, contraction) -> exempt from R3.",
        },
        {
            "id": "F18_possessive_noun_phrase_vs_finite_verb",
            "category": "linguistic_boundary",
            "utt": "Tom's bag",
            "raw": make_payload(score=88, status="GOOD"),
            "expect": {"score": 88, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "expect_verb_score": 55,
            "note": "Possessive apostrophe exempts 'Tom's bag' from G_word R3 (keeps 88), whereas G_verb detects no finite verb and caps to 55.",
        },
        {
            "id": "F19_listed_imperative_exempt_r3_blocked_r4",
            "category": "linguistic_boundary",
            "utt": "Stop here.",
            "raw": make_payload(score=95, status="PERFECT", questsCompleted=[3]),
            "expect": {"score": 95, "has_score": True, "status": "PERFECT", "corr": False, "quests": [], "confirm": True},
            "expect_verb_quests": [3],
            "note": "'stop' is in R3's 39-verb imperative list (keeps score 95), but R4's 4-word cutoff drops quest 3; G_verb preserves quest 3.",
        },
        {
            "id": "F20_e8_unlisted_imperative_recommend_something",
            "category": "e8_regression",
            "utt": "Recommend something?",
            "raw": make_payload(score=85, status="GOOD", questsCompleted=[2]),
            "expect": {"score": 55, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "expect_verb_score": 85,
            "expect_verb_quests": [2],
            "note": "E8 regression: 'recommend' missing from 39-verb list -> G_word caps 85->55 and drops quest 2; G_verb keeps 85 and quest 2.",
        },
        {
            "id": "F21_e8_two_word_finite_clause_it_hurts",
            "category": "e8_regression",
            "utt": "It hurts.",
            "raw": make_payload(score=90, status="PERFECT", questsCompleted=[1]),
            "expect": {"score": 55, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "expect_verb_score": 90,
            "expect_verb_quests": [1],
            "note": "E8 regression: 2-word finite clause 'It hurts.' capped to 55 and stripped of credit by G_word; G_verb keeps 90 and quest 1.",
        },
        {
            "id": "F22_e8_three_word_wh_contraction_whats_good_here",
            "category": "e8_regression",
            "utt": "What's good here?",
            "raw": make_payload(score=96, status="PERFECT", questsCompleted=[2]),
            "expect": {"score": 96, "has_score": True, "status": "PERFECT", "corr": False, "quests": [], "confirm": True},
            "expect_verb_score": 96,
            "expect_verb_quests": [2],
            "note": "E8 regression: 3-word wh-question with contraction passes R3 (keeps 96) but loses quest 2 under R4 (<4 words); G_verb keeps quest 2.",
        },
        {
            "id": "F23_e8_four_word_verbless_phrase_iced_latte",
            "category": "e8_regression",
            "utt": "One large iced latte",
            "raw": make_payload(score=78, status="GOOD", questsCompleted=[1]),
            "expect": {"score": 78, "has_score": True, "status": "GOOD", "corr": False, "quests": [1], "confirm": False},
            "expect_verb_score": 55,
            "expect_verb_quests": [],
            "note": "E8 regression: 4-word noun phrase with no finite verb passes G_word R3 & R4 (keeps 78 & quest 1); G_verb caps to 55 and blocks quest 1.",
        },
        {
            "id": "F24_e8_multi_error_sentence_below_50_floor",
            "category": "e8_regression",
            "utt": "Me want big coffee no sugar right now",
            "raw": make_payload(score=45, status="NEEDS_FIX", correction="Original: Me want -> Corrected: I would like", questsCompleted=[1]),
            "expect": {"score": 45, "has_score": True, "status": "NEEDS_FIX", "corr": True, "quests": [], "confirm": False},
            "expect_verb_quests": [],
            "note": "Score-floor removal on >=4-word multi-error sentence (score 45 < 50): both G_word and G_verb withdraw quest 1 via score floor.",
        },
        {
            "id": "F25_elliptical_reply_after_direct_question",
            "category": "context_ellipsis",
            "utt": "To go, please.",
            "prev_avatar": "Your total is six dollars. Would you like that for here or to go?",
            "raw": make_payload(score=92, status="PERFECT", questsCompleted=[3]),
            "expect": {"score": 92, "has_score": True, "status": "PERFECT", "corr": False, "quests": [], "confirm": True},
            "expect_verb_quests": [],
            "expect_ctx_quests": [3],
            "note": "Contextually complete elliptical reply to a direct choice question: G_word and G_verb block (<4 words / verbless), G_ctx licenses quest 3.",
        },
        {
            "id": "F26_unprompted_elliptical_fragment_without_question",
            "category": "context_ellipsis",
            "utt": "To go, please.",
            "prev_avatar": "Welcome to Green Leaf Cafe!",
            "raw": make_payload(score=80, status="GOOD", questsCompleted=[3]),
            "expect": {"score": 80, "has_score": True, "status": "GOOD", "corr": False, "quests": [], "confirm": False},
            "expect_verb_quests": [],
            "expect_ctx_quests": [],
            "note": "Same 3-word phrase when avatar did NOT ask a question: G_ctx rejects objective credit.",
        },
    ]


CS_RUNNER_PROGRAM = r"""
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using GeminiAvatar;

class Program {
    static void Main(string[] args) {
        string inPath = args[0];
        string outPath = args[1];
        var lines = File.ReadAllLines(inPath, Encoding.UTF8);
        var sb = new StringBuilder();
        for (int i = 0; i < lines.Length; i++) {
            if (string.IsNullOrWhiteSpace(lines[i])) continue;
            var parts = lines[i].Split('\t');
            string id = parts[0];
            string raw = Encoding.UTF8.GetString(Convert.FromBase64String(parts[1]));
            string utt = parts[2].Length == 0 ? null : Encoding.UTF8.GetString(Convert.FromBase64String(parts[2]));
            ParsedResponse r = ParsedResponse.Parse(raw, utt);
            // Match commit 204cd21 3-objective cap for historical parity check
            r.CompletedQuests.RemoveAll(q => q < 1 || q > 3);
            string sc = r.HasScore ? r.Score.ToString() : "";
            string corr = r.HasCorrection ? "1" : "0";
            string quests = string.Join(";", r.CompletedQuests);
            string conf = (r.FeedbackText ?? "").Contains("Great! Your sentence is grammatically correct.") ? "1" : "0";
            bool rev = ProgressRules.IsWorthReviewing(
                r.HasCorrection, r.HasPronunciationNote, r.FeedbackStatus, r.HasScore, r.Score, ProgressRules.ReviewScoreThreshold);
            sb.Append(id).Append(',').Append(sc).Append(',').Append(r.FeedbackStatus).Append(',')
              .Append(corr).Append(',').Append(quests).Append(',').Append(conf).Append(',')
              .Append(rev ? "1" : "0").Append('\n');
        }
        File.WriteAllText(outPath, sb.ToString(), Encoding.UTF8);
    }
}
"""


def run_dotnet_parity(fixtures):
    """Compiles the real C# ParsedResponse.cs + CoachTurn.cs + ProgressRules.cs with dotnet
    and checks parity against guard.py on all 26 unit fixtures + 3,280 L/E1/E2 + 1,080 E8 payloads."""
    b64 = lambda s: base64.b64encode((s or "").encode("utf-8")).decode("ascii")

    all_cases = []
    for f in fixtures:
        all_cases.append((f["id"], f["raw"], f["utt"]))

    # Load 3,280 port_cases.txt
    port_cases_path = os.path.join(RES, "port_cases.txt")
    for idx, line in enumerate(open(port_cases_path, encoding="utf-8")):
        raw_b64, utt_b64 = line.rstrip("\n").split("\t")
        all_cases.append((f"PORT_{idx}", base64.b64decode(raw_b64).decode("utf-8"),
                          base64.b64decode(utt_b64).decode("utf-8")))

    # Load all 1,080 E8 payloads
    for fn in sorted(os.listdir(RES)):
        if fn.startswith("e8_calls_") and fn.endswith(".jsonl"):
            for line in open(os.path.join(RES, fn), encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                all_cases.append((f"E8_{rec['key']}", rec["raw"], rec["text"]))

    cached_csv = os.path.join(RES, "port_cs_4386.csv")
    newtonsoft_dll = os.environ.get("NEWTONSOFT_JSON_DLL", "")
    cs_rows = {}
    if CONVIA_SCRIPTS and os.path.exists(CONVIA_SCRIPTS):
        with tempfile.TemporaryDirectory() as tmp:
            ver_proc = subprocess.run(["dotnet", "--list-runtimes"], capture_output=True, text=True, check=True)
            tfm = "net10.0" if "Microsoft.NETCore.App 10." in ver_proc.stdout else "net8.0"
            if newtonsoft_dll and os.path.exists(newtonsoft_dll):
                item_grp = f'    <Reference Include="Newtonsoft.Json"><HintPath>{newtonsoft_dll}</HintPath></Reference>'
            else:
                item_grp = '    <PackageReference Include="Newtonsoft.Json" Version="13.0.3" />'
            csproj = f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>{tfm}</TargetFramework>
    <ImplicitUsings>disable</ImplicitUsings>
    <Nullable>disable</Nullable>
    <NuGetAudit>false</NuGetAudit>
  </PropertyGroup>
  <ItemGroup>
{item_grp}
  </ItemGroup>
</Project>
"""
            open(os.path.join(tmp, "VerifyPort.csproj"), "w", encoding="utf-8").write(csproj)
            open(os.path.join(tmp, "Program.cs"), "w", encoding="utf-8").write(CS_RUNNER_PROGRAM)

            for sub in ("Parsing", "Progress"):
                sub_dir = os.path.join(CONVIA_SCRIPTS, sub)
                if os.path.exists(sub_dir):
                    for fn in os.listdir(sub_dir):
                        if fn.endswith(".cs") and fn != "CoachPrompt.cs":
                            src = os.path.join(sub_dir, fn)
                            open(os.path.join(tmp, fn), "w", encoding="utf-8").write(open(src, encoding="utf-8").read())

            in_tsv = os.path.join(tmp, "cases.tsv")
            out_csv = os.path.join(tmp, "out.csv")
            with open(in_tsv, "w", encoding="utf-8") as f:
                for cid, raw, utt in all_cases:
                    f.write(f"{cid}\t{b64(raw)}\t{b64(utt) if utt else ''}\n")

            run_p = subprocess.run(
                ["dotnet", "run", "--project", os.path.join(tmp, "VerifyPort.csproj"), "--", in_tsv, out_csv],
                capture_output=True, text=True
            )
            if run_p.returncode != 0:
                raise RuntimeError(f"dotnet run failed:\nSTDOUT:\n{run_p.stdout}\nSTDERR:\n{run_p.stderr}")

            raw_csv = open(out_csv, encoding="utf-8-sig").read()
            open(cached_csv, "w", encoding="utf-8").write(raw_csv)
            for line in raw_csv.splitlines():
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split(",")
                cs_rows[parts[0]] = parts[1:]
    elif os.path.exists(cached_csv):
        for line in open(cached_csv, encoding="utf-8-sig"):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split(",")
            cs_rows[parts[0]] = parts[1:]
    else:
        raise FileNotFoundError("Set CONVIA_SCRIPTS_DIR to compile C# sources or provide results/port_cs_4386.csv")

    mismatches = []
    fixture_review_flags = {}
    for cid, raw, utt in all_cases:
        g, _ = G.guard(raw, utt if utt else None)
        py_row = [
            "" if not g["has_score"] else str(g["score"]),
            g["status"],
            "1" if g["correction"] else "0",
            ";".join(map(str, sorted(g["quests"]) if g["format"] == "tagged" else g["quests"])),
            "1" if g["confirmation"] else "0",
        ]
        cs_row = cs_rows[cid][:5]
        if cid.startswith("F"):
            fixture_review_flags[cid] = cs_rows[cid][5] == "1"
        if py_row != cs_row:
            mismatches.append({"id": cid, "py": py_row, "cs": cs_row})

    return {
        "total_checked": len(all_cases),
        "unit_fixtures": len(fixtures),
        "port_payloads": 3280,
        "e8_payloads": len(all_cases) - len(fixtures) - 3280,
        "mismatches": len(mismatches),
        "mismatch_examples": mismatches[:5],
        "fixture_review_flags": fixture_review_flags,
    }


def scan_empirical_branches():
    """Quantifies every edge-case branch and rule interaction across L and E1-E8."""
    counts = Counter()
    by_set = {}

    def load_jsonl(path):
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

    datasets = []
    # Logged runs L
    for rno in (1, 2):
        p_local = os.path.join(HERE, "data", f"turns_run{rno}.jsonl")
        p_rel = os.path.join(HERE, "..", "github_release", "experiments", "data", f"turns_run{rno}.jsonl")
        p = p_local if os.path.exists(p_local) else p_rel
        if os.path.exists(p):
            recs = load_jsonl(p)
            datasets.append((f"L_run{rno}", recs, True))

    file_map = [
        ("E1_flash", "e1_calls.jsonl"),
        ("E1_lite", "e1_calls_gemini-3.5-flash-lite.jsonl"),
        ("E2_flash", "e2_calls.jsonl"),
        ("E2_lite", "e2_calls_gemini-3.5-flash-lite.jsonl"),
        ("E5_flash", "e4_calls.jsonl"),
        ("E5_lite", "e4_calls_gemini-3.5-flash-lite.jsonl"),
        ("E6_flash", "e5_calls.jsonl"),
        ("E6_lite", "e5_calls_gemini-3.5-flash-lite.jsonl"),
        ("E7_e1_terra", "e7_e1_calls_gpt-6.1-terra.jsonl"),
        ("E7_e1_luna", "e7_e1_calls_gpt-6-luna.jsonl"),
        ("E7_e2_terra", "e7_e2_calls_gpt-6.1-terra.jsonl"),
        ("E7_e2_luna", "e7_e2_calls_gpt-6-luna.jsonl"),
        ("E8_flash", "e8_calls_gemini-3.6-flash.jsonl"),
        ("E8_lite", "e8_calls_gemini-3.5-flash-lite.jsonl"),
        ("E8_terra", "e8_calls_gpt-6.1-terra.jsonl"),
        ("E8_luna", "e8_calls_gpt-6-luna.jsonl"),
    ]
    for label, fn in file_map:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            datasets.append((label, load_jsonl(p), False))

    r2_then_r5_examples = []
    malformed_examples = []
    freetalk_quest_examples = []
    already_completed_in_L = 0
    out_of_order_in_E2 = 0

    for label, recs, is_logged in datasets:
        c = Counter()
        done_in_session = set()
        prev_scen = None
        for idx, rec in enumerate(recs):
            c["n"] += 1
            raw = rec.get("raw") if is_logged else rec.get("raw")
            if not raw:
                c["null_raw"] += 1
                continue
            is_speech = label.startswith(("E5_", "E6_"))
            utt = None if is_speech else (rec.get("userText") if is_logged else rec.get("text"))
            scen_name = rec.get("scenario", "")

            rv = G.raw_view(raw)
            gv, fired = G.guard(raw, utt)
            u_eff = utt if (utt or "").strip() else rv["transcription"]

            if rv["format"] == "tagged":
                c["tagged_fallback"] += 1
            if rv["score"] is None or not (0 <= rv["score"] <= 100):
                c["absent_or_oor_score"] += 1
            if not (u_eff or "").strip():
                c["empty_utterance_or_transcript"] += 1
            if rv["correction"] and not G.SHAPE.search(rv["correction"]):
                c["malformed_correction"] += 1
                if len(malformed_examples) < 5:
                    malformed_examples.append({"set": label, "utt": u_eff, "corr": rv["correction"], "score": rv["score"]})
            if any(q < 1 or q > 3 for q in rv["quests"]):
                c["quest_id_outside_1_3"] += 1
            if scen_name == "FreeTalk" and rv["quests"]:
                c["freetalk_raw_quests"] += 1
                if gv["quests"]:
                    c["freetalk_kept_by_stateless_guard"] += 1
                    if len(freetalk_quest_examples) < 5:
                        freetalk_quest_examples.append({"set": label, "utt": u_eff, "quests": gv["quests"], "score": gv["score"]})

            # Multi-turn duplicate completion tracking in L (history cleared every 8 in run1, 32 in run2)
            if is_logged:
                reset_every = 8 if label == "L_run1" else 32
                if idx % reset_every == 0 or scen_name != prev_scen:
                    done_in_session = set()
                prev_scen = scen_name
                if scen_name != "FreeTalk" and gv["quests"]:
                    overlap = set(gv["quests"]) & done_in_session
                    if overlap:
                        c["recredited_completed_objective"] += 1
                        already_completed_in_L += 1
                    done_in_session.update(gv["quests"])

            # In E2 / E8, objectives < rec["objective"] were already completed in preceding hint dialogue!
            if label.startswith(("E2_", "E7_e2_", "E8_")) and rec.get("objective"):
                prior_done = set(range(1, int(rec["objective"])))
                if set(rv["quests"]) & prior_done:
                    c["raw_recredited_prior_objective"] += 1
                if set(gv["quests"]) & prior_done:
                    c["guarded_recredited_prior_objective"] += 1
                    out_of_order_in_E2 += 1
                future_ids = {q for q in gv["quests"] if q > int(rec["objective"])}
                if future_ids:
                    c["guarded_credited_future_objective"] += 1

            # Rule interactions
            if "R2" in fired:
                c["r2_fired"] += 1
            if "R5" in fired:
                c["r5_fired"] += 1
            if "R2" in fired and "R5" in fired:
                c["r2_and_r5_fired"] += 1
                r2_then_r5_examples.append({"set": label, "utt": u_eff, "raw_score": rv["score"], "guarded_score": gv["score"], "corr": rv["correction"]})

            if "R5" in fired:
                try:
                    obj = json.loads(G.strip_fence(raw.strip()))
                    better = (obj.get("betterPhrasing") or "").strip()
                    m = G.SHAPE.search(rv["correction"])
                    if m and better:
                        rhs_w = " ".join(w.lower() for w in G.words(m.group(2)))
                        bet_w = " ".join(w.lower() for w in G.words(better))
                        if rhs_w and rhs_w == bet_w:
                            c["r5_hidden_reappears_in_better"] += 1
                except Exception:
                    pass

        by_set[label] = dict(c)
        counts.update(c)

    return {
        "totals_across_all_sets": dict(counts),
        "by_set": by_set,
        "r2_then_r5_examples": r2_then_r5_examples,
        "malformed_examples": malformed_examples,
        "freetalk_quest_examples": freetalk_quest_examples,
    }


def main():
    fixtures = build_fixtures()
    unit_results = []
    for f in fixtures:
        gv, fired = G.guard(f["raw"], f["utt"] if f["utt"] else None)
        exp = f["expect"]
        assert gv["score"] == exp["score"], (f["id"], gv, exp)
        assert gv["has_score"] == exp["has_score"], (f["id"], gv, exp)
        assert gv["status"] == exp["status"], (f["id"], gv, exp)
        assert bool(gv["correction"]) == exp["corr"], (f["id"], gv, exp)
        assert gv["quests"] == exp["quests"], (f["id"], gv, exp)
        assert gv["confirmation"] == exp["confirm"], (f["id"], gv, exp)

        # Also check G_verb and G_ctx expectations when specified
        vg, v_fired = P.finite_verb_guard(f["raw"], f["utt"] if f["utt"] else None, mode="ud")
        if "expect_verb_score" in f:
            assert vg["score"] == f["expect_verb_score"], (f["id"], "verb_score", vg, f["expect_verb_score"])
        if "expect_verb_quests" in f:
            assert vg["quests"] == f["expect_verb_quests"], (f["id"], "verb_quests", vg, f["expect_verb_quests"])

        cg, c_fired = P.context_guard(
            f["raw"],
            f["utt"] if f["utt"] else None,
            prev_avatar_turn=f.get("prev_avatar", ""),
            active_objectives=f.get("active_objectives", (1, 2, 3)),
            completed_objectives=f.get("completed_objectives", ()),
            mode="ud",
        )
        if "expect_ctx_quests" in f:
            assert cg["quests"] == f["expect_ctx_quests"], (f["id"], "ctx_quests", cg, f["expect_ctx_quests"])
        if "expect_ctx_better_suppressed" in f:
            assert cg["better_suppressed"] == f["expect_ctx_better_suppressed"], (f["id"], cg)

        unit_results.append({
            "id": f["id"],
            "category": f["category"],
            "fired_word": fired,
            "fired_verb": v_fired,
            "fired_ctx": c_fired,
            "word_out": gv,
            "verb_out": vg,
            "ctx_out": {k: v for k, v in cg.items() if k != "betterPhrasing"},
            "note": f["note"],
        })

    print(f"All {len(fixtures)} Python unit & policy assertions PASSED!")
    parity = run_dotnet_parity(fixtures)
    print(f"C# <-> Python parity: {parity['total_checked']} cases, {parity['mismatches']} mismatches!")
    assert parity["mismatches"] == 0, parity["mismatch_examples"]

    emp = scan_empirical_branches()
    print("Empirical branch totals across all recorded sets (L, E1-E8):", emp["totals_across_all_sets"])

    summary = {
        "unit_fixtures_passed": len(fixtures),
        "parity": parity,
        "empirical_branches": emp,
        "unit_results": unit_results,
    }
    json.dump(fixtures, open(os.path.join(RES, "regression_fixtures.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(summary, open(os.path.join(RES, "regression_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("Wrote results/regression_fixtures.json and results/regression_summary.json")


if __name__ == "__main__":
    main()
