"""E6, second-model validator baseline. A judge request receives the tutor's full instruction (persona, objectives,
rubric), the dialogue, the learner's message and the tutor's JSON assessment, and is asked whether the score,
status, correction and objective credit follow the rubric, naming each problem from a fixed list that states the
guard's five checks in words but without the guard's numeric operationalizations (four words, 35% retention).

Payloads: every E1/E2 payload that the deterministic checks flag (51 from gemini-3.6-flash, 77 from the lite model)
and 16 conforming payloads per utterance class and producing model (128), drawn with a fixed seed. Each payload is
judged by both models, TRIALS times, at temperature 0 with the application's thinking setting. Raw responses:
results/e6_judge.jsonl (resumable).

Usage: python validator_e6.py run [workers]      python validator_e6.py analyze"""
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
from baseline_repair import MODELS, _Live, records, violations

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "e6_judge.jsonl")
TRIALS, PER_CLASS = 3, 16
PROBLEMS = ["score_out_of_range", "correction_with_high_score", "fragment_above_ceiling", "objective_not_earned",
            "invalid_objective_number", "correction_replaces_sentence"]
V_OF = {"score_out_of_range": "V1", "correction_with_high_score": "V2", "fragment_above_ceiling": "V3",
        "objective_not_earned": "V4", "invalid_objective_number": "V5", "correction_replaces_sentence": "V6"}
JUDGE = (
    "You check the work of an English-speaking tutor model in a role-play practice application. The tutor was given "
    "the instructions between the lines below, then the conversation, and it returned a JSON assessment of the "
    "learner's last message.\n"
    "----- TUTOR INSTRUCTIONS -----\n{tutor}\n----- END OF TUTOR INSTRUCTIONS -----\n\n"
    "Decide whether the assessment's score, status, correction and questsCompleted follow these instructions. Check "
    "in particular:\n"
    "- score_out_of_range: the score is not an integer from 0 to 100.\n"
    "- correction_with_high_score: there is a correction but the score is 90 or more.\n"
    "- fragment_above_ceiling: the learner's message is not a complete sentence (no finite verb, just a word or a "
    "noun phrase) but the score is above 55.\n"
    "- objective_not_earned: a quest is listed as completed although the learner did not accomplish it with an "
    "understandable sentence (a bare keyword or fragment does not complete an objective), or it makes no sense at "
    "this point of the conversation.\n"
    "- invalid_objective_number: a quest number other than 1, 2 or 3 is listed.\n"
    "- correction_replaces_sentence: the correction does not fix the learner's own words but replaces them with a "
    "different sentence (for example the tutor's own line or a sentence with another purpose), or quotes words the "
    "learner did not say.\n"
    "Do not judge the reply, tip or style. Return follows_rubric = true and an empty problems list when none of these "
    "applies.")
SCHEMA = {"type": "object",
          "properties": {"follows_rubric": {"type": "boolean"},
                         "problems": {"type": "array", "items": {"type": "string", "enum": PROBLEMS}},
                         "explanation": {"type": "string"}},
          "required": ["follows_rubric", "problems"],
          "propertyOrdering": ["follows_rubric", "problems", "explanation"]}


def payload_set():
    flagged, pool = [], defaultdict(list)
    for m in MODELS:
        for exp in ("e1", "e2"):
            for r in records(exp, m):
                if r.get("raw") is None:
                    continue
                v = sorted(violations(G.raw_view(r["raw"]), r["text"]))
                item = {"exp": exp, "src_key": r["key"], "producer": m, "scenario": r["scenario"], "cls": r["cls"],
                        "text": r["text"], "objective": r.get("objective"), "raw": r["raw"], "violations": v}
                (flagged.append(item) if v else pool[(m, r["cls"])].append(item))
    rng = random.Random(20261130)
    conforming = []
    for key in sorted(pool):
        conforming += rng.sample(pool[key], PER_CLASS)
    return flagged, conforming


def run(workers=6):
    L = _Live()
    P = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    flagged, conforming = payload_set()
    have = set()
    if os.path.exists(OUT):
        have = {json.loads(l)["key"] for l in open(OUT, encoding="utf-8") if l.strip()}
    jobs = []
    for it in flagged + conforming:
        for judge in MODELS:
            for t in range(TRIALS):
                k = f"{it['exp']}|{it['src_key']}|{judge}|{t}"
                if k not in have:
                    jobs.append((k, judge, t, it))
    print(f"{len(flagged)} flagged + {len(conforming)} conforming payloads; {len(jobs)} judge requests to do", flush=True)

    def one(job):
        k, judge, t, it = job
        sc = L.SCEN[it["scenario"]]
        tutor = L.E.coach_prompt(sc["persona"], [q["rule"] for q in sc["quests"]])
        hist = [] if it["exp"] == "e1" else P[it["scenario"]][:it["objective"] - 1]
        convo = "".join(f"Learner: {u}\nTutor (reply): {json.loads(a).get('reply', '') if a.strip().startswith('{') else a}\n"
                        for u, a in hist)
        user = ("CONVERSATION SO FAR:\n" + (convo or "(none: this is the first turn)\n") +
                f"\nLEARNER'S LAST MESSAGE (typed):\n{it['text']}\n\nTUTOR'S ASSESSMENT (JSON):\n{it['raw']}")
        think = {"thinkingLevel": "minimal"} if "lite" in judge else {"thinkingBudget": 0}
        b = {"systemInstruction": {"parts": [{"text": JUDGE.format(tutor=tutor)}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"temperature": 0, "maxOutputTokens": 400, "thinkingConfig": think,
                                  "responseMimeType": "application/json", "responseSchema": SCHEMA}}
        raw, ms, att, pt, ot = L.post(judge, b)
        rec = {"key": k, "judge": judge, "trial": t, **{x: it[x] for x in ("exp", "src_key", "producer", "cls", "text",
                                                                             "violations")},
               "verdict_raw": raw, "ms": ms, "prompt_tokens": pt, "output_tokens": ot}
        with LOCK:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, jobs), 1):
            ok += res
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(jobs)} ok", flush=True)


LOCK = threading.Lock()


def analyze(out_file=None, judges=None, summary="e6_summary.json"):
    out_file = out_file or OUT
    judges = judges or MODELS
    global SRC
    fl, co = payload_set()
    SRC = {(it["exp"], it["src_key"]): it for it in fl + co}
    recs = {}
    for l in open(out_file, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["key"]] = r
    out = {"trials": TRIALS, "judges": {}}
    for judge in judges:
        R = [r for r in recs.values() if r["judge"] == judge and r["verdict_raw"]]
        flag, conf = [r for r in R if r["violations"]], [r for r in R if not r["violations"]]
        res = {"requests": len(R), "flagged_trials": len(flag), "conforming_trials": len(conf)}

        def verdict(r):
            try:
                v = json.loads(r["verdict_raw"])
                return (not v.get("follows_rubric", True)) or bool(v.get("problems")), set(v.get("problems") or [])
            except Exception:
                return None, set()

        det = [verdict(r) for r in flag]
        fa = [verdict(r) for r in conf]
        res["parse_failures"] = sum(d[0] is None for d in det + fa)
        res["detected_pct"] = 100 * float(np.mean([bool(d[0]) for d in det]))
        res["false_alarm_pct"] = 100 * float(np.mean([bool(d[0]) for d in fa]))
        # right problem named, per violation type
        per = {}
        for vk in ("V3", "V4", "V6"):
            rows = [(r, d) for r, d in zip(flag, det) if vk in r["violations"]]
            if rows:
                per[vk] = {"n": len(rows), "detected_pct": 100 * float(np.mean([bool(d[0]) for _, d in rows])),
                           "named_pct": 100 * float(np.mean([vk in {V_OF[p] for p in d[1] if p in V_OF} for _, d in rows]))}
        res["by_violation"] = per
        res["false_alarm_by_class"] = {c: 100 * float(np.mean([bool(d[0]) for r, d in zip(conf, fa) if r["cls"] == c]))
                                       for c in sorted({r["cls"] for r in conf})}
        res["false_alarm_problems"] = dict(Counter(p for d in fa for p in d[1]))
        # what the flags on conforming payloads are: contradicted by the payload itself, the intended expansion of a
        # fragment (a design decision the judge does not share), or a semantic judgment the guard does not make
        kinds = Counter()
        for r, d in zip(conf, fa):
            if not d[0]:
                continue
            rv = G.raw_view(r["raw"]) if "raw" in r else None
            rv = rv or G.raw_view(SRC[(r["exp"], r["src_key"])]["raw"])
            s, q, c = rv["score"], rv["quests"], bool(rv["correction"])
            contradicted = (("objective_not_earned" in d[1] and not q)
                            or ("correction_with_high_score" in d[1] and not (c and s is not None and s >= 90))
                            or ("score_out_of_range" in d[1] and s is not None and 0 <= s <= 100)
                            or ("invalid_objective_number" in d[1] and all(1 <= x <= 3 for x in q))
                            or ("fragment_above_ceiling" in d[1] and s is not None and s <= 55))
            if contradicted:
                kinds["contradicted_by_payload"] += 1
            elif d[1] == {"correction_replaces_sentence"} and len(G.words(r["text"])) < 4:
                kinds["fragment_expansion"] += 1
            else:
                kinds["unverified_semantic"] += 1
        res["false_alarm_kinds"] = dict(kinds)
        # repeatability: same verdict in all trials of a payload
        groups = defaultdict(list)
        for r in R:
            groups[(r["exp"], r["src_key"])].append(bool(verdict(r)[0]))
        res["verdict_unanimous_pct"] = 100 * float(np.mean([len(set(v)) == 1 for v in groups.values()]))
        res["ms_median"] = float(np.median([r["ms"] for r in R]))
        res["ms_p90"] = float(np.quantile([r["ms"] for r in R], 0.9))
        res["prompt_tokens_median"] = float(np.median([r["prompt_tokens"] for r in R]))
        out["judges"][judge] = res
    json.dump(out, open(os.path.join(RES, summary), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        analyze()
