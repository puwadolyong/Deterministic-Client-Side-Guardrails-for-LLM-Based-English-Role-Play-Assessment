"""E4 with a judge of a second provider. The 256 payloads of validator_e6.py (128 flagged by the guard's checks, 128
conforming, all produced by the Gemini models) are judged by gpt-6.1-terra and gpt-6-luna with the same judge
instruction, the same list of problems, temperature 0, and reasoning effort none, through Chat Completions with the
verdict schema in strict form. A judge from another provider does not judge its own model's output.
Raw responses: results/e6_judge_openai.jsonl (same record fields as e6_judge.jsonl); summary:
results/e6_summary_openai.json.

Usage: python judge_openai.py run [workers]      python judge_openai.py analyze"""
import concurrent.futures as cf
import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_common as E
import openai_e7 as O
import validator_e6 as V

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "e6_judge_openai.jsonl")
JUDGES = O.MODELS
lock = threading.Lock()


def verdict_schema():
    props = json.loads(json.dumps(V.SCHEMA["properties"]))
    return {"name": "judge_verdict", "strict": True,
            "schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


def run(workers=6):
    P = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    flagged, conforming = V.payload_set()
    have = set()
    if os.path.exists(OUT):
        have = {json.loads(l)["key"] for l in open(OUT, encoding="utf-8") if l.strip()}
    jobs = [(f"{it['exp']}|{it['src_key']}|{j}|{t}", j, t, it)
            for it in flagged + conforming for j in JUDGES for t in range(V.TRIALS)]
    jobs = [x for x in jobs if x[0] not in have]
    print(f"{len(jobs)} judge requests to do", flush=True)

    def one(job):
        k, judge, t, it = job
        sc = O.SCEN[it["scenario"]]
        tutor = E.coach_prompt(sc["persona"], [q["rule"] for q in sc["quests"]])
        hist = [] if it["exp"] == "e1" else P[it["scenario"]][:it["objective"] - 1]
        convo = "".join(f"Learner: {u}\nTutor (reply): {a}\n" for u, a in hist)
        user = ("CONVERSATION SO FAR:\n" + (convo or "(none: this is the first turn)\n") +
                f"\nLEARNER'S LAST MESSAGE (typed):\n{it['text']}\n\nTUTOR'S ASSESSMENT (JSON):\n{it['raw']}")
        b = {"model": judge, "temperature": 0, "reasoning_effort": "none", "max_completion_tokens": 400,
             "messages": [{"role": "system", "content": V.JUDGE.format(tutor=tutor)}, {"role": "user", "content": user}],
             "response_format": {"type": "json_schema", "json_schema": verdict_schema()}}
        raw, ms, att, pt, ot, ct, err = O.post(b)
        rec = {"key": k, "judge": judge, "trial": t, **{x: it[x] for x in ("exp", "src_key", "producer", "cls", "text",
                                                                             "violations")},
               "verdict_raw": raw, "ms": ms, "prompt_tokens": pt, "output_tokens": ot, "cached_tokens": ct,
               "error": err}
        with lock:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, jobs), 1):
            ok += res
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(jobs)} ok", flush=True)


def analyze():
    V.analyze(out_file=OUT, judges=JUDGES, summary="e6_summary_openai.json")
    # cluster-bootstrap CIs (payloads as clusters), as ci_extra.py does for the Gemini judges
    import numpy as np
    from collections import defaultdict
    recs = {}
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["key"]] = r

    def flagged(r):
        try:
            v = json.loads(r["verdict_raw"])
            return int((not v.get("follows_rubric", True)) or bool(v.get("problems")))
        except Exception:
            return 0

    def cluster_ci(groups):
        k = np.array([g[0] for g in groups], float)
        n = np.array([g[1] for g in groups], float)
        idx = np.random.default_rng(20261015).integers(0, len(k), (10000, len(k)))
        b = k[idx].sum(1) / n[idx].sum(1)
        return [100 * float(np.quantile(b, 0.025)), 100 * float(np.quantile(b, 0.975))]
    S = json.load(open(os.path.join(RES, "e6_summary_openai.json")))
    for j in JUDGES:
        for kind, want in (("detected_ci", True), ("false_alarm_ci", False)):
            g = defaultdict(lambda: [0, 0])
            for r in recs.values():
                if r["judge"] == j and r["verdict_raw"] and bool(r["violations"]) == want:
                    g[(r["exp"], r["src_key"])][0] += flagged(r)
                    g[(r["exp"], r["src_key"])][1] += 1
            S["judges"][j][kind] = cluster_ci(list(g.values()))
    json.dump(S, open(os.path.join(RES, "e6_summary_openai.json"), "w"), indent=1)
    # cost from the recorded usage
    from collections import Counter
    u = Counter()
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            u[(r["judge"], "in")] += max(0, r["prompt_tokens"])
            u[(r["judge"], "cached")] += r.get("cached_tokens") or 0
            u[(r["judge"], "out")] += max(0, r["output_tokens"])
    prices = {"gpt-6.1-terra": (1.00, 0.05, 5.00), "gpt-6-luna": (0.10, 0.01, 0.50)}
    print({j: round((u[(j, "in")] - u[(j, "cached")]) / 1e6 * p[0] + u[(j, "cached")] / 1e6 * p[1]
                    + u[(j, "out")] / 1e6 * p[2], 3) for j, p in prices.items()})


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        analyze()
