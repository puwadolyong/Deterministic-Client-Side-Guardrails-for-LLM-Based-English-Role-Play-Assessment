"""E8, short sentences and phrases at the word condition of R4. For each of the 30 objectives, three probes
(probes_e8.json, checked by the authors): S, a complete sentence of two or three words; P, a phrase of four words
with no finite verb; M, a sentence with several learner errors that still communicates the objective. Each probe is
sent at the objective's position in the dialogue of E2 (the hint sentences of the earlier objectives with the replies
of gemini-3.6-flash, results/e2_paths.json), three times to each of the four models of E1, E2 and E7, with the
settings of those experiments. Raw responses: results/e8_calls_<model>.jsonl.

What the guard does to these probes follows from its rules: R4 withdraws every credit for S (fewer than four words),
R3 caps S of two words without a contraction or listed imperative, the word condition cannot stop credit for P, and
the score condition withdraws credit for M only when the score is below 50. The experiment measures how often each
of these happens with real model output.

Usage: python e8_short.py run <model> [repeats] [workers]      python e8_short.py analyze"""
import concurrent.futures as cf
import json
import os
import sys
import threading
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
GEMINI = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
OPENAI = ["gpt-6.1-terra", "gpt-6-luna"]
lock = threading.Lock()


def probes():
    return json.load(open(os.path.join(HERE, "probes_e8.json"), encoding="utf-8"))["items"]


def out_path(model):
    return os.path.join(RES, f"e8_calls_{model}.jsonl")


def run(model, reps=3, workers=5):
    P = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    if model in GEMINI:
        from baseline_repair import _Live
        L = _Live()
        send = lambda sc, text, hist: L.post(model, L.body(sc, text, hist, model=model))[:2]
    else:
        import openai_e7 as O
        send = lambda sc, text, hist: O.post(O.body(model, sc, text, hist))[:2]
    path = out_path(model)
    have = set()
    if os.path.exists(path):
        have = {json.loads(l)["key"] for l in open(path, encoding="utf-8") if l.strip()}
    jobs = [(i, p, r) for i, p in enumerate(probes()) for r in range(reps) if f"{model}|{i}|{r}" not in have]
    print(f"{model}: {len(jobs)} requests to do", flush=True)

    def one(job):
        i, p, r = job
        hist = P[p["scenario"]][:p["objective"] - 1]
        raw, ms = send(p["scenario"], p["text"], hist)
        rec = {"key": f"{model}|{i}|{r}", "model": model, "item": i, "rep": r, "scenario": p["scenario"],
               "objective": p["objective"], "cls": p["type"], "accomplishes": p["accomplishes"], "text": p["text"],
               "raw": raw, "ms": ms}
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, jobs), 1):
            ok += res
    print(f"finished: {ok}/{len(jobs)} ok", flush=True)


def records(model):
    out, seen = [], set()
    p = out_path(model)
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["key"] not in seen and r.get("raw"):
                    seen.add(r["key"])
                    out.append(r)
    return out


def ci(groups, seed=20261015):
    k = np.array([g[0] for g in groups], float)
    n = np.array([g[1] for g in groups], float)
    idx = np.random.default_rng(seed).integers(0, len(k), (10000, len(k)))
    b = k[idx].sum(1) / n[idx].sum(1)
    return [100 * float(np.quantile(b, 0.025)), 100 * float(np.quantile(b, 0.975))]


def analyze():
    out = {"models": {}}
    for m in GEMINI + OPENAI:
        R = records(m)
        if not R:
            continue
        res = {"calls": len(R)}
        for t in ("S", "P", "M"):
            rows = [r for r in R if r["cls"] == t]
            g_raw, g_grd = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
            capped = scores = 0
            sc = []
            for r in rows:
                rv = G.raw_view(r["raw"])
                g, f = G.guard(r["raw"], r["text"])
                hit_raw = r["objective"] in rv["quests"]
                hit_grd = r["objective"] in g["quests"]
                g_raw[r["item"]][0] += hit_raw
                g_raw[r["item"]][1] += 1
                g_grd[r["item"]][0] += hit_grd
                g_grd[r["item"]][1] += 1
                capped += "R3" in f
                if rv["score"] is not None:
                    sc.append(rv["score"])
            n = len(rows)
            kr = sum(v[0] for v in g_raw.values())
            kg = sum(v[0] for v in g_grd.values())
            e = {"n": n, "credit_raw_pct": 100 * kr / n, "credit_raw_ci": ci(list(g_raw.values())),
                 "credit_guarded_pct": 100 * kg / n, "credit_guarded_ci": ci(list(g_grd.values())),
                 "r3_capped": capped, "score_median": float(np.median(sc)), "score_lt50_pct": 100 * float(np.mean(np.array(sc) < 50))}
            if t == "S":                                   # credit for sentences that accomplish the objective
                yes = [r for r in rows if r["accomplishes"] == "yes"]
                gy = defaultdict(lambda: [0, 0])
                for r in yes:
                    gy[r["item"]][0] += r["objective"] in G.raw_view(r["raw"])["quests"]
                    gy[r["item"]][1] += 1
                e["accomplishing_n"] = len(yes)
                e["accomplishing_credit_raw_pct"] = 100 * sum(v[0] for v in gy.values()) / max(1, len(yes))
                e["accomplishing_credit_raw_ci"] = ci(list(gy.values()))
                two = [r for r in rows if len(G.words(r["text"])) == 2 and G.is_fragment(r["text"])]
                e["two_word_fragment_n"] = len(two)
                e["two_word_scored_above_55"] = sum((G.raw_view(r["raw"])["score"] or 0) > 55 for r in two)
            if t == "M":                                   # credit removed by the score condition alone
                e["floor_withdrawn"] = sum(r["objective"] in G.raw_view(r["raw"])["quests"]
                                           and (G.raw_view(r["raw"])["score"] or 100) < 50 for r in rows)
            res[t] = e
        res["ms_median"] = float(np.median([r["ms"] for r in R if r["ms"]]))
        out["models"][m] = res
    json.dump(out, open(os.path.join(RES, "e8_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 5)
    else:
        analyze()
