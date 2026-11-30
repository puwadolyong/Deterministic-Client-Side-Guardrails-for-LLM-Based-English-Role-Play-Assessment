"""95% confidence intervals for the repair (re-prompting), validator, and speech experiments, with the same method as
analyze.py: a percentile cluster bootstrap (10,000 resamples) over the unit that is repeated (the flagged payload, the
judged payload, the utterance, or the recording), and Clopper-Pearson bounds for counts of zero. Paired differences
between the two judges resample payloads and take the difference of the two judges' rates on the same payloads.
Writes results/ci_extra.json."""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import beta, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
import speech_e4 as S4
import speechocean_e5 as S5
import validator_e6 as V6
from baseline_repair import MODELS, violations

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
B, SEED = 10000, 20261015


def cluster_ci(groups):
    k = np.array([g[0] for g in groups], float)
    n = np.array([g[1] for g in groups], float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(k), (B, len(k)))
    r = k[idx].sum(1) / n[idx].sum(1)
    return [100 * float(np.quantile(r, 0.025)), 100 * float(np.quantile(r, 0.975))]


def cp_upper(k, n):
    return 100 * (float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def grouped(rows, key, val):
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        g[key(r)][0] += val(r)
        g[key(r)][1] += 1
    return list(g.values())


out = {}

# ------------------------------------------------------------------ repair by re-prompting
rec = [json.loads(l) for l in open(os.path.join(RES, "e3_repair.jsonl"), encoding="utf-8") if l.strip()]
out["repair"] = {}
for m in MODELS:
    R = [r for r in rec if r["model"] == m]
    fin = lambda r: r["attempts"][-1]["raw"] if r["attempts"] and r["attempts"][-1]["raw"] else r["raw0"]
    left = [bool(violations(G.raw_view(fin(r)), r["text"])) for r in R]
    payloads = {r["src_key"] for r in R}
    reply = lambda r: (S4._obj(r["raw0"]).get("reply", "").strip() != S4._obj(fin(r)).get("reply", "").strip())
    score = lambda r: G.raw_view(fin(r))["score"] != G.guard(r["raw0"], r["text"])[0]["score"]
    out["repair"][m] = {
        "left_upper_trials": cp_upper(sum(left), len(R)), "left_upper_payloads": cp_upper(0, len(payloads)),
        "reply_changed_ci": cluster_ci(grouped(R, lambda r: r["src_key"], reply)),
        "score_differs_ci": cluster_ci(grouped(R, lambda r: r["src_key"], score))}

# ------------------------------------------------------------------ second model as validator
V6.analyze.__globals__["SRC"] = None
recs = {}
for l in open(os.path.join(RES, "e6_judge.jsonl"), encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        recs[r["key"]] = r


def flagged(r):
    try:
        v = json.loads(r["verdict_raw"])
        return int((not v.get("follows_rubric", True)) or bool(v.get("problems")))
    except Exception:
        return 0


out["validator"] = {}
per_payload = {}
for j in MODELS:
    R = [r for r in recs.values() if r["judge"] == j and r["verdict_raw"]]
    fl, co = [r for r in R if r["violations"]], [r for r in R if not r["violations"]]
    out["validator"][j] = {"detected_ci": cluster_ci(grouped(fl, lambda r: (r["exp"], r["src_key"]), flagged)),
                           "false_alarm_ci": cluster_ci(grouped(co, lambda r: (r["exp"], r["src_key"]), flagged))}
    for r in R:
        per_payload.setdefault((bool(r["violations"]), r["exp"], r["src_key"]), {}).setdefault(j, []).append(flagged(r))
rng = np.random.default_rng(SEED)
for kind, flag in (("false_alarm", False), ("detected", True)):
    rows = [(np.mean(v[MODELS[1]]), np.mean(v[MODELS[0]])) for k, v in per_payload.items()
            if k[0] == flag and len(v) == 2]
    a = np.array(rows)
    idx = rng.integers(0, len(a), (B, len(a)))
    d = (a[idx, 0] - a[idx, 1]).mean(1) * 100
    out["validator"][f"{kind}_diff_lite_minus_flash"] = {"diff": float((a[:, 0] - a[:, 1]).mean() * 100),
                                                        "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}

# ------------------------------------------------------------------ synthesized speech
LAB = {(x["script"], x["transcription"]): x["label"]
       for x in json.load(open(os.path.join(HERE, "e4_labels.json"), encoding="utf-8"))["items"]}
out["synth"] = {}
for m in MODELS:
    R = S4.records(S4.out_path(m))
    tx = lambda r: (S4._obj(r["raw"]).get("transcription") or "").strip()
    Bc = [r for r in R if r["cls"] == "B"]
    corr = lambda r: int(S4.norm(tx(r)) != S4.norm(r["text"]) and LAB[(r["text"], tx(r))] == "corrected")
    pron = lambda r: int(bool((S4._obj(r["raw"]).get("pronunciation") or "").strip()))
    dis = sum((G.guard(r["raw"], None)[0]["score"], G.guard(r["raw"], None)[0]["quests"],
               bool(G.guard(r["raw"], None)[0]["correction"])) !=
              (G.guard(r["raw"], r["text"])[0]["score"], G.guard(r["raw"], r["text"])[0]["quests"],
               bool(G.guard(r["raw"], r["text"])[0]["correction"])) for r in R)
    out["synth"][m] = {"classB_corrected_ci": cluster_ci(grouped(Bc, lambda r: r["item"], corr)),
                       "classB_pron_ci": cluster_ci(grouped(Bc, lambda r: r["item"], pron)),
                       "guard_disagreement_upper": cp_upper(dis, len(R))}

# ------------------------------------------------------------------ real learner speech
meta = {x["idx"]: x for x in json.load(open(os.path.join(RES, "e5_sample.json"), encoding="utf-8"))}
out["real"] = {}
for m in MODELS:
    R = []
    for l in open(S5.out_path(m), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r.get("raw"):
                R.append(r)
    tx = lambda r: (S4._obj(r["raw"]).get("transcription") or "").strip()
    w = defaultdict(list)
    sc = defaultdict(list)
    for r in R:
        w[r["idx"]].append(S4.wer(meta[r["idx"]]["text"], tx(r)) if tx(r) else 1.0)
        s = G.guard(r["raw"], None)[0]["score"]
        if s is not None:
            sc[r["idx"]].append(s)
    ids = sorted(w)
    wm = np.array([np.mean(w[i]) for i in ids])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    werb = wm[idx].mean(1) * 100
    sid = sorted(sc)
    xs = np.array([np.mean(sc[i]) for i in sid])
    ys = np.array([meta[i]["total"] for i in sid])
    rhos = []
    for row in rng.integers(0, len(sid), (2000, len(sid))):
        rhos.append(spearmanr(xs[row], ys[row]).statistic)
    dis = lambda r: int((G.guard(r["raw"], None)[0]["score"], bool(G.guard(r["raw"], None)[0]["correction"])) !=
                        (G.guard(r["raw"], meta[r["idx"]]["text"])[0]["score"],
                         bool(G.guard(r["raw"], meta[r["idx"]]["text"])[0]["correction"])))
    out["real"][m] = {"wer_ci": [float(np.quantile(werb, 0.025)), float(np.quantile(werb, 0.975))],
                      "spearman_ci": [float(np.nanquantile(rhos, 0.025)), float(np.nanquantile(rhos, 0.975))],
                      "guard_disagreement_ci": cluster_ci(grouped(R, lambda r: r["idx"], dis))}

json.dump(out, open(os.path.join(RES, "ci_extra.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
