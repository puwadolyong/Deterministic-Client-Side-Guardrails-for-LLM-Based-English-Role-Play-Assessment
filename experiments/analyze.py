"""Analysis of the recorded payloads: the logged application runs (L), the repeated-request study
(E1) and the objective-tracking study (E2). Every payload is viewed twice, as a trusting client
would display it (raw) and after the rule-based guard (guarded). Writes results/summary.json."""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import beta, mannwhitneyu, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOGS = [os.path.join(HERE, "data", "turns_run1.jsonl"), os.path.join(HERE, "data", "turns_run2.jsonl")]
STUDY = os.path.join(HERE, "data", "study_utterances.txt")
MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]


def jl(p):
    """Records of a calls file, one per job key (a resumed run cannot count a job twice)."""
    if not os.path.exists(p):
        return []
    out, seen = [], set()
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            k = r.get("key")
            if k is None or k not in seen:
                seen.add(k)
                out.append(r)
    return out


def cp_upper(k, n, a=0.05):
    return float(beta.ppf(1 - a / 2, k + 1, n - k)) if k < n else 1.0


def cp(k, n, a=0.05):
    lo = float(beta.ppf(a / 2, k, n - k + 1)) if k > 0 else 0.0
    return lo, cp_upper(k, n, a)


def cluster_ci(groups, B=10000, a=0.05, seed=20261015):
    """Percentile cluster-bootstrap CI of a pooled proportion. groups: one (k, n) per cluster
    (an utterance in E1, a probe in E2); clusters are resampled with replacement, so the
    repetitions of one utterance are not treated as independent."""
    k = np.array([g[0] for g in groups], float)
    n = np.array([g[1] for g in groups], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), (B, len(k)))
    r = k[idx].sum(1) / n[idx].sum(1)
    return float(np.quantile(r, a / 2)), float(np.quantile(r, 1 - a / 2))


def score_counts(sc):
    return {"n": len(sc), "ge50": int(sum(s is not None and s >= 50 for s in sc)),
            "gt55": int(sum(s is not None and s > 55 for s in sc)),
            "counts": {str(k): v for k, v in sorted(Counter(sc).items(), key=lambda x: (x[0] is None, x[0]))}}


def violations(view, utt):
    """Which rubric rules the displayed result breaks. Applied to the raw view and, as a check,
    to the guarded view (where every count must be zero)."""
    v = set()
    s, corr, q = view["score"], view["correction"], view["quests"]
    nw = len(G.words(utt))
    if s is None or not (0 <= s <= 100):
        v.add("V1")
    if s is not None and corr and s >= 90:
        v.add("V2")
    if s is not None and s > 55 and G.is_fragment(utt):
        v.add("V3")
    if q and ((s is not None and s < 50) or nw < 4):
        v.add("V4")
    if any(not (1 <= x <= 3) for x in q):
        v.add("V5")
    m = G.SHAPE.search(corr or "")
    if m and nw >= 4 and G.anchored_retention(utt, m.group(1), m.group(2)) < 0.35:
        v.add("V6")
    return v


def views(rec, utt):
    raw = G.raw_view(rec["raw"])
    g, fired = G.guard(rec["raw"], utt)
    return raw, g, fired


S = {}

# ============================================================ L: the two logged application runs
cls_of = {}
for line in open(STUDY, encoding="utf-8"):
    t = line.strip()
    if t and not t.startswith("#") and t.count("|") == 2:
        s, c, u = (x.strip() for x in t.split("|"))
        cls_of[(s, u)] = c
L = []
for i, p in enumerate(LOGS):
    for t in jl(p):
        t["_log"] = f"run{i + 1}"
        L.append(t)
Lv = Counter()
Lfired = Counter()
L_r4 = []
for t in L:
    raw, g, fired = views(t, t["userText"])
    for x in violations(raw, t["userText"]):
        Lv[x] += 1
    assert not violations(g, t["userText"]), t
    for f in fired:
        Lfired[f] += 1
    if "R4" in fired:
        L_r4.append({"log": t["_log"], "turn": int(t["turn"]), "utterance": t["userText"],
                     "class": cls_of.get((t["scenario"], t["userText"])), "score": raw["score"], "quests": raw["quests"]})
# corrections of class-B sentences in L, measured by (2): the basis of the 0.35 threshold
retB = []
for t in L:
    m = G.SHAPE.search(G.raw_view(t["raw"])["correction"])
    if m and cls_of.get((t["scenario"], t["userText"])) == "B" and len(G.words(t["userText"])) >= 4:
        retB.append(G.retained(m.group(1), m.group(2)))
L_any = Counter()
L_n = Counter()
for t in L:
    k = (t["scenario"], t["userText"])
    L_n[k] += 1
    L_any[k] += bool(violations(G.raw_view(t["raw"]), t["userText"]))
S["logged"] = {"turns": len(L), "dates": sorted({t["at"][:10] for t in L}),
               "raw_any": sum(L_any.values()), "raw_any_ci_cluster": cluster_ci([(L_any[k], L_n[k]) for k in L_n]),
               "modes": dict(Counter(t["mode"] for t in L)),
               "request_ms_median": float(np.median([float(t["requestMs"]) for t in L])),
               "raw_violations": dict(Lv), "rules_fired": dict(Lfired), "r4_withdrawn": L_r4,
               "classB_corrections": {"n": len(retB), "min_retained_2": float(min(retB)),
                                      "ge_half": int(sum(x >= 0.5 for x in retB))}}

# ============================================================ the 256 scripted utterances
by_cls = defaultdict(set)
for (s, u), c in cls_of.items():
    by_cls[c].add(u)
S["study"] = {"utterances": len(cls_of),
              "classC_distinct": len(by_cls["C"]),
              "classC_not_fragment": sorted(u for u in by_cls["C"] if not G.is_fragment(u)),
              "classC_max_words": max(len(G.words(u)) for u in by_cls["C"]),
              "sentence_min_words": min(len(G.words(u)) for c in "ABD" for u in by_cls[c])}

# ============================================================ E1: repeated requests
E1 = [r for p in sorted(glob.glob(os.path.join(RES, "e1_calls*.jsonl"))) for r in jl(p)]
S["e1"] = {}
for model in MODELS:
    recs = [r for r in E1 if r["model"] == model and r["raw"] is not None]
    if not recs:
        continue
    by_item = defaultdict(list)
    for r in recs:
        by_item[r["item"]].append(r)
    viol_raw, viol_g, fired = Counter(), Counter(), Counter()
    viol_by_cls = defaultdict(Counter)
    fmt = Counter()
    per_cls = defaultdict(lambda: defaultdict(list))
    rep = {k: {"raw": [], "guarded": []} for k in ("tier", "status", "corr", "credit", "cheer")}
    sds = defaultdict(list)
    ranges = defaultdict(list)
    any_groups, cred_c_groups, cred_c_scores, r4_ab = [], [], [], []
    c_above = Counter()
    for item, rs in by_item.items():
        utt, cls = rs[0]["text"], rs[0]["cls"]
        tiers = {"raw": [], "guarded": []}
        stat, corr, cred, cheer = ({"raw": [], "guarded": []} for _ in range(4))
        scores_raw = []
        k_any = k_cred = 0
        for r in rs:
            raw, g, f = views(r, utt)
            fmt[raw["format"]] += 1
            vr = violations(raw, utt)
            for x in vr:
                viol_raw[x] += 1
                viol_by_cls[cls][x] += 1
            if vr:
                viol_raw["any"] += 1
                k_any += 1
            if cls == "C" and raw["quests"]:
                k_cred += 1
                cred_c_scores.append(raw["score"])
            if cls in "AB" and raw["quests"] != g["quests"]:
                r4_ab.append((utt, raw["score"]))
            if cls == "C" and g["score"] is not None and g["score"] > 55:
                c_above[utt] += 1
            for x in violations(g, utt):
                viol_g[x] += 1
            for x in f:
                fired[x] += 1
            for name, vw in (("raw", raw), ("guarded", g)):
                sc = vw["score"] if (vw["score"] is not None and 0 <= vw["score"] <= 100) else None
                tiers[name].append(G.tier(sc))
                stat[name].append(vw["status"])
                corr[name].append(bool(vw["correction"]))
                cred[name].append(tuple(sorted(vw["quests"])))
                cheer[name].append(sc is not None and sc >= 90)
                per_cls[cls][name + "_score"].append(sc if sc is not None else np.nan)
                per_cls[cls][name + "_corr"].append(bool(vw["correction"]))
                per_cls[cls][name + "_credit"].append(bool(vw["quests"]))
            scores_raw.append(raw["score"])
        any_groups.append((k_any, len(rs)))
        if cls == "C":
            cred_c_groups.append((k_cred, len(rs)))
        if len(rs) >= 2:
            sr = [x for x in scores_raw if x is not None]
            sds[cls].append(float(np.std(sr, ddof=1)) if len(sr) > 1 else 0.0)
            ranges[cls].append(max(sr) - min(sr) if sr else 0)
            for name in ("raw", "guarded"):
                rep["tier"][name].append(len(set(tiers[name])) == 1)
                rep["status"][name].append(len(set(stat[name])) == 1)
                rep["corr"][name].append(len(set(corr[name])) == 1)
                rep["credit"][name].append(len(set(cred[name])) == 1)
                rep["cheer"][name].append(len(set(cheer[name])) == 1)
    n = len(recs)
    out = {"calls": n, "items": len(by_item), "reps": max(len(v) for v in by_item.values()),
           "format": dict(fmt), "raw_violations": {k: v for k, v in viol_raw.items()},
           "raw_any_ci": cp(viol_raw["any"], n), "raw_any_ci_cluster": cluster_ci(any_groups),
           "classC_credit_raw": {"k": sum(k for k, _ in cred_c_groups), "n": sum(n_ for _, n_ in cred_c_groups),
                                 "ci_cluster": cluster_ci(cred_c_groups)},
           "credited_fragment_scores": score_counts(cred_c_scores), "r4_withdrawn_AB": r4_ab,
           "classC_guarded_above55": dict(c_above),
           "request_ms_median": float(np.median([float(r["ms"]) for r in recs])),
           "guarded_violations": dict(viol_g), "rules_fired": dict(fired),
           "raw_violations_by_class": {c: dict(v) for c, v in viol_by_cls.items()},
           "unanimous_pct": {k: {nm: 100 * float(np.mean(v[nm])) for nm in v} for k, v in rep.items()},
           "score_sd_by_class": {c: {"median": float(np.median(v)), "mean": float(np.mean(v)),
                                     "max": float(np.max(v))} for c, v in sds.items()},
           "score_range_by_class": {c: {"median": float(np.median(v)), "max": float(np.max(v)),
                                        "pct_ge10": 100 * float(np.mean(np.array(v) >= 10))} for c, v in ranges.items()},
           "by_class": {}}
    for c, d in sorted(per_cls.items()):
        out["by_class"][c] = {nm: {"score_median": float(np.nanmedian(d[nm + "_score"])),
                                   "score_mean": float(np.nanmean(d[nm + "_score"])),
                                   "corr_pct": 100 * float(np.mean(d[nm + "_corr"])),
                                   "credit_pct": 100 * float(np.mean(d[nm + "_credit"])),
                                   "fluent_pct": 100 * float(np.nanmean(np.array(d[nm + "_score"]) >= 90))}
                              for nm in ("raw", "guarded")}
    a = np.array(per_cls["A"]["guarded_score"]); b = np.array(per_cls["B"]["guarded_score"])
    cc = np.array(per_cls["C"]["guarded_score"])
    out["auc_A_vs_B"] = float(mannwhitneyu(a[~np.isnan(a)], b[~np.isnan(b)]).statistic / (np.sum(~np.isnan(a)) * np.sum(~np.isnan(b))))
    out["auc_B_vs_C"] = float(mannwhitneyu(b[~np.isnan(b)], cc[~np.isnan(cc)]).statistic / (np.sum(~np.isnan(b)) * np.sum(~np.isnan(cc))))
    S["e1"][model] = out

# ============================================================ E2: objective tracking
E2 = [r for p in sorted(glob.glob(os.path.join(RES, "e2_calls*.jsonl"))) for r in jl(p)]
S["e2"] = {}
examples = defaultdict(list)
for model in MODELS:
    recs = [r for r in E2 if r["model"] == model and r["raw"] is not None]
    if not recs:
        continue
    res = {}
    for cls in ("A", "B", "C"):
        rs = [r for r in recs if r["cls"] == cls]
        d = {}
        for name in ("raw", "guarded"):
            tgt, other, score = [], [], []
            for r in rs:
                raw, g, f = views(r, r["text"])
                vw = raw if name == "raw" else g
                tgt.append(r["objective"] in vw["quests"])
                other.append(any(q != r["objective"] for q in vw["quests"]))
                score.append(vw["score"] if vw["score"] is not None else np.nan)
                if name == "guarded" and r["objective"] in raw["quests"] and r["objective"] not in g["quests"]:
                    examples[(model, cls)].append((r["scenario"], r["objective"], r["text"], raw["score"]))
            k = int(np.sum(tgt))
            d[name] = {"n": len(rs), "target_credit": k, "target_credit_pct": 100 * k / len(rs),
                       "target_credit_ci": cp(k, len(rs)), "other_credit_pct": 100 * float(np.mean(other)),
                       "score_median": float(np.nanmedian(score))}
        res[cls] = d
    # per-probe unanimity of the credit decision across repetitions
    by_probe = defaultdict(list)
    for r in recs:
        by_probe[r["item"]].append(r)
    unan = {"raw": [], "guarded": []}
    for item, rs in by_probe.items():
        for name in unan:
            dec = []
            for r in rs:
                raw, g, f = views(r, r["text"])
                dec.append(r["objective"] in (raw if name == "raw" else g)["quests"])
            unan[name].append(len(set(dec)) == 1)
    res["credit_unanimous_pct"] = {k: 100 * float(np.mean(v)) for k, v in unan.items()}
    vr = Counter()
    any_by_probe, cred_by_probe, cred_scores, r4ab = Counter(), Counter(), [], 0
    for r in recs:
        raw, g, f = views(r, r["text"])
        v = violations(raw, r["text"])
        for x in v:
            vr[x] += 1
        vr["any"] += bool(v)
        any_by_probe[r["item"]] += bool(v)
        if r["cls"] == "C" and r["objective"] in raw["quests"]:
            cred_by_probe[r["item"]] += 1
            cred_scores.append(raw["score"])
        if r["cls"] in "AB" and raw["quests"] != g["quests"]:
            r4ab += 1
        assert not violations(g, r["text"])
    res["calls"] = len(recs)
    res["probes"] = len(by_probe)
    res["raw_violations"] = dict(vr)
    res["raw_any_ci"] = cp(vr["any"], len(recs))
    res["raw_any_ci_cluster"] = cluster_ci([(any_by_probe[i], len(rs)) for i, rs in by_probe.items()])
    c_probes = [i for i, rs in by_probe.items() if rs[0]["cls"] == "C"]
    res["C"]["raw"]["target_credit_ci_cluster"] = cluster_ci([(cred_by_probe[i], len(by_probe[i])) for i in c_probes])
    res["C"]["probes"] = len(c_probes)
    # cluster-bootstrap CI of target credit for every class and view (Fig. 3), probes as clusters,
    # in the same probe order as above so that the class-C raw interval is the one in the text
    for cls in ("A", "B", "C"):
        ids = [i for i, rs in by_probe.items() if rs[0]["cls"] == cls]
        for name in ("raw", "guarded"):
            grp = []
            for i in ids:
                k = 0
                for r in by_probe[i]:
                    raw, g, f = views(r, r["text"])
                    k += r["objective"] in (raw if name == "raw" else g)["quests"]
                grp.append((k, len(by_probe[i])))
            res[cls][name]["fig_ci_cluster"] = cluster_ci(grp)
    # zero guarded credit: Clopper-Pearson upper bound with trials, and with probes, as the independent units
    res["C"]["guarded"]["target_credit_upper_probes"] = cp_upper(0, len(c_probes))
    res["credited_fragment_scores"] = score_counts(cred_scores)
    res["r4_withdrawn_AB"] = r4ab
    res["request_ms_median"] = float(np.median([float(r["ms"]) for r in recs]))
    res["withdrawn_examples"] = {c: examples[(model, c)][:12] for c in ("A", "B", "C")}
    S["e2"][model] = res

# ============================================================ R5: earlier phrase-level form vs utterance-anchored form
# Every correction hidden by either form is written to results/audit_r5.csv with the category
# assigned in audit_labels.json (assigned with the AI assistant against the written criteria in that
# file and checked by the authors; released with the data; an unlabelled correction stops the analysis).
LABELS = json.load(open(os.path.join(HERE, "audit_labels.json"), encoding="utf-8"))
CAT = {(x["utterance"], x["original"], x["corrected"]): x["category"] for x in LABELS["items"]}
allrecs = [(t["raw"], t["userText"], f"L {t['_log']} (gemini-3.5-flash)") for t in L] +           [(r["raw"], r["text"], ("E1 " if "objective" not in r else "E2 ") + r["model"])
           for r in E1 + E2 if r["raw"] is not None]
r5 = {"payloads": len(allrecs), "with_correction": sum(bool(G.raw_view(raw)["correction"]) for raw, _, _ in allrecs)}
audit = []
for raw, utt, src in allrecs:
    he, hc = "R5" in G.guard(raw, utt, "phrase")[1], "R5" in G.guard(raw, utt, "anchored")[1]
    if he or hc:
        m = G.SHAPE.search(G.raw_view(raw)["correction"])
        key = (utt, m.group(1), m.group(2))
        assert key in CAT, ("unlabelled correction", key)
        audit.append({"source": src, "utterance": utt, "original": m.group(1), "corrected": m.group(2),
                      "hidden_by_earlier": int(he), "hidden_by_current": int(hc), "category": CAT[key]})
with open(os.path.join(RES, "audit_r5.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(audit[0]))
    w.writeheader()
    w.writerows(audit)
model_of = lambda src: "gemini-3.5-flash" if src.startswith("L ") else src.split(" ", 1)[1]
for variant, col in (("phrase", "hidden_by_earlier"), ("anchored", "hidden_by_current")):
    rows = [a for a in audit if a[col]]
    r5[variant] = {"hidden": len(rows), "by_category": dict(Counter(a["category"] for a in rows)),
                   "by_model": dict(Counter(model_of(a["source"]) for a in rows))}
only = [a for a in audit if a["hidden_by_earlier"] and not a["hidden_by_current"]]
r5["earlier_only"] = {"hidden": len(only), "by_category": dict(Counter(a["category"] for a in only)),
                      "by_model": dict(Counter(model_of(a["source"]) for a in only)),
                      "by_model_category": {m: dict(Counter(a["category"] for a in only if model_of(a["source"]) == m))
                                            for m in sorted({model_of(a["source"]) for a in only})}}
# how often the quoted Original is the learner's whole utterance (n(u) >= 4), per model
whole = defaultdict(lambda: [0, 0])
for raw, utt, src in allrecs:
    m = G.SHAPE.search(G.raw_view(raw)["correction"])
    if m and len(G.words(utt)) >= 4:
        o = [w.lower() for w in G.words(m.group(1))]
        whole[model_of(src)][0] += o == [w.lower() for w in G.words(utt)]
        whole[model_of(src)][1] += 1
r5["original_is_whole_utterance"] = {k: {"k": v[0], "n": v[1], "pct": 100 * v[0] / v[1]} for k, v in whole.items()}
r5["current_not_earlier"] = sum(1 for a in audit if a["hidden_by_current"] and not a["hidden_by_earlier"])
r5["audit_rows"] = len(audit)
S["r5"] = r5
# R4 withdrawals from complete sentences (classes A and B) in every set, for the audit
S["r4_withdrawn_AB"] = {"L": sum(1 for x in L_r4 if x["class"] in ("A", "B")),
                        **{f"E1 {m}": len(S["e1"][m]["r4_withdrawn_AB"]) for m in S["e1"]},
                        **{f"E2 {m}": S["e2"][m]["r4_withdrawn_AB"] for m in S["e2"]}}
# R4 withdrawals from class-C utterances that R3 does not treat as fragments (e.g. "Stop here")
nf = set(S["study"]["classC_not_fragment"])
r4nf, r4rows = Counter(), []
for raw, utt, src in allrecs:
    g, f = G.guard(raw, utt)
    if "R4" in f:
        rv = G.raw_view(raw)
        r4rows.append({"source": src, "utterance": utt, "words": len(G.words(utt)), "r3_fragment": int(G.is_fragment(utt)),
                       "raw_score": rv["score"], "raw_objectives": ";".join(map(str, rv["quests"])),
                       "guarded_objectives": ";".join(map(str, g["quests"]))})
        if utt in nf:
            r4nf[utt] += 1
with open(os.path.join(RES, "audit_r4.csv"), "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(r4rows[0]))
    w.writeheader()
    w.writerows(r4rows)
S["r4_withdrawn_all"] = len(r4rows)
S["r4_withdrawn_nonfragment_C"] = dict(r4nf)


# ============================================================ review additions (what the guard leaves visible)
def _obj(raw):
    try:
        o = json.loads(G.strip_fence(raw.strip()))
        return o if isinstance(o, dict) else {}
    except Exception:
        return {}
srcmodel = lambda src: model_of(src)
# R3 and the confirmation line (commit 204cd21): raw views that showed "Great! Your sentence is
# grammatically correct." under a score that R3 caps at 55
conf = Counter()
for raw, utt, src in allrecs:
    rv = G.raw_view(raw)
    g, f = G.guard(raw, utt)
    if "R3" in f and rv["confirmation"]:
        conf[srcmodel(src)] += 1
S["r3_confirmation_removed"] = dict(conf)
# fields left on the coaching card when the anchored R5 hides the correction line
hf = Counter()
for raw, utt, src in allrecs:
    g, f = G.guard(raw, utt)
    if "R5" in f:
        o = _obj(raw)
        hf["n"] += 1
        hf["status_" + g["status"]] += 1
        for k in ("tip", "tipThai", "betterPhrasing", "pronunciation"):
            hf[k] += bool((o.get(k) or "").strip())
S["r5"]["anchored_hidden_fields"] = dict(hf)
# corrections displayed by the guard (not audited): low retention and identities
lowr, ident, shown = Counter(), Counter(), Counter()
for raw, utt, src in allrecs:
    g, f = G.guard(raw, utt)
    if not g["correction"]:
        continue
    shown[srcmodel(src)] += 1
    m = G.SHAPE.search(g["correction"])
    if not m:
        continue
    if [w.lower() for w in G.words(m.group(1))] == [w.lower() for w in G.words(m.group(2))]:
        ident[srcmodel(src)] += 1
    if len(G.words(utt)) >= 4 and G.anchored_retention(utt, m.group(1), m.group(2)) < 0.6:
        lowr[srcmodel(src)] += 1
S["r5"]["shown"] = {"total": sum(shown.values()), "by_model": dict(shown),
                    "rho_035_060": sum(lowr.values()), "rho_035_060_by_model": dict(lowr),
                    "identity": sum(ident.values()), "identity_by_model": dict(ident)}
# upper side of the 0.35 threshold in L: retention of the corrections that replaced the sentence
REPL = ("other_utterance", "premise_rewrite", "invented_quote")
rep2, repA = [], []
for raw, utt, src in allrecs:
    if not src.startswith("L "):
        continue
    m = G.SHAPE.search(G.raw_view(raw)["correction"])
    if m and len(G.words(utt)) >= 4 and CAT.get((utt, m.group(1), m.group(2))) in REPL:
        rep2.append(G.retained(m.group(1), m.group(2)))
        repA.append(G.anchored_retention(utt, m.group(1), m.group(2)))
S["logged"]["replaced_corrections"] = {"n": len(rep2), "max_retained_2": max(rep2) if rep2 else None,
                                       "max_retained_1": max(repA) if repA else None}

S["request_ms_median"] = {m: float(np.median([float(r["ms"]) for r in E1 + E2 if r["model"] == m and r["raw"] is not None]))
                          for m in MODELS}
json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:12000])
