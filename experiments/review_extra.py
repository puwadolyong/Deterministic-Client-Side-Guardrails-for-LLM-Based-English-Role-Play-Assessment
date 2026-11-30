"""Analyses on the recorded payloads that answer review points; no new requests.

  v4_split       V4 (objective credit for a short or low-scored utterance) by the kind of utterance credited:
                 an R3 fragment, a two-word imperative, a three-word phrase, or a longer utterance with a low score;
                 for E2, whether the credited objective was the probe's target.
  score_floor    credits that the score condition of R4 (s < 50) removes on its own, beyond the word condition.
  r5_paths       R5 decisions taken through Eq. (1) (the quoted phrase occurs in u) or the Eq. (2) fallback, per set;
                 for the corrections hidden on typed input, the displayed score and status and whether the replacing
                 sentence reappears in the more natural phrasing.
  resampling     how often two samples of the same request differ in reply and in guarded score (E1 and E2
                 repetitions): the baseline for the changes that repair by re-prompting makes.
  short_corpus   the SpeechOcean762 test sentences of at most four words, as written by the corpus: which ones R3
                 treats as fragments and R4 would deny credit, although they are complete sentences.
Writes results/review_extra.json."""
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
import speech_e4 as S4
import speechocean_e5 as S5
from baseline_repair import MODELS, records, violations
from sensitivity import load as load_typed

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
out = {}


def kind(u):
    w = G.words(u)
    if G.is_fragment(u):
        return "fragment"
    if len(w) <= 2:
        return "imperative_or_contraction"
    if len(w) == 3:
        return "three_words"
    return "longer"


# ---------------------------------------------------------------- V4 split (typed sets)
P = load_typed()
v4 = defaultdict(Counter)
for p in P:
    rv = G.raw_view(p["raw"])
    if "V4" in violations(rv, p["u"]):
        v4[p["set"]][kind(p["u"])] += 1
out["v4_split"] = {k: dict(v) for k, v in v4.items()}
# E2: target vs non-target credit among V4
e2t = Counter()
for m in MODELS:
    for r in records("e2", m):
        if r["raw"] is None:
            continue
        rv = G.raw_view(r["raw"])
        if "V4" in violations(rv, r["text"]):
            e2t["target" if r["objective"] in rv["quests"] else "non_target_only"] += 1
out["v4_e2_target"] = dict(e2t)

# violation rates of E1 and E2 without the V4 credits for complete short utterances (imperatives, "Twice a day")
adj = {}
for m in MODELS:
    for exp in ("e1", "e2"):
        R = [r for r in records(exp, m) if r["raw"] is not None]

        def real(r):
            v = violations(G.raw_view(r["raw"]), r["text"])
            if "V4" in v and kind(r["text"]) != "fragment" and len(G.words(r["text"])) < 4:
                v = v - {"V4"}
            return bool(v)
        n, a_ = len(R), sum(bool(violations(G.raw_view(r["raw"]), r["text"])) for r in R)
        k = sum(real(r) for r in R)
        adj[f"{exp}|{m}"] = {"n": n, "any": a_, "any_pct": 100 * a_ / n, "adj": k, "adj_pct": 100 * k / n}
out["adjusted_any"] = adj

# ---------------------------------------------------------------- score floor alone
sf = Counter()
for p in P:
    rv = G.raw_view(p["raw"])
    if rv["quests"] and len(G.words(p["u"])) >= 4 and rv["score"] is not None and rv["score"] < 50:
        sf[p["set"]] += 1
        sf["cls_" + str(p["cls"])] += 1
out["score_floor_only"] = dict(sf)

# ---------------------------------------------------------------- R5 paths
def r5_path(raw, u):
    c = G.raw_view(raw)["correction"]
    m = G.SHAPE.search(c or "")
    if not m or not (u or "").strip() or len(G.words(u)) < 4:
        return None
    trim = lambda x: " ".join(G.words(x)).lower()
    o, uu = trim(m.group(1)), " ".join(G.words(u)).lower()
    anchored = bool(o) and f" {o} " in f" {uu} "
    hidden = G.anchored_retention(u, m.group(1), m.group(2)) < 0.35
    return ("eq1" if anchored else "eq2"), hidden


paths = defaultdict(Counter)
for p in P:
    r = r5_path(p["raw"], p["u"])
    if r:
        paths[p["set"]][r[0]] += 1
        paths[p["set"]][r[0] + ("_hidden" if r[1] else "_shown")] += 1
for m in MODELS:
    for r in S4.records(S4.out_path(m)):
        tx = (S4._obj(r["raw"]).get("transcription") or "").strip()
        x = r5_path(r["raw"], tx)
        if x:
            paths["E5"][x[0]] += 1
            paths["E5"][x[0] + ("_hidden" if x[1] else "_shown")] += 1
    for l in open(S5.out_path(m), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if not r.get("raw"):
                continue
            tx = (S4._obj(r["raw"]).get("transcription") or "").strip()
            x = r5_path(r["raw"], tx)
            if x:
                paths["E6"][x[0]] += 1
                paths["E6"][x[0] + ("_hidden" if x[1] else "_shown")] += 1
out["r5_paths"] = {k: dict(v) for k, v in paths.items()}

hid = Counter()
for p in P:
    g, f = G.guard(p["raw"], p["u"])
    if "R5" in f:
        o = S4._obj(p["raw"])
        m = G.SHAPE.search(G.raw_view(p["raw"])["correction"])
        better = " ".join(G.words(o.get("betterPhrasing") or "")).lower()
        repl = " ".join(G.words(m.group(2))).lower()
        hid["n"] += 1
        hid["score_lt_90"] += g["score"] is not None and g["score"] < 90
        hid["status_" + g["status"]] += 1
        hid["replacement_in_better_phrasing"] += bool(repl) and (repl in better or better in repl and len(better) > 10)
        sc = [g["score"]] if g["score"] is not None else []
        hid["score_sum"] += sum(sc)
out["r5_hidden_typed"] = dict(hid)
out["r5_hidden_typed"]["score_mean"] = hid["score_sum"] / max(1, hid["n"])

# ---------------------------------------------------------------- resampling baseline
res = {}
for m in MODELS:
    groups = defaultdict(list)
    for exp in ("e1", "e2"):
        for r in records(exp, m):
            if r["raw"] is not None:
                groups[(exp, r["item"])].append(r)
    reply_d, score_d, n = 0, 0, 0
    for g in groups.values():
        for a, b in itertools.combinations(g, 2):
            n += 1
            reply_d += S4._obj(a["raw"]).get("reply", "").strip() != S4._obj(b["raw"]).get("reply", "").strip()
            score_d += G.guard(a["raw"], a["text"])[0]["score"] != G.guard(b["raw"], b["text"])[0]["score"]
    res[m] = {"pairs": n, "reply_differs_pct": 100 * reply_d / n, "score_differs_pct": 100 * score_d / n}
    # the same, restricted to the requests whose payload was flagged (the repair set)
    fl = [g for g in groups.values() if any(violations(G.raw_view(r["raw"]), r["text"]) for r in g)]
    rd = sd = nn = 0
    for g in fl:
        for a, b in itertools.combinations(g, 2):
            nn += 1
            rd += S4._obj(a["raw"]).get("reply", "").strip() != S4._obj(b["raw"]).get("reply", "").strip()
            sd += G.guard(a["raw"], a["text"])[0]["score"] != G.guard(b["raw"], b["text"])[0]["score"]
    res[m].update({"flagged_items_pairs": nn, "flagged_reply_differs_pct": 100 * rd / max(1, nn),
                   "flagged_score_differs_pct": 100 * sd / max(1, nn)})
out["resampling"] = res

# ---------------------------------------------------------------- short sentences of a public corpus
import pyarrow.parquet as pq
rows = pq.read_table(S5.PARQUET, columns=["text"]).to_pylist()
short = sorted({" ".join(r["text"].split()) for r in rows if len(G.words(r["text"])) <= 4})
out["short_corpus"] = {
    "test_sentences": len(rows),
    "le4_distinct": len(short),
    "by_words": dict(Counter(len(G.words(t)) for t in short)),
    "r3_fragment": [t for t in short if G.is_fragment(t)],
    "r4_denied_lt4": [t for t in short if len(G.words(t)) < 4],
    "four_words": [t for t in short if len(G.words(t)) == 4][:40],
}
_lab = json.load(open(os.path.join(HERE, "short_sentence_labels.json"), encoding="utf-8"))
assert all(t in out["short_corpus"]["r4_denied_lt4"] for t in _lab["complete_sentence_lt4"])
out["short_corpus"]["complete_sentence_lt4"] = _lab["complete_sentence_lt4"]
out["short_corpus"]["complete_note"] = _lab["note"]
out["short_corpus"]["r3_fragment_complete"] = [t for t in out["short_corpus"]["r3_fragment"]
                                               if t in _lab["complete_sentence_lt4"]]
json.dump(out, open(os.path.join(RES, "review_extra.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
