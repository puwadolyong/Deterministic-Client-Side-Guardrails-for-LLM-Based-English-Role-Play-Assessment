"""Threshold sensitivity of the guard on the recorded payloads (L, E1, E2): no new requests.

  R5  retention threshold tau of Eq. (1), swept from 0.20 to 0.60. Every correction of a >= 4-word utterance with
      rho < 0.60 is labelled (audit_labels.json, plus sensitivity_labels.json for 0.35 <= rho < 0.60), so for each
      tau the hidden corrections are split into replacements (different utterance, premise rewrite, invented
      quotation) and corrections of a phrase (grammatical, wording, wrong).
  R4  minimum word count k for objective credit, swept from 1 (no condition) to 6, with the score floor of 50
      kept: credit left on fragments and on complete sentences, and credit withdrawn from short non-fragments
      (credited ones: "Stop here", "Turn left", "Twice a day").
Writes results/sensitivity.json."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
from baseline_repair import MODELS, records

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOGS = [os.path.join(HERE, "data", "turns_run1.jsonl"), os.path.join(HERE, "data", "turns_run2.jsonl")]
STUDY = os.path.join(HERE, "data", "study_utterances.txt")
REPL = {"other_utterance", "premise_rewrite", "invented_quote"}
PHRASE = {"grammar", "style", "wrong"}
TAUS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
KS = [1, 2, 3, 4, 5, 6]


def load():
    cls_of = {}
    for line in open(STUDY, encoding="utf-8"):
        t = line.strip()
        if t and not t.startswith("#") and t.count("|") == 2:
            s, c, u = (x.strip() for x in t.split("|"))
            cls_of[(s, u)] = c
    out = []
    for p in LOGS:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                t = json.loads(l)
                out.append({"raw": t["raw"], "u": t["userText"], "cls": cls_of.get((t["scenario"], t["userText"])),
                            "set": "L"})
    for m in MODELS:
        for exp in ("e1", "e2"):
            for r in records(exp, m):
                if r["raw"] is not None:
                    out.append({"raw": r["raw"], "u": r["text"], "cls": r["cls"], "set": exp.upper()})
    return out


def main():
    P = load()
    lab = {}
    audit_keys = {(x["utterance"], x["original"], x["corrected"])
                  for x in json.load(open(os.path.join(HERE, "audit_labels.json"), encoding="utf-8"))["items"]}
    for f in ("audit_labels.json", "sensitivity_labels.json"):
        for x in json.load(open(os.path.join(HERE, f), encoding="utf-8"))["items"]:
            lab[(x["utterance"], x["original"], x["corrected"])] = x["category"]

    # ---------------------------------------------------------------- R5
    corr, band_new_keys = [], []          # band_new_keys: the corrections themselves, to count distinct ones
    for p in P:
        m = G.SHAPE.search(G.raw_view(p["raw"])["correction"])
        if m and len(G.words(p["u"])) >= 4:
            rho = G.anchored_retention(p["u"], m.group(1), m.group(2))
            key = (p["u"], m.group(1), m.group(2))
            corr.append((rho, lab.get(key), key in audit_keys))
            if 0.35 <= rho < 0.60 and key not in audit_keys:
                band_new_keys.append(key)
    assert all(c is not None for rho, c, _ in corr if rho < max(TAUS)), "unlabelled correction below the sweep"
    band = [(rho, c, a) for rho, c, a in corr if 0.35 <= rho < 0.60]
    band_new = [x for x in band if not x[2]]
    r5 = []
    for tau in TAUS:
        hid = Counter("repl" if c in REPL else "phrase" for rho, c, _ in corr if rho < tau)
        r5.append({"tau": tau, "hidden": hid["repl"] + hid["phrase"], "replacements_hidden": hid["repl"],
                   "phrase_hidden": hid["phrase"],
                   "replacements_shown_below_060": sum(1 for rho, c, _ in corr if tau <= rho < 0.60 and c in REPL)})
    repl_total = sum(1 for rho, c, _ in corr if rho < 0.60 and c in REPL)

    # ---------------------------------------------------------------- R4
    credited = [p for p in P if G.raw_view(p["raw"])["quests"]]
    r4 = []
    for k in KS:
        row = Counter()
        for p in credited:
            rv = G.raw_view(p["raw"])
            n = len(G.words(p["u"]))
            score_ok = rv["score"] is None or rv["score"] >= 50
            kept = score_ok and n >= k
            group = ("fragment" if G.is_fragment(p["u"]) else
                     "short" if p["cls"] == "C" else "sentence")
            row[f"{group}_credited"] += 1
            row[f"{group}_kept"] += kept
        r4.append({"k": k, **row})
    short3 = sorted({p["u"] for p in credited if p["cls"] == "C" and not G.is_fragment(p["u"])
                     and len(G.words(p["u"])) == 3 and (G.raw_view(p["raw"])["score"] or 0) >= 50})
    sent_words = sorted({len(G.words(p["u"])) for p in credited if p["cls"] in ("A", "B", "D")})
    out = {"payloads": len(P), "corrections_ge4": len(corr), "replacements_below_060": repl_total,
           "band_035_060": len(band), "band_new_labels": len(band_new),
           "band_new_distinct": len({k for k in band_new_keys}),
           "r5": r5, "r4": r4, "credited_sentence_word_counts": sent_words[:5],
           "credited_three_word_short": short3}
    json.dump(out, open(os.path.join(RES, "sensitivity.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
