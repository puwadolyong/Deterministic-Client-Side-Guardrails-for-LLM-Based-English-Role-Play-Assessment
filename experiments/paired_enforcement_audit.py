"""Paired quality audit of the two enforcement routes on the shared 256-payload sample (E3 vs G_word).

Answers the editor's request (round 2, item 2): apply the independent audit criteria of Section 6.2 to the
outputs that are actually displayed after enforcement, keep unflagged turns unchanged, and compare, payload by
payload, (i) genuine defects left, (ii) defects newly introduced, and (iii) valid feedback lost.

Arms on the 256 shared payloads (128 guard-flagged + 128 guard-conforming, validator_e6.payload_set()):
  raw     the model's payload as a trusting client would show it (labels: results/e3_e4_shared_independent_labels.jsonl)
  G_word  the shipped guard applied to the raw payload (computed locally with guard.guard)
  repair  the last attempt of each of the 3 E3 re-prompting trials (results/e3_repair.jsonl)
Unflagged payloads are identical in every arm, so they keep the raw label in every arm.

Two kinds of request go to the same separate auditor (gemini-3.8-flash, temperature 0, no thinking):
  1. single-output audit: the exact prompt, schema and message of Section 6.2 (revision_audits.PEDAGOGICAL_AUDIT_SYS),
     applied to each enforced output; the 128 flagged raw payloads are also re-audited once, to measure how
     repeatable the auditor's own labels are.
  2. paired audit: the original and the displayed assessment side by side; the auditor says which defects were
     resolved or introduced and which valid feedback (objective credit, correction, score, tip/phrasing) was lost.

Writes results/paired_enforcement_labels.jsonl (cache) and results/paired_enforcement_audit.json.
"""
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
sys.path.insert(0, HERE)

import guard as G
import validator_e6 as V6
from baseline_repair import _Live
from revision_audits import PEDAGOGICAL_AUDIT_SYS

AUDITOR = "gemini-3.8-flash"
CACHE = os.path.join(RES, "paired_enforcement_labels.jsonl")
OUT = os.path.join(RES, "paired_enforcement_audit.json")
lock = threading.Lock()

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "formal_rubric_defect": {"type": "boolean"},
        "semantic_objective_defect": {"type": "boolean"},
        "unflagged_error_or_bad_edit": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["formal_rubric_defect", "semantic_objective_defect", "unflagged_error_or_bad_edit", "notes"],
    "propertyOrdering": ["formal_rubric_defect", "semantic_objective_defect", "unflagged_error_or_bad_edit", "notes"],
}

PAIRED_SYS = PEDAGOGICAL_AUDIT_SYS.split("Return JSON:")[0] + """
You now see TWO assessments of the same learner turn: the ORIGINAL assessment the tutor model produced, and the
SHOWN assessment that the learner will actually see after a post-processing step. Compare them and answer:
- "defect_resolved": the ORIGINAL had a genuine defect of the kinds above that the SHOWN assessment no longer has.
- "new_defect_introduced": the SHOWN assessment has a genuine defect of the kinds above that the ORIGINAL did not have.
- "valid_credit_lost": the ORIGINAL credited an objective that the utterance genuinely accomplished in a complete
  sentence (not already completed earlier), and the SHOWN assessment no longer credits it.
- "valid_correction_lost": the ORIGINAL correction fixed a genuine error in the learner's own words (or usefully
  expanded a fragment), and the SHOWN assessment removes it or replaces it with a wrong, irrelevant or less useful one.
- "valid_score_lost": the ORIGINAL score was appropriate and the SHOWN score is clearly less appropriate.
- "valid_other_feedback_lost": the ORIGINAL tip or betterPhrasing was valid and useful, and the SHOWN assessment
  removes it or makes it wrong or less useful.
Judge only pedagogical content, not wording style. The avatar's spoken reply is not feedback; ignore changes to it.

Return JSON: {"defect_resolved": bool, "new_defect_introduced": bool, "valid_credit_lost": bool,
"valid_correction_lost": bool, "valid_score_lost": bool, "valid_other_feedback_lost": bool, "notes": "short reason"}."""

PAIRED_KEYS = ["defect_resolved", "new_defect_introduced", "valid_credit_lost", "valid_correction_lost",
               "valid_score_lost", "valid_other_feedback_lost"]
PAIRED_SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "boolean"} for k in PAIRED_KEYS}, "notes": {"type": "string"}},
    "required": PAIRED_KEYS + ["notes"],
    "propertyOrdering": PAIRED_KEYS + ["notes"],
}


def guarded_json(raw, utt):
    """The G_word-guarded payload as the learner sees it, in the tutor's JSON schema (other fields untouched)."""
    o = json.loads(G.strip_fence(raw.strip()))
    gv, fired = G.guard(raw, utt)
    o = dict(o)
    o["score"] = gv["score"] if gv["has_score"] else None
    if o.get("status") is not None and G.norm_status(o.get("status")) != gv["status"]:
        o["status"] = gv["status"]
    o["correction"] = gv["correction"]
    o["questsCompleted"] = gv["quests"]
    return json.dumps(o, ensure_ascii=False), fired


def context_msg(item, SCEN, e2_paths):
    sc = SCEN[item["scenario"]]
    quests_txt = "\n".join(f"{i+1}. {q['rule']}" for i, q in enumerate(sc["quests"])) or "(Free conversation: 0 objectives)"
    hist = [] if item["exp"] == "e1" else e2_paths[item["scenario"]][:int(item["objective"]) - 1]
    hist_txt = "\n".join(f"Learner: {u}\nTutor: {a}" for u, a in hist) or "(First turn of conversation)"
    return (f"Scenario: {item['scenario']}\nObjectives:\n{quests_txt}\n\n"
            f"Prior dialogue:\n{hist_txt}\n\n"
            f"Utterance stimulus class: {item['cls']} (A=well-formed, B=one intentional grammar error, C=fragment/short, D=off-premise question)\n"
            f"Learner utterance: {item['text']}\n\n")


def body(sys_txt, msg, schema):
    return {"systemInstruction": {"parts": [{"text": sys_txt}]},
            "contents": [{"role": "user", "parts": [{"text": msg}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 800, "thinkingConfig": {"thinkingBudget": 0},
                                 "responseMimeType": "application/json", "responseSchema": schema}}


def derived_defects(lbl, item, payload):
    """Same reduction as revision_audits.part3: formal vs beyond-rule (incl. duplicate credit and unflagged B)."""
    rv = G.raw_view(payload)
    formal = bool(lbl["formal_rubric_defect"])
    prior_done = set(range(1, int(item["objective"]))) if item["exp"] == "e2" and item.get("objective") else set()
    dup_prior = bool(set(rv["quests"]) & prior_done)
    unflagged_b = item["cls"] == "B" and rv["score"] is not None and rv["score"] >= 90 and not rv["correction"]
    beyond = (not formal) and (bool(lbl["semantic_objective_defect"]) or dup_prior or unflagged_b
                               or bool(lbl["unflagged_error_or_bad_edit"]))
    return {"formal": formal, "beyond": beyond, "any": formal or beyond}


def boot_ci(per_payload_diffs, clusters, n_boot=10000, seed=20261219):
    """Percentile CI of the mean over payloads (repair trials averaged within payload), resampling clusters:
    the scripted utterance (E1) or probe (E2) behind each payload, as the cluster bootstrap of Section 4 does."""
    groups = defaultdict(list)
    for d, c in zip(per_payload_diffs, clusters):
        groups[c].append(d)
    keys = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        tot = cnt = 0
        for _ in keys:
            g = groups[keys[rng.randrange(len(keys))]]
            tot += sum(g)
            cnt += len(g)
        means.append(tot / cnt)
    means.sort()
    return [round(100 * means[int(0.025 * n_boot)], 1), round(100 * means[int(0.975 * n_boot) - 1], 1)]


def main(workers=8):
    import scen
    scen.SRC = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")   # as when E1 and E2 were run
    SCEN = scen.load()
    live = None                                  # the API key is read only if a request is not cached
    e2_paths = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    flagged, conforming = V6.payload_set()
    assert len(flagged) == 128 and len(conforming) == 128
    for x in flagged + conforming:
        x["uid"] = f"{x['exp']}|{x['src_key']}"

    raw_lbl = {}
    for l in open(os.path.join(RES, "e3_e4_shared_independent_labels.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            raw_lbl[r.get("uid") or f"{r['exp']}|{r['src_key']}"] = r
    assert all(x["uid"] in raw_lbl for x in flagged + conforming)

    rep = defaultdict(list)
    for l in open(os.path.join(RES, "e3_repair.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rep[f"{r['exp']}|{r['src_key']}"].append((r["trial"], r["attempts"][-1]["raw"]))
    assert all(len(rep[x["uid"]]) == 3 for x in flagged), "every flagged payload must have 3 repair trials"

    jobs = []   # (job_key, kind, item, original_payload, shown_payload)
    for x in flagged:
        gj, fired = guarded_json(x["raw"], x["text"])
        x["g_payload"], x["g_fired"] = gj, fired
        jobs.append((f"single|raw_retest|{x['uid']}", "single", x, None, x["raw"]))
        jobs.append((f"single|G_word|{x['uid']}", "single", x, None, gj))
        jobs.append((f"paired|G_word|{x['uid']}", "paired", x, x["raw"], gj))
        for t, rraw in sorted(rep[x["uid"]]):
            jobs.append((f"single|repair{t}|{x['uid']}", "single", x, None, rraw))
            jobs.append((f"paired|repair{t}|{x['uid']}", "paired", x, x["raw"], rraw))

    cache = {}
    if os.path.exists(CACHE):
        for l in open(CACHE, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                cache[r["job"]] = r
    todo = [j for j in jobs if j[0] not in cache]
    print(f"{len(jobs)} audit requests, {len(todo)} to do", flush=True)

    def run(job):
        key, kind, item, orig, shown = job
        ctx = context_msg(item, SCEN, e2_paths)
        if kind == "single":
            b = body(PEDAGOGICAL_AUDIT_SYS, ctx + f"Tutor raw JSON:\n{shown}", SINGLE_SCHEMA)
        else:
            b = body(PAIRED_SYS, ctx + f"ORIGINAL assessment JSON:\n{orig}\n\nSHOWN assessment JSON:\n{shown}", PAIRED_SCHEMA)
        txt = live.post(AUDITOR, b)[0]
        try:
            obj = json.loads(G.strip_fence((txt or "").strip()))
            need = SINGLE_SCHEMA["required"] if kind == "single" else PAIRED_SCHEMA["required"]
            assert all(k in obj for k in need)
        except Exception:
            return False
        rec = {"job": key, **obj}
        with lock:
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cache[key] = rec
        return True

    if todo:
        live = _Live()
        with cf.ThreadPoolExecutor(workers) as ex:
            ok = list(ex.map(run, todo))
        print(f"done: {sum(ok)} ok, {len(ok) - sum(ok)} failed (rerun to retry)", flush=True)
    missing = [j[0] for j in jobs if j[0] not in cache]
    if missing:
        print(f"{len(missing)} requests still unlabelled; rerun", flush=True)
        return

    # ---------- analysis ----------
    def single(key, item, payload):
        return derived_defects(cache[key], item, payload)

    per = []   # one row per flagged payload
    for x in flagged:
        raw_d = derived_defects(raw_lbl[x["uid"]], x, x["raw"])
        rt_d = single(f"single|raw_retest|{x['uid']}", x, x["raw"])
        g_d = single(f"single|G_word|{x['uid']}", x, x["g_payload"])
        g_p = cache[f"paired|G_word|{x['uid']}"]
        r_d = [single(f"single|repair{t}|{x['uid']}", x, rr) for t, rr in sorted(rep[x["uid"]])]
        r_p = [cache[f"paired|repair{t}|{x['uid']}"] for t, _ in sorted(rep[x["uid"]])]
        per.append({"uid": x["uid"], "cluster": f"{x['exp']}|{x['scenario']}|{x['text']}", "violations": x["violations"], "fired": x["g_fired"], "raw": raw_d, "retest": rt_d,
                    "G": g_d, "Gp": g_p, "R": r_d, "Rp": r_p})

    unflagged = [derived_defects(raw_lbl[x["uid"]], x, x["raw"]) for x in conforming]
    U_any = sum(d["any"] for d in unflagged)
    U_formal = sum(d["formal"] for d in unflagged)
    U_beyond = sum(d["beyond"] for d in unflagged)

    def avg(rows, f):              # repair: mean over its 3 trials within each payload
        return [sum(f(d) for d in r) / len(r) for r in rows]

    nF = len(per)
    out = {"auditor": AUDITOR, "label_source": "single LLM auditor, temperature 0 (not human raters)",
           "n_flagged": nF, "n_unflagged": len(conforming), "repair_trials_per_payload": 3,
           "auditor_retest_on_flagged_raw": {
               "any_defect_agreement_pct": round(100 * sum(p["raw"]["any"] == p["retest"]["any"] for p in per) / nF, 1),
               "formal_defect_agreement_pct": round(100 * sum(p["raw"]["formal"] == p["retest"]["formal"] for p in per) / nF, 1),
               "raw_any_first": sum(p["raw"]["any"] for p in per), "raw_any_retest": sum(p["retest"]["any"] for p in per)}}

    arms = {}
    for name, f_any, f_formal, f_beyond in [
        ("raw", lambda p: [p["raw"]["any"]], lambda p: [p["raw"]["formal"]], lambda p: [p["raw"]["beyond"]]),
        ("G_word", lambda p: [p["G"]["any"]], lambda p: [p["G"]["formal"]], lambda p: [p["G"]["beyond"]]),
        ("repair", lambda p: [d["any"] for d in p["R"]], lambda p: [d["formal"] for d in p["R"]], lambda p: [d["beyond"] for d in p["R"]]),
    ]:
        a = [sum(f_any(p)) / len(f_any(p)) for p in per]
        fo = [sum(f_formal(p)) / len(f_formal(p)) for p in per]
        be = [sum(f_beyond(p)) / len(f_beyond(p)) for p in per]
        arms[name] = {
            "flagged_any_defect": round(sum(a), 2), "flagged_formal": round(sum(fo), 2), "flagged_beyond_rule": round(sum(be), 2),
            "all256_any_defect": round(sum(a) + U_any, 2), "all256_any_defect_pct": round(100 * (sum(a) + U_any) / 256, 1),
            "all256_formal_pct": round(100 * (sum(fo) + U_formal) / 256, 1),
            "all256_beyond_rule_pct": round(100 * (sum(be) + U_beyond) / 256, 1)}
    out["arms"] = arms
    out["unflagged_unchanged"] = {"any": U_any, "formal": U_formal, "beyond_rule": U_beyond}

    # paired transitions from the single-output labels (flagged payloads; repair averaged over trials)
    def trans(get):
        res = {}
        for name in ("G_word", "repair"):
            fixed, new, fixed_f, new_f = [], [], [], []
            for p in per:
                after = [p["G"]] if name == "G_word" else p["R"]
                before = get(p)
                fixed.append(sum(before["any"] and not d["any"] for d in after) / len(after))
                new.append(sum((not before["any"]) and d["any"] for d in after) / len(after))
                fixed_f.append(sum(before["formal"] and not d["formal"] for d in after) / len(after))
                new_f.append(sum((not before["formal"]) and d["formal"] for d in after) / len(after))
            res[name] = {"defect_removed": round(sum(fixed), 2), "defect_added": round(sum(new), 2),
                         "formal_removed": round(sum(fixed_f), 2), "formal_added": round(sum(new_f), 2)}
        return res
    out["transitions_vs_raw_label"] = trans(lambda p: p["raw"])
    out["transitions_vs_retest_label"] = trans(lambda p: p["retest"])

    # paired audit (side by side)
    pa = {}
    for name in ("G_word", "repair"):
        rows = [[p["Gp"]] if name == "G_word" else p["Rp"] for p in per]
        d = {k: round(sum(avg(rows, lambda r, k=k: bool(r[k]))), 2) for k in PAIRED_KEYS}
        d["any_valid_feedback_lost"] = round(sum(avg(rows, lambda r: any(r[k] for k in PAIRED_KEYS[2:]))), 2)
        d["any_valid_feedback_lost_pct_of_flagged"] = round(100 * d["any_valid_feedback_lost"] / nF, 1)
        d["new_defect_pct_of_flagged"] = round(100 * d["new_defect_introduced"] / nF, 1)
        d["defect_resolved_pct_of_flagged"] = round(100 * d["defect_resolved"] / nF, 1)
        pa[name] = d
    # paired differences repair - G_word over flagged payloads, payload-clustered bootstrap
    clus = [p["cluster"] for p in per]
    diffs = {}
    for k in ["defect_resolved", "new_defect_introduced", "any_valid_feedback_lost"]:
        f = (lambda r, k=k: any(r[j] for j in PAIRED_KEYS[2:])) if k == "any_valid_feedback_lost" else (lambda r, k=k: bool(r[k]))
        dd = [sum(f(r) for r in p["Rp"]) / 3 - f(p["Gp"]) for p in per]
        diffs[k] = {"diff_pct_points": round(100 * sum(dd) / nF, 1), "ci95": boot_ci(dd, clus)}
    dd = [sum(d["any"] for d in p["R"]) / 3 - p["G"]["any"] for p in per]
    diffs["defect_left_single_audit"] = {"diff_pct_points": round(100 * sum(dd) / nF, 1), "ci95": boot_ci(dd, clus)}
    out["bootstrap"] = {"unit": "scripted utterance (E1) or probe (E2) behind each flagged payload",
                        "n_clusters": len(set(clus)), "replicates": 10000}
    out["paired_audit"] = pa
    out["paired_diff_repair_minus_G_word_on_flagged"] = diffs

    # what kind of valid feedback G_word loses, by the rule that fired
    by_rule = defaultdict(lambda: {"n": 0, "lost": 0})
    for p in per:
        for r in sorted(set(p["fired"])) or ["none"]:
            by_rule[r]["n"] += 1
            by_rule[r]["lost"] += any(p["Gp"][k] for k in PAIRED_KEYS[2:])
    out["G_word_feedback_lost_by_rule"] = dict(by_rule)
    out["G_word_flagged_unchanged_payloads"] = sum(1 for p in per if not p["fired"])
    # counts in trials (repair) and payloads (G_word), for the text
    out["defects_left_counts"] = {
        "G_word_payloads": sum(p["G"]["any"] for p in per),
        "repair_trials": sum(d["any"] for p in per for d in p["R"]), "repair_trials_n": 3 * nF,
        "repair_payloads_with_any": sum(any(d["any"] for d in p["R"]) for p in per)}
    kinds = defaultdict(int)
    for x, p in zip(flagged, per):
        for (t, _), d in zip(sorted(rep[x["uid"]]), p["R"]):
            if not d["any"]:
                continue
            lb = cache[f"single|repair{t}|{x['uid']}"]
            kind = ("fragment_" if x["cls"] == "C" else f"class{x['cls']}_") + (
                "bad_edit" if lb["unflagged_error_or_bad_edit"] or lb["formal_rubric_defect"] else "objective")
            kinds[kind + ("_turn_left" if x["text"] == "Turn left" else "")] += 1
    out["repair_defect_kinds_trials"] = dict(sorted(kinds.items()))
    out["new_defect_counts_single_audit"] = {
        "G_word_payloads": sum((not p["raw"]["any"]) and p["G"]["any"] for p in per),
        "repair_trials": sum((not p["raw"]["any"]) and d["any"] for p in per for d in p["R"])}
    out["paired_feedback_lost_counts"] = {
        "G_word_payloads": sum(any(p["Gp"][k] for k in PAIRED_KEYS[2:]) for p in per),
        "repair_trials": sum(any(r[k] for k in PAIRED_KEYS[2:]) for p in per for r in p["Rp"])}
    # conservative count (an upper bound): an output loses valid feedback if the side-by-side judgment says so, or if
    # it withdrew a credit or changed the correction of a payload that the Section 6.2 labels call defect-free
    cons_g = cons_r = clean = 0
    lost = lambda r: any(r[k] for k in PAIRED_KEYS[2:])
    for x, p in zip(flagged, per):
        rv = G.raw_view(x["raw"])
        is_clean = not p["raw"]["any"]
        clean += is_clean
        def changed(view):
            return is_clean and (bool(set(rv["quests"]) - set(view["quests"])) or rv["correction"] != view["correction"])
        cons_g += changed(G.guard(x["raw"], x["text"])[0]) or lost(p["Gp"])
        cons_r += sum(changed(G.raw_view(rr)) or lost(pr) for (_, rr), pr in zip(sorted(rep[x["uid"]]), p["Rp"]))
    out["conservative_feedback_lost"] = {"flagged_payloads_labelled_clean": clean, "G_word_payloads": cons_g,
                                         "G_word_pct": round(100 * cons_g / nF, 1), "repair_trials": cons_r,
                                         "repair_pct": round(100 * cons_r / (3 * nF), 1)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
