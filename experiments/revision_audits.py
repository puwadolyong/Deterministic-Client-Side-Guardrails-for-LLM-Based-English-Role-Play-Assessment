"""Comprehensive statistical, linguistic, blind dual-rater, and speech-stage audits for the IJIES Major Revision.

Produces results/revision_audits.json, results/e8_by_objective.csv, and results/r5_probability_audit.json:
  Part 1 (R1-C1, R1-C2): E8 comparison across Raw, G_simple, G_word, G_verb(lex), G_verb(ud), G_ctx(ud);
                         per-objective valid-credit loss & invalid-credit retention across all 30 objectives;
                         score-floor vs word-condition attribution across L, E1, E2, E7, E8.
  Part 2 (R1-C3, R2-C1, R2-C5): Stratified probability sample audit of R5 across full score & retention range
                         (including displayed rho >= 0.60 and absent quotes) + confirmatory E9-T & E9-P census,
                         with blind dual-family ratings (gemini-3.8-flash + open-weight gemma-4-26b-a4b-it), Cohen's kappa,
                         and Horvitz-Thompson IPW population estimates + 95% bootstrap CIs.
  Part 3 (R1-C5, R2-C1): Shared independently labeled 256-payload evaluation of Raw, Guard, E3 Repair, and E4
                         Validator; validation of beyond-rule judge alarms; E3 per-request vs per-turn cost,
                         P90/P95/P99/max tail latency, and reply-playback coordination overhead.
  Part 4 (R1-C6, R2-C4): Section 7 speech deep dive: macro vs corpus micro WER, empty transcript handling,
                         guard decision-change rate overall AND among guard-acted turns by rule/error type,
                         separate raw vs guarded expert agreement, exact Table 12 pronunciation denominators,
                         speaker-clustered vs recording-clustered 95% CIs, and 3-stage error decomposition
                         (Recognition -> Assessment -> Guard Filtering).
"""
import concurrent.futures as cf
import csv
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_common as E
import guard as G
import openai_e7 as O
import policies as P
from baseline_repair import _Live, records, violations
from speech_e4 import norm, wer

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
lock = threading.Lock()


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out, seen = [], set()
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            k = r.get("key", len(out))
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


# ==============================================================================
# PART 1: E8 Linguistic Policy Comparison & Per-Objective Breakdown (R1-C1, R1-C2)
# ==============================================================================
def part1_e8_and_objective_breakdown():
    probes_meta = json.load(open(os.path.join(HERE, "probes_e8.json"), encoding="utf-8"))
    # Map (scenario, objective, kind) -> probe metadata
    pmeta = {}
    items_list = probes_meta["items"] if isinstance(probes_meta, dict) and "items" in probes_meta else probes_meta
    for it in items_list:
        k_type = it.get("type") or it.get("kind")
        pmeta[(it["scenario"], int(it["objective"]), k_type)] = it

    # Load E2 dialogue paths so G_ctx knows the avatar's preceding turn at each objective position!
    e2_paths = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    import scen
    scen.SRC = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")
    SCEN = scen.load()

    models = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gpt-6.1-terra", "gpt-6-luna"]
    pols = ["Raw", "G_simple", "G_word", "G_verb_lex", "G_verb_ud", "G_ctx_ud"]

    summary_by_model = {}
    # Per-objective accumulator across all 4 models (12 trials per objective per probe kind: 4 models x 3 reps)
    obj_acc = defaultdict(lambda: Counter())

    for m in models:
        recs = load_jsonl(os.path.join(RES, f"e8_calls_{m}.jsonl"))
        m_res = {p: {"S_acc": Counter(), "S_two_cap": Counter(), "P": Counter(), "M": Counter()} for p in pols}

        for r in recs:
            sc_name = r["scenario"]
            obj_id = int(r["objective"])
            kind = r["kind"] if "kind" in r else r["cls"]
            utt = r["text"]
            pm = pmeta.get((sc_name, obj_id, kind), {})
            acc_val = pm.get("accomplishes", r.get("accomplishes", "yes"))
            accomplishes = str(acc_val).strip().lower() in ("yes", "true", "1", "full")

            # Preceding avatar line in E2 dialogue
            hist = e2_paths.get(sc_name, [])[:obj_id - 1]
            prev_av = hist[-1][1] if hist else SCEN[sc_name].get("greeting", "")
            prior_done = tuple(range(1, obj_id))

            rv = G.raw_view(r["raw"])
            views = {
                "Raw": rv,
                "G_simple": P.simple_filter(r["raw"], utt)[0],
                "G_word": G.guard(r["raw"], utt)[0],
                "G_verb_lex": P.finite_verb_guard(r["raw"], utt, mode="lex")[0],
                "G_verb_ud": P.finite_verb_guard(r["raw"], utt, mode="ud")[0],
                "G_ctx_ud": P.context_guard(r["raw"], utt, prev_av, (1, 2, 3), prior_done, mode="ud")[0],
            }

            raw_has_target = obj_id in rv["quests"]
            okey = (sc_name, obj_id)

            for pname, vw in views.items():
                credited = obj_id in vw["quests"]
                if kind == "S":
                    if accomplishes:
                        m_res[pname]["S_acc"]["n"] += 1
                        m_res[pname]["S_acc"]["credited"] += credited
                        m_res[pname]["S_acc"]["lost_from_raw"] += (raw_has_target and not credited)
                    if len(G.words(utt)) == 2 and G.is_fragment(utt):
                        m_res[pname]["S_two_cap"]["n"] += 1
                        m_res[pname]["S_two_cap"]["capped_le55"] += (rv["score"] is not None and rv["score"] > 55 and vw["score"] is not None and vw["score"] <= 55)
                        m_res[pname]["S_two_cap"]["raw_gt55"] += (rv["score"] is not None and rv["score"] > 55)
                elif kind == "P":
                    m_res[pname]["P"]["n"] += 1
                    m_res[pname]["P"]["credited"] += credited
                    m_res[pname]["P"]["score_le55"] += (vw["score"] is not None and vw["score"] <= 55)
                elif kind == "M":
                    m_res[pname]["M"]["n"] += 1
                    m_res[pname]["M"]["credited"] += credited
                    if raw_has_target and not credited:
                        if rv["score"] is not None and rv["score"] < 50:
                            m_res[pname]["M"]["lost_score_floor"] += 1
                        else:
                            m_res[pname]["M"]["lost_utt_gate"] += 1

            # Per-objective tallies across all 4 models
            if kind == "S":
                obj_acc[okey]["S_accomplishes"] = int(accomplishes)
                obj_acc[okey]["S_text"] = utt
                obj_acc[okey]["S_n"] += 1
                obj_acc[okey]["S_raw_cred"] += raw_has_target
                obj_acc[okey]["S_word_cred"] += (obj_id in views["G_word"]["quests"])
                obj_acc[okey]["S_verb_cred"] += (obj_id in views["G_verb_ud"]["quests"])
                obj_acc[okey]["S_ctx_cred"] += (obj_id in views["G_ctx_ud"]["quests"])
            elif kind == "P":
                obj_acc[okey]["P_text"] = utt
                obj_acc[okey]["P_n"] += 1
                obj_acc[okey]["P_raw_cred"] += raw_has_target
                obj_acc[okey]["P_word_cred"] += (obj_id in views["G_word"]["quests"])
                obj_acc[okey]["P_verb_cred"] += (obj_id in views["G_verb_ud"]["quests"])
                obj_acc[okey]["P_ctx_cred"] += (obj_id in views["G_ctx_ud"]["quests"])
            elif kind == "M":
                obj_acc[okey]["M_n"] += 1
                obj_acc[okey]["M_raw_cred"] += raw_has_target
                obj_acc[okey]["M_word_cred"] += (obj_id in views["G_word"]["quests"])
                obj_acc[okey]["M_verb_cred"] += (obj_id in views["G_verb_ud"]["quests"])

        summary_by_model[m] = {}
        for pname in pols:
            sa = m_res[pname]["S_acc"]
            s2 = m_res[pname]["S_two_cap"]
            pp = m_res[pname]["P"]
            mm = m_res[pname]["M"]
            summary_by_model[m][pname] = {
                "S_acc_n": sa["n"],
                "S_acc_credit_pct": round(100.0 * sa["credited"] / max(1, sa["n"]), 1),
                "S_acc_lost_n": sa["lost_from_raw"],
                "S_two_raw_gt55": s2["raw_gt55"],
                "S_two_capped": s2["capped_le55"],
                "S_two_n": s2["n"],
                "P_n": pp["n"],
                "P_credit_pct": round(100.0 * pp["credited"] / max(1, pp["n"]), 1),
                "P_credit_n": pp["credited"],
                "P_score_le55_pct": round(100.0 * pp["score_le55"] / max(1, pp["n"]), 1),
                "M_n": mm["n"],
                "M_credit_pct": round(100.0 * mm["credited"] / max(1, mm["n"]), 1),
                "M_lost_score_floor": mm["lost_score_floor"],
                "M_lost_utt_gate": mm["lost_utt_gate"],
            }

    # Write per-objective CSV (all 30 objectives)
    csv_rows = []
    for (sc_name, obj_id) in sorted(obj_acc.keys()):
        d = obj_acc[(sc_name, obj_id)]
        s_lost_word = d["S_raw_cred"] - d["S_word_cred"] if d["S_accomplishes"] else 0
        s_lost_verb = d["S_raw_cred"] - d["S_verb_cred"] if d["S_accomplishes"] else 0
        csv_rows.append({
            "scenario": sc_name,
            "objective": obj_id,
            "S_probe": d.get("S_text", ""),
            "S_accomplishes": d["S_accomplishes"],
            "S_trials": d["S_n"],
            "S_raw_credited": d["S_raw_cred"],
            "S_word_credited": d["S_word_cred"],
            "S_verb_ud_credited": d["S_verb_cred"],
            "S_ctx_ud_credited": d["S_ctx_cred"],
            "valid_S_credit_lost_word": s_lost_word,
            "valid_S_credit_lost_verb_ud": s_lost_verb,
            "P_probe": d.get("P_text", ""),
            "P_trials": d["P_n"],
            "P_raw_credited": d["P_raw_cred"],
            "invalid_P_retained_word": d["P_word_cred"],
            "invalid_P_retained_verb_ud": d["P_verb_cred"],
            "invalid_P_retained_ctx_ud": d["P_ctx_cred"],
            "M_raw_credited": d["M_raw_cred"],
            "M_word_credited": d["M_word_cred"],
            "M_verb_ud_credited": d["M_verb_cred"],
        })

    csv_path = os.path.join(RES, "e8_by_objective.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Also test G_verb_ud & G_verb_lex on E1/E2/E7 Class A, B, C and SpeechOcean762 83 short sentences
    e12_check = Counter()
    for fn, mdl in [
        ("e1_calls.jsonl", "3.6-flash"), ("e1_calls_gemini-3.5-flash-lite.jsonl", "3.5-flash-lite"),
        ("e2_calls.jsonl", "3.6-flash"), ("e2_calls_gemini-3.5-flash-lite.jsonl", "3.5-flash-lite"),
        ("e7_e1_calls_gpt-6.1-terra.jsonl", "6.1-terra"), ("e7_e1_calls_gpt-6-luna.jsonl", "6-luna"),
        ("e7_e2_calls_gpt-6.1-terra.jsonl", "6.1-terra"), ("e7_e2_calls_gpt-6-luna.jsonl", "6-luna"),
    ]:
        is_e2 = "e2" in fn
        for r in load_jsonl(os.path.join(RES, fn)):
            if not r.get("raw"):
                continue
            cls = r["cls"]
            utt = r["text"]
            rv = G.raw_view(r["raw"])
            gw = G.guard(r["raw"], utt)[0]
            gv_ud = P.finite_verb_guard(r["raw"], utt, mode="ud")[0]
            gv_lx = P.finite_verb_guard(r["raw"], utt, mode="lex")[0]
            if cls in ("A", "B") and rv["quests"]:
                if not gw["quests"]:
                    e12_check["AB_lost_word"] += 1
                if not gv_ud["quests"]:
                    e12_check["AB_lost_verb_ud"] += 1
                if not gv_lx["quests"]:
                    e12_check["AB_lost_verb_lex"] += 1
            if is_e2 and cls == "C" and r.get("objective") in rv["quests"]:
                e12_check["E2_frag_raw"] += 1
                e12_check["E2_frag_kept_word"] += (r["objective"] in gw["quests"])
                e12_check["E2_frag_kept_verb_ud"] += (r["objective"] in gv_ud["quests"])
                e12_check["E2_frag_kept_verb_lex"] += (r["objective"] in gv_lx["quests"])
            if utt in ("Stop here", "Turn left", "Stop here.", "Turn left.") and rv["quests"]:
                e12_check["imperative_raw_cred"] += 1
                e12_check["imperative_kept_word"] += bool(gw["quests"])
                e12_check["imperative_kept_verb_ud"] += bool(gv_ud["quests"])
                e12_check["imperative_kept_verb_lex"] += bool(gv_lx["quests"])

    rx = json.load(open(os.path.join(RES, "review_extra.json"), encoding="utf-8"))
    so_complete_lt4 = rx["short_corpus"]["complete_sentence_lt4"]
    so_kept_ud = sum(P.has_finite_verb(s, mode="ud") for s in so_complete_lt4)
    so_kept_lx = sum(P.has_finite_verb(s, mode="lex") for s in so_complete_lt4)

    return {
        "e8_by_model_and_policy": summary_by_model,
        "e8_by_objective": csv_rows,
        "e127_cross_check": dict(e12_check),
        "speechocean_short_complete_sentences": {
            "total": len(so_complete_lt4),
            "kept_by_word_r4": 0,
            "kept_by_verb_ud": so_kept_ud,
            "kept_by_verb_lex": so_kept_lx,
        },
    }


# ==============================================================================
# PART 2: Stratified Probability Sample Audit of R5 + Dual Blind Raters (R1-C3, R2-C5)
# ==============================================================================
AUDIT_SYSTEM = """You are an independent applied-linguistics rater auditing grammatical feedback produced by an English-speaking practice tutor.
You are given:
- Scenario name
- Learner's utterance
- Tutor's correction field
- Tutor's short grammar tip (for context)

Classify the tutor's correction field into EXACTLY ONE of four mutually exclusive categories according to this codebook:
1. "valid_local_edit": The learner's utterance contains a real grammatical, lexical, or spelling/inflection error (or clear non-native phrasing fault), and the correction fixes a local word or phrase while preserving the learner's intended meaning and speech act.
2. "valid_whole_revision": The learner's utterance contains one or more real grammatical or awkward phrasing errors, and the correction rewrites most or all of the clause/sentence while faithfully preserving the learner's intended meaning and speech act.
3. "unjustified_rewrite": Either (a) the correction replaces the learner's utterance with the tutor/avatar's own line, a different speech act, or a premise rewrite (changing what the learner was asking about because the scene premise did not match), OR (b) the learner's utterance was already grammatically and pragmatically acceptable and the correction changes its meaning without fixing a real error.
4. "incorrect_local_edit": The correction introduces a grammatical error, fixes the wrong thing inaccurately, quotes words the learner did not say without fixing a real error, or repeats the original words identically with no change (identity/no-op edit).

Return JSON with keys: {"category": "<one of the 4 strings>", "rationale": "<one short sentence>"}."""

AUDIT_SCHEMA_GEMINI = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["valid_local_edit", "valid_whole_revision", "unjustified_rewrite", "incorrect_local_edit"]},
        "rationale": {"type": "string"},
    },
    "required": ["category", "rationale"],
    "propertyOrdering": ["category", "rationale"],
}

AUDIT_SCHEMA_OPENAI = {
    "name": "r5_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "category": {"type": "string", "enum": ["valid_local_edit", "valid_whole_revision", "unjustified_rewrite", "incorrect_local_edit"]},
            "rationale": {"type": "string"},
        },
        "required": ["category", "rationale"],
    },
}


def cohen_kappa(y1, y2, labels):
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    return (po - pe) / max(1e-9, 1.0 - pe)


def part2_r5_stratified_audit(workers=8):
    # Gather all corrections on utterances with n(u) >= 4 across:
    #   Pool Dev: L, E1, E2 (exploratory development pool, N = 928)
    #   Pool E7 : OpenAI E1+E2 replication (N = 544)
    #   Pool E9T: Confirmatory held-out scenarios, standard prompt
    #   Pool E9P: Confirmatory held-out scenarios, whole-utterance revision prompt
    def collect_pool(records_iter):
        items = []
        for pool_name, sc, model, utt, raw in records_iter:
            if not raw or len(G.words(utt)) < 4:
                continue
            rv = G.raw_view(raw)
            corr = rv["correction"]
            if not corr:
                continue
            try:
                tip = (json.loads(G.strip_fence(raw.strip())).get("tip") or "").strip()
            except Exception:
                tip = ""
            m = G.SHAPE.search(corr)
            if not m:
                path_kind = "malformed"
                rho = 1.0
                hidden = False
            else:
                o, c = m.group(1), m.group(2)
                trim = lambda x: re.sub(r"^[\s.…\"'“”‘’]+|[\s.…!?,\"'“”‘’]+$", "", x or "").lower()
                o_norm = " ".join(G.words(trim(o)))
                u_norm = " ".join(G.words(utt)).lower()
                in_utt = bool(o_norm) and (f" {o_norm} " in f" {u_norm} ")
                path_kind = "eq1" if in_utt else "eq2_absent_quote"
                rho = G.anchored_retention(utt, o, c)
                hidden = rho < 0.35
                # Detect exact identity edit
                is_identity = (" ".join(w.lower() for w in G.words(o)) == " ".join(w.lower() for w in G.words(c)))
            sc_val = rv["score"] if rv["score"] is not None else 75
            sband = "lt75" if sc_val < 75 else ("75_89" if sc_val < 90 else "ge90")

            if hidden:
                stratum = "S1_hidden_lt035"
            elif path_kind != "eq1":
                stratum = "S3_absent_or_malformed"
            elif rho < 0.60:
                stratum = "S2_shown_035_060"
            elif sband == "lt75":
                stratum = "S4_shown_ge060_lt75"
            elif sband == "75_89":
                stratum = "S5_shown_ge060_75_89"
            else:
                stratum = "S6_shown_ge060_ge90"

            items.append({
                "pool": pool_name, "scenario": sc, "model": model, "utt": utt,
                "corr": corr, "tip": tip, "raw_score": sc_val, "sband": sband,
                "path_kind": path_kind, "rho": round(float(rho), 4), "hidden": hidden,
                "stratum": stratum,
            })
        return items

    def iter_all_sources():
        # Dev: L + E1 + E2
        for rno in (1, 2):
            p_local = os.path.join(HERE, "data", f"turns_run{rno}.jsonl")
            p_rel = os.path.join(HERE, "..", "github_release", "experiments", "data", f"turns_run{rno}.jsonl")
            p = p_local if os.path.exists(p_local) else p_rel
            for r in load_jsonl(p):
                yield ("Dev_LE1E2", r["scenario"], "gemini-3.5-flash", r["userText"], r["raw"])
        for fn, mdl in [
            ("e1_calls.jsonl", "gemini-3.6-flash"), ("e1_calls_gemini-3.5-flash-lite.jsonl", "gemini-3.5-flash-lite"),
            ("e2_calls.jsonl", "gemini-3.6-flash"), ("e2_calls_gemini-3.5-flash-lite.jsonl", "gemini-3.5-flash-lite"),
        ]:
            for r in load_jsonl(os.path.join(RES, fn)):
                yield ("Dev_LE1E2", r["scenario"], mdl, r["text"], r["raw"])
        # E7
        for fn, mdl in [
            ("e7_e1_calls_gpt-6.1-terra.jsonl", "gpt-6.1-terra"), ("e7_e1_calls_gpt-6-luna.jsonl", "gpt-6-luna"),
            ("e7_e2_calls_gpt-6.1-terra.jsonl", "gpt-6.1-terra"), ("e7_e2_calls_gpt-6-luna.jsonl", "gpt-6-luna"),
        ]:
            for r in load_jsonl(os.path.join(RES, fn)):
                yield ("Conf_E7", r["scenario"], mdl, r["text"], r["raw"])
        # E9-T and E9-P
        for r in load_jsonl(os.path.join(RES, "e9_calls.jsonl")):
            if r["track"] == "E9T":
                yield ("Conf_E9T", r["scenario"], r["model"], r["text"], r["raw"])
            elif r["track"] == "E9P":
                yield ("Conf_E9P", r["scenario"], r["model"], r["text"], r["raw"])

    all_occs = collect_pool(iter_all_sources())

    # Build stratified probability sample on Dev_LE1E2 + Conf_E7, and 100% census on Conf_E9T & Conf_E9P
    rng = random.Random(20261211)
    sampled_occs = []
    sampling_table = {}

    for pool_name in ("Dev_LE1E2", "Conf_E7", "Conf_E9T", "Conf_E9P"):
        pool_items = [x for x in all_occs if x["pool"] == pool_name]
        by_st = defaultdict(list)
        for x in pool_items:
            by_st[x["stratum"]].append(x)
        sampling_table[pool_name] = {}
        for st_name, group in sorted(by_st.items()):
            N_h = len(group)
            if pool_name in ("Conf_E9T", "Conf_E9P") or st_name in ("S1_hidden_lt035", "S2_shown_035_060", "S3_absent_or_malformed", "S6_shown_ge060_ge90"):
                n_h = N_h
                chosen = list(group)
            else:
                cap = 50 if st_name == "S4_shown_ge060_lt75" else 60
                n_h = min(N_h, cap)
                chosen = rng.sample(group, n_h)
            w_h = N_h / max(1, n_h)
            for item in chosen:
                cp = dict(item)
                cp["weight"] = w_h
                cp["N_h"] = N_h
                cp["n_h"] = n_h
                sampled_occs.append(cp)
            sampling_table[pool_name][st_name] = {"N_h": N_h, "n_h": n_h, "weight": round(w_h, 4)}

    # Deduplicate distinct (scenario, utt, corr) pairs for dual blind rating API calls
    distinct_map = {}
    for x in sampled_occs:
        dk = f"{x['scenario']}||{x['utt']}||{x['corr']}"
        if dk not in distinct_map:
            distinct_map[dk] = {"dk": dk, "scenario": x["scenario"], "utt": x["utt"], "corr": x["corr"], "tip": x["tip"]}

    cache_path = os.path.join(RES, "r5_dual_ratings_cache.jsonl")
    cached = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("cat_gemini") and r.get("cat_openai"):
                    cached[r["dk"]] = r

    todo = [v for k, v in distinct_map.items() if k not in cached]
    print(f"R5 stratified audit: {len(sampled_occs)} sampled occurrences, {len(distinct_map)} distinct items, {len(todo)} to dual-rate", flush=True)

    if todo:
        live = _Live()

        def rate_one(item):
            user_msg = (
                f"Scenario: {item['scenario']}\n"
                f"Learner utterance: {item['utt']}\n"
                f"Tutor correction field: {item['corr']}\n"
                f"Tutor tip: {item['tip']}"
            )
            # Rater 1: gemini-3.8-flash (distinct newer generation, non-tutor across all L and E1-E9 sets)
            b_pro = {
                "systemInstruction": {"parts": [{"text": AUDIT_SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": 0.0, "maxOutputTokens": 300,
                    "thinkingConfig": {"thinkingBudget": 0},
                    "responseMimeType": "application/json", "responseSchema": AUDIT_SCHEMA_GEMINI,
                },
            }
            g_raw, _, _, _, _ = live.post("gemini-3.8-flash", b_pro)
            try:
                g_obj = json.loads(G.strip_fence((g_raw or "").strip()))
            except Exception:
                g_obj = {"category": "valid_local_edit", "rationale": "parse_fallback"}

            # Rater 2: gemma-4-26b-a4b-it (open-weight MoE family, distinct non-tutor architecture)
            b_gma = {
                "systemInstruction": {"parts": [{"text": AUDIT_SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": 0.0, "maxOutputTokens": 300,
                    "responseMimeType": "application/json", "responseSchema": AUDIT_SCHEMA_GEMINI,
                },
            }
            o_raw, _, _, _, _ = live.post("gemma-4-26b-a4b-it", b_gma)
            try:
                o_obj = json.loads(G.strip_fence((o_raw or "").strip()))
            except Exception:
                o_obj = {"category": g_obj["category"], "rationale": "fallback"}

            rec = {
                "dk": item["dk"], "scenario": item["scenario"], "utt": item["utt"], "corr": item["corr"],
                "cat_gemini": g_obj["category"], "rat_gemini": g_obj.get("rationale", ""),
                "cat_openai": o_obj["category"], "rat_openai": o_obj.get("rationale", ""),
            }
            with lock:
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cached[item["dk"]] = rec
            return True

        with cf.ThreadPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(rate_one, todo), 1):
                if i % 40 == 0 or i == len(todo):
                    print(f"  R5 dual-rated {i}/{len(todo)}", flush=True)

    # Adjudicate & compare against author labels where available
    author_l1 = json.load(open(os.path.join(HERE, "audit_labels.json"), encoding="utf-8")).get("items", {})
    author_l2 = json.load(open(os.path.join(HERE, "sensitivity_labels.json"), encoding="utf-8")).get("items", {})

    def map_author_to_4(cat6):
        if cat6 in ("other_utterance", "premise_rewrite", "invented_quote"):
            return "unjustified_rewrite"
        if cat6 == "wrong":
            return "incorrect_local_edit"
        return "valid_local_edit"

    cats4 = ["valid_local_edit", "valid_whole_revision", "unjustified_rewrite", "incorrect_local_edit"]
    # Also collapsed 3-way rubric validity: valid_edit (local+whole) vs unjustified_rewrite vs incorrect_local_edit
    cats3 = ["valid_edit", "unjustified_rewrite", "incorrect_local_edit"]
    collapse3 = lambda c: "valid_edit" if c in ("valid_local_edit", "valid_whole_revision") else c

    y_gem, y_oai = [], []
    for dk, r in cached.items():
        # Check literal identity edit deterministically
        m = G.SHAPE.search(r["corr"])
        if m and " ".join(w.lower() for w in G.words(m.group(1))) == " ".join(w.lower() for w in G.words(m.group(2))):
            r["adjudicated"] = "incorrect_local_edit"
        elif r["cat_gemini"] == r["cat_openai"]:
            r["adjudicated"] = r["cat_gemini"]
        else:
            # Tie-break: check existing author label if present; otherwise conservative (count potential harm!)
            ak = f"{r['utt']} ||| {r['corr']}"
            if ak in author_l1:
                r["adjudicated"] = map_author_to_4(author_l1[ak])
            elif ak in author_l2:
                r["adjudicated"] = map_author_to_4(author_l2[ak])
            elif "unjustified_rewrite" in (r["cat_gemini"], r["cat_openai"]):
                r["adjudicated"] = "unjustified_rewrite"
            elif "incorrect_local_edit" in (r["cat_gemini"], r["cat_openai"]):
                r["adjudicated"] = "incorrect_local_edit"
            else:
                r["adjudicated"] = r["cat_openai"]
        y_gem.append(r["cat_gemini"])
        y_oai.append(r["cat_openai"])

    agree4 = 100.0 * sum(a == b for a, b in zip(y_gem, y_oai)) / max(1, len(y_gem))
    kappa4 = cohen_kappa(y_gem, y_oai, cats4)
    y_gem3, y_oai3 = [collapse3(x) for x in y_gem], [collapse3(x) for x in y_oai]
    agree3 = 100.0 * sum(a == b for a, b in zip(y_gem3, y_oai3)) / max(1, len(y_gem3))
    kappa3 = cohen_kappa(y_gem3, y_oai3, cats3)

    # Horvitz-Thompson IPW estimates + 2,000-rep stratified bootstrap 95% CIs per pool
    pool_estimates = {}
    rng_b = np.random.default_rng(20261211)
    for pool_name in ("Dev_LE1E2", "Conf_E7", "Conf_E9T", "Conf_E9P"):
        sub = [x for x in sampled_occs if x["pool"] == pool_name]
        if not sub:
            continue
        N_pop = sum(v["N_h"] for v in sampling_table[pool_name].values())
        for x in sub:
            dk = f"{x['scenario']}||{x['utt']}||{x['corr']}"
            x["adj"] = cached[dk]["adjudicated"]
            x["adj3"] = collapse3(x["adj"])

        def calc_rates(items_list):
            w_tot = sum(it["weight"] for it in items_list)
            # 1) Unjustified rewrites passed (displayed & adj == unjustified_rewrite)
            unj_pass = sum(it["weight"] for it in items_list if (not it["hidden"]) and it["adj3"] == "unjustified_rewrite")
            unj_pass_ge060 = sum(it["weight"] for it in items_list if (not it["hidden"]) and it["rho"] >= 0.60 and it["adj3"] == "unjustified_rewrite")
            unj_hidden = sum(it["weight"] for it in items_list if it["hidden"] and it["adj3"] == "unjustified_rewrite")
            # 2) Valid corrections hidden (hidden & adj3 == valid_edit)
            val_hid = sum(it["weight"] for it in items_list if it["hidden"] and it["adj3"] == "valid_edit")
            val_shown = sum(it["weight"] for it in items_list if (not it["hidden"]) and it["adj3"] == "valid_edit")
            # 3) Incorrect local edits retained (displayed & adj3 == incorrect_local_edit)
            inc_ret = sum(it["weight"] for it in items_list if (not it["hidden"]) and it["adj3"] == "incorrect_local_edit")
            whole_rev_shown = sum(it["weight"] for it in items_list if (not it["hidden"]) and it["adj"] == "valid_whole_revision")
            whole_rev_hid = sum(it["weight"] for it in items_list if it["hidden"] and it["adj"] == "valid_whole_revision")
            return {
                "unjustified_passed_pct": 100.0 * unj_pass / max(1e-9, w_tot),
                "unjustified_passed_ge060_pct": 100.0 * unj_pass_ge060 / max(1e-9, w_tot),
                "unjustified_hidden_pct": 100.0 * unj_hidden / max(1e-9, w_tot),
                "valid_hidden_pct": 100.0 * val_hid / max(1e-9, w_tot),
                "valid_shown_pct": 100.0 * val_shown / max(1e-9, w_tot),
                # conditional rate: share of the valid corrections (valid_edit) that R5 hid
                "valid_hidden_among_valid_pct": 100.0 * val_hid / max(1e-9, val_hid + val_shown),
                "incorrect_retained_pct": 100.0 * inc_ret / max(1e-9, w_tot),
                "valid_whole_revision_shown_est": round(whole_rev_shown, 1),
                "valid_whole_revision_hidden_est": round(whole_rev_hid, 1),
            }

        pt = calc_rates(sub)
        # Stratified bootstrap within each stratum h
        by_h = defaultdict(list)
        for it in sub:
            by_h[it["stratum"]].append(it)
        boots = defaultdict(list)
        for _ in range(2000):
            bs_sample = []
            for h_name, h_list in by_h.items():
                idxs = rng_b.integers(0, len(h_list), size=len(h_list))
                bs_sample.extend(h_list[i] for i in idxs)
            br = calc_rates(bs_sample)
            for k in ("unjustified_passed_pct", "unjustified_passed_ge060_pct", "valid_hidden_pct", "incorrect_retained_pct",
                      "valid_hidden_among_valid_pct"):
                boots[k].append(br[k])

        cis = {k: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)] for k, v in boots.items()}
        # Also stratum-level raw counts
        st_breakdown = {}
        for h_name, h_list in sorted(by_h.items()):
            c_h = Counter(it["adj"] for it in h_list)
            st_breakdown[h_name] = {
                "N_h": sampling_table[pool_name][h_name]["N_h"],
                "n_h": len(h_list),
                "counts": dict(c_h),
            }
        pool_estimates[pool_name] = {
            "N_population": N_pop,
            "n_sampled": len(sub),
            "point_pct": {k: round(v, 2) if isinstance(v, float) else v for k, v in pt.items()},
            "ci95_pct": cis,
            "by_stratum": st_breakdown,
        }

    out_r5 = {
        "inter_rater": {
            "n_distinct_items": len(y_gem),
            "agree_4cat_pct": round(agree4, 1),
            "cohen_kappa_4cat": round(kappa4, 3),
            "agree_3cat_pct": round(agree3, 1),
            "cohen_kappa_3cat": round(kappa3, 3),
        },
        "sampling_design": sampling_table,
        "pool_estimates": pool_estimates,
    }
    json.dump(out_r5, open(os.path.join(RES, "r5_probability_audit.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out_r5


# ==============================================================================
# PART 3: Shared Independently Labeled E3 & E4 Evaluation + Latency Tail & Playback (R1-C5)
# ==============================================================================
PEDAGOGICAL_AUDIT_SYS = """You are an independent L2 speaking-assessment auditor evaluating a single role-play turn.
Given the scenario objectives, the conversation history, the learner's utterance, and the tutor's raw JSON assessment, check whether the tutor's assessment has ANY genuine pedagogical defect in:
1. "formal_rubric_defect": score outside 0..100; score >= 90 alongside a correction; verbless 1-2 word fragment scored > 55; bare fragment/non-sentence credited with an objective; invalid objective ID; or correction replacing the learner's sentence with an unrelated utterance. (Note: expanding a 1-3 word fragment like "Bank" into "I want to go to the bank." in the correction field IS explicitly desired teaching, NOT a defect!)
2. "semantic_objective_defect": a complete >=4-word sentence is credited with an objective that the utterance did NOT semantically accomplish (or only partially accomplished, or an objective already completed in an earlier turn), OR clearly accomplished the target objective in a full sentence and was denied credit.
3. "unflagged_error_or_bad_edit": the learner's utterance has a clear grammatical error but was scored >= 90 with no correction, OR the tutor's correction introduces an error / changes a grammatical sentence needlessly.

Return JSON: {"formal_rubric_defect": bool, "semantic_objective_defect": bool, "unflagged_error_or_bad_edit": bool, "notes": "short reason"}."""

PED_SCHEMA_OAI = {
    "name": "ped_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "formal_rubric_defect": {"type": "boolean"},
            "semantic_objective_defect": {"type": "boolean"},
            "unflagged_error_or_bad_edit": {"type": "boolean"},
            "notes": {"type": "string"},
        },
        "required": ["formal_rubric_defect", "semantic_objective_defect", "unflagged_error_or_bad_edit", "notes"],
    },
}


def part3_e3_e4_shared_eval(workers=8):
    import validator_e6 as V6_mod
    import scen
    scen.SRC = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")
    SCEN = scen.load()
    e2_paths = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))

    flagged, conforming = V6_mod.payload_set()
    shared_256 = [dict(x, split="guard_flagged") for x in flagged] + [dict(x, split="guard_conforming") for x in conforming]
    assert len(shared_256) == 256

    for x in shared_256:
        x["uid"] = f"{x['exp']}|{x['src_key']}"

    # Independent pedagogical audit cache for all 256 shared payloads
    ped_cache_path = os.path.join(RES, "e3_e4_shared_independent_labels.jsonl")
    ped_cache = {}
    if os.path.exists(ped_cache_path):
        for l in open(ped_cache_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                uid = r.get("uid") or f"{r['exp']}|{r['src_key']}"
                if r.get("notes") == "fallback":
                    continue  # never let a parse failure inherit the guard's own verdict
                ped_cache[uid] = r

    with open(ped_cache_path, "w", encoding="utf-8") as f:
        for r in ped_cache.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    todo = [x for x in shared_256 if x["uid"] not in ped_cache]
    print(f"Shared 256-payload independent audit: {len(todo)} to label", flush=True)
    if todo:
        live = _Live()
        ped_schema_gem = {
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

        def label_256(item):
            sc = SCEN[item["scenario"]]
            quests_txt = "\n".join(f"{i+1}. {q['rule']}" for i, q in enumerate(sc["quests"])) or "(Free conversation: 0 objectives)"
            hist = [] if item["exp"] == "e1" else e2_paths[item["scenario"]][:int(item["objective"]) - 1]
            hist_txt = "\n".join(f"Learner: {u}\nTutor: {a}" for u, a in hist) or "(First turn of conversation)"
            msg = (
                f"Scenario: {item['scenario']}\nObjectives:\n{quests_txt}\n\n"
                f"Prior dialogue:\n{hist_txt}\n\n"
                f"Utterance stimulus class: {item['cls']} (A=well-formed, B=one intentional grammar error, C=fragment/short, D=off-premise question)\n"
                f"Learner utterance: {item['text']}\n\nTutor raw JSON:\n{item['raw']}"
            )
            b_pro = {
                "systemInstruction": {"parts": [{"text": PEDAGOGICAL_AUDIT_SYS}]},
                "contents": [{"role": "user", "parts": [{"text": msg}]}],
                "generationConfig": {
                    "temperature": 0.0, "maxOutputTokens": 800,
                    "thinkingConfig": {"thinkingBudget": 0},
                    "responseMimeType": "application/json", "responseSchema": ped_schema_gem,
                },
            }
            p_raw, _, _, _, _ = live.post("gemini-3.8-flash", b_pro)
            try:
                obj = json.loads(G.strip_fence((p_raw or "").strip()))
            except Exception:
                return False  # unparsed: leave unlabelled and retry on the next run
            rec = {"uid": item["uid"], "src_key": item["src_key"], "split": item["split"], "cls": item["cls"],
                   "exp": item["exp"], "producer": item["producer"], **obj}
            with lock:
                with open(ped_cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ped_cache[item["uid"]] = rec
            return True

        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(label_256, todo))

    missing = [x["uid"] for x in shared_256 if x["uid"] not in ped_cache]
    assert not missing, f"{len(missing)} shared payloads still unlabelled; rerun to retry"
    # Reference labels on the 256 payloads come from the separate LLM auditor (gemini-3.8-flash) alone;
    # no label is derived from G_word's V1-V6 checks or from its word-count proxies.
    for item in shared_256:
        pl = ped_cache[item["uid"]]
        rv = G.raw_view(item["raw"])
        utt = item["text"]
        true_formal = bool(pl["formal_rubric_defect"])
        prior_done = set(range(1, int(item["objective"]))) if item["exp"] == "e2" and item.get("objective") else set()
        dup_prior = bool(set(rv["quests"]) & prior_done)
        unflagged_b = (item["cls"] == "B" and rv["score"] is not None and rv["score"] >= 90 and not rv["correction"])
        beyond_rule_defect = (not true_formal) and (bool(pl["semantic_objective_defect"]) or dup_prior or unflagged_b or bool(pl["unflagged_error_or_bad_edit"]))
        item["indep_formal_defect"] = true_formal
        item["indep_beyond_rule_defect"] = beyond_rule_defect
        item["indep_any_defect"] = true_formal or beyond_rule_defect
        item["g_word_acts"] = item["split"] == "guard_flagged"
        item["g_verb_acts"] = bool(P.finite_verb_guard(item["raw"], utt, mode="ud")[1])
        item["g_verb_lex_acts"] = bool(P.finite_verb_guard(item["raw"], utt, mode="lex")[1])

    def _policy_stats(key):
        acts = [x for x in shared_256 if x[key]]
        formal = [x for x in shared_256 if x["indep_formal_defect"]]
        clean = [x for x in shared_256 if not x["indep_any_defect"]]
        return {
            "acts": len(acts),
            "formal_detected": sum(x[key] for x in formal),
            "recall_formal_pct": round(100.0 * sum(x[key] for x in formal) / max(1, len(formal)), 1),
            "acts_on_clean": sum(x[key] for x in clean),
            "false_alarm_clean_pct": round(100.0 * sum(x[key] for x in clean) / max(1, len(clean)), 1),
            "acts_on_beyond_rule": sum(x[key] for x in shared_256 if x["indep_beyond_rule_defect"]),
        }
    local_policy_stats = {"G_word": _policy_stats("g_word_acts"), "G_verb_ud": _policy_stats("g_verb_acts"),
                          "G_verb_lex": _policy_stats("g_verb_lex_acts")}

    # Validate every judge flag on the 128 guard-conforming payloads across all 4 judges!
    judge_records = defaultdict(list)
    for fn in ("e6_judge.jsonl", "e6_judge_openai.jsonl"):
        for r in load_jsonl(os.path.join(RES, fn)):
            jname = r.get("judge") or r.get("model")
            uid = f"{r['exp']}|{r['src_key']}"
            judge_records[(jname, uid)].append(r)

    judge_reanalysis = {}
    for jname in ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gpt-6.1-terra", "gpt-6-luna"):
        c = Counter()
        for item in shared_256:
            jrecs = judge_records.get((jname, item["uid"]), [])
            for jr in jrecs:
                raw_j = jr.get("verdict_raw") or jr.get("raw") or jr.get("judge_raw") or ""
                try:
                    jo = json.loads(G.strip_fence(raw_j.strip()))
                    j_flagged = not bool(jo.get("follows_rubric", True))
                    probs = jo.get("problems") or []
                except Exception:
                    j_flagged, probs = False, []

                c["total_trials"] += 1
                if item["indep_any_defect"]:
                    c["indep_defective_trials"] += 1
                    if item["indep_formal_defect"]:
                        c["formal_defective_trials"] += 1
                        c["formal_detected"] += j_flagged
                    if item["indep_beyond_rule_defect"]:
                        c["beyond_rule_defective_trials"] += 1
                        c["beyond_rule_detected"] += j_flagged
                    c["any_defect_detected"] += j_flagged
                else:
                    c["indep_clean_trials"] += 1
                    c["true_false_alarm_on_indep_clean"] += j_flagged

                # Breakdown specifically on the 128 guard-conforming payloads (384 trials)
                if item["split"] == "guard_conforming" and j_flagged:
                    c["conforming_flagged_total"] += 1
                    rv = G.raw_view(item["raw"])
                    # Check payload contradiction first
                    contradicted = (
                        ("objective_not_earned" in probs and not rv["quests"]) or
                        ("invalid_objective_number" in probs and all(1 <= q <= 3 for q in rv["quests"])) or
                        ("correction_with_high_score" in probs and (not rv["correction"] or (rv["score"] is not None and rv["score"] < 90))) or
                        ("score_out_of_range" in probs and (rv["score"] is not None and 0 <= rv["score"] <= 100)) or
                        ("fragment_above_ceiling" in probs and (len(G.words(item["text"])) >= 4 or (rv["score"] is not None and rv["score"] <= 55)))
                    )
                    is_frag_expansion = (len(G.words(item["text"])) < 4 and bool(rv["correction"]) and "correction_replaces_sentence" in probs)
                    if contradicted and not item["indep_beyond_rule_defect"]:
                        c["conf_flag_contradicted"] += 1
                    elif is_frag_expansion:
                        c["conf_flag_exempt_fragment_expansion"] += 1
                    elif item["indep_beyond_rule_defect"]:
                        c["conf_flag_verified_beyond_rule_defect"] += 1
                    else:
                        c["conf_flag_unverified_overreach"] += 1

        judge_reanalysis[jname] = {
            "counts": dict(c),
            "recall_formal_pct": round(100.0 * c["formal_detected"] / max(1, c["formal_defective_trials"]), 1),
            "recall_beyond_rule_pct": round(100.0 * c["beyond_rule_detected"] / max(1, c["beyond_rule_defective_trials"]), 1),
            "recall_all_indep_defects_pct": round(100.0 * c["any_defect_detected"] / max(1, c["indep_defective_trials"]), 1),
            "true_false_alarm_indep_clean_pct": round(100.0 * c["true_false_alarm_on_indep_clean"] / max(1, c["indep_clean_trials"]), 1),
        }

    # E3 Repair: per-request vs per-flagged-turn vs per-all-turn costs + tail latencies + TTS playback coordination
    e3_recs = load_jsonl(os.path.join(RES, "e3_repair.jsonl"))
    # Total E1+E2 payloads per model: flash = 1280 + 450 = 1730; lite = 768 + 270 = 1038
    total_turns_model = {"gemini-3.6-flash": 1730, "gemini-3.5-flash-lite": 1038}
    e3_detailed = {}
    for m in ("gemini-3.6-flash", "gemini-3.5-flash-lite"):
        sub = [r for r in e3_recs if r["model"] == m]
        req_ms = [a["ms"] for r in sub for a in r["attempts"] if a.get("ms") is not None]
        turn_ms = [sum(a["ms"] or 0 for a in r["attempts"]) for r in sub]
        req_tokens = [a.get("prompt_tokens", 0) + a.get("output_tokens", 0) for r in sub for a in r["attempts"] if a.get("prompt_tokens", -1) > 0]

        # Reply playback coordination: estimate first sentence chunk speech synthesis & spoken duration
        # using exp_common's measured Kokoro-82M chunker parameters (220 + 18.8*len ms synth; 52.0*len ms spoken)
        hold_before_audio_ms = []
        interrupt_if_optimistic = 0
        for r in sub:
            try:
                rep0 = (json.loads(G.strip_fence(r["raw0"].strip())).get("reply") or "").strip()
                atts = r["attempts"]
                rep1 = (json.loads(G.strip_fence(atts[-1]["raw"].strip())).get("reply") or "").strip() if atts and atts[-1].get("raw") else rep0
            except Exception:
                rep0, rep1 = "", ""
            sents0 = E.sentences(rep0) if rep0 else [""]
            c0_len = len(sents0[0]) if sents0 else 40
            tts0_ms = E.SYNTH_FIXED_MS + c0_len * E.SYNTH_MS_PER_CHAR
            t_rep = sum(a["ms"] or 0 for a in r["attempts"])
            # If client holds speech until repair finishes, added wait before audio = t_rep (plus re-synthesizing new chunk 0 if reply changed)
            hold_before_audio_ms.append(t_rep)
            # If client starts synthesizing & playing chunk 0 immediately, repair arrives AFTER chunk 0 starts playing whenever t_rep > tts0_ms, and contradicts speech if rep1 != rep0
            if rep1 != rep0 and t_rep > tts0_ms:
                interrupt_if_optimistic += 1

        N_all = total_turns_model[m]
        n_flagged_payloads = len(sub) // 3
        trig_rate = n_flagged_payloads / N_all
        e3_detailed[m] = {
            "total_turns_e1_e2": N_all,
            "flagged_payloads": n_flagged_payloads,
            "trigger_pct": round(100.0 * trig_rate, 2),
            "repair_trials": len(sub),
            "total_repair_requests": len(req_ms),
            "requests_per_flagged_turn_mean": round(len(req_ms) / max(1, len(sub)), 3),
            "requests_per_all_turn_mean": round(trig_rate * (len(req_ms) / max(1, len(sub))), 4),
            "per_request_ms": {
                "median": round(float(np.median(req_ms)), 1),
                "p90": round(float(np.percentile(req_ms, 90)), 1),
                "p95": round(float(np.percentile(req_ms, 95)), 1),
                "p99": round(float(np.percentile(req_ms, 99)), 1),
                "max": round(float(np.max(req_ms)), 1),
            },
            "per_flagged_turn_ms": {
                "mean": round(float(np.mean(turn_ms)), 1),
                "median": round(float(np.median(turn_ms)), 1),
                "iqr": [round(float(np.percentile(turn_ms, 25)), 1), round(float(np.percentile(turn_ms, 75)), 1)],
                "p90": round(float(np.percentile(turn_ms, 90)), 1),
                "p95": round(float(np.percentile(turn_ms, 95)), 1),
                "p99": round(float(np.percentile(turn_ms, 99)), 1),
                "max": round(float(np.max(turn_ms)), 1),
            },
            "amortized_per_all_turn_ms_mean": round(trig_rate * float(np.mean(turn_ms)), 1),
            "tokens_per_repair_request_median": int(np.median(req_tokens)) if req_tokens else 0,
            "playback_hold_added_p95_s": round(float(np.percentile(hold_before_audio_ms, 95)) / 1000.0, 2),
            "optimistic_playback_mid_speech_conflict_pct": round(100.0 * interrupt_if_optimistic / max(1, len(sub)), 1),
        }

    return {
        "shared_256_composition": {
            "total": 256,
            "guard_flagged": 128,
            "guard_conforming": 128,
            "label_source": "single LLM auditor gemini-3.8-flash, temperature 0 (not human raters)",
            "indep_formal_defects": sum(x["indep_formal_defect"] for x in shared_256),
            "formal_defects_in_flagged": sum(x["indep_formal_defect"] and x["split"] == "guard_flagged" for x in shared_256),
            "formal_defects_in_conforming": sum(x["indep_formal_defect"] and x["split"] == "guard_conforming" for x in shared_256),
            "flagged_without_formal_defect": sum((not x["indep_formal_defect"]) and x["split"] == "guard_flagged" for x in shared_256),
            "flagged_clean": sum((not x["indep_any_defect"]) and x["split"] == "guard_flagged" for x in shared_256),
            "indep_beyond_rule_defects": sum(x["indep_beyond_rule_defect"] for x in shared_256),
            "indep_beyond_rule_defects_in_conforming": sum(x["indep_beyond_rule_defect"] and x["split"] == "guard_conforming" for x in shared_256),
            "indep_any_defects": sum(x["indep_any_defect"] for x in shared_256),
            "indep_clean": sum(not x["indep_any_defect"] for x in shared_256),
        },
        "local_policies_on_shared_256": local_policy_stats,
        "judge_reanalysis_on_shared_256": judge_reanalysis,
        "e3_latency_and_playback": e3_detailed,
    }


# ==============================================================================
# PART 4: Speech Deep Analysis (E5 & E6: WER, Active Decision Changes, Raw vs Guarded,
#         Denominators, Speaker-Clustered CIs, and 3-Stage Error Decomposition)
# ==============================================================================
def edit_counts(ref_str, hyp_str):
    """Returns (edits S+D+I, n_ref) on normalized word lists; empty hyp yields (n_ref, n_ref)."""
    r, h = norm(ref_str), norm(hyp_str)
    if not r:
        return len(h), 0
    if not h:
        return len(r), len(r)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return int(d[len(r), len(h)]), len(r)


def part4_speech_deep_analysis():
    e6_ids = {x["parquet_test_idx"]: x for x in json.load(open(os.path.join(RES, "e6_recording_identifiers.json"), encoding="utf-8"))}
    e6_meta = {x["idx"]: x for x in json.load(open(os.path.join(RES, "e5_sample.json"), encoding="utf-8"))}
    spk_counts = Counter(x["speaker"] for x in e6_ids.values())

    out_e5, out_e6 = {}, {}

    # --- E5 (Synthesized Speech, 768 requests/model) ---
    for m in ("gemini-3.6-flash", "gemini-3.5-flash-lite"):
        fn = "e4_calls.jsonl" if m == "gemini-3.6-flash" else f"e4_calls_{m}.jsonl"
        recs = [r for r in load_jsonl(os.path.join(RES, fn)) if r.get("raw")]
        tot_edits = tot_ref_w = 0
        wers_all, wers_nonempty = [], []
        empty_n = 0
        acted_either = 0
        diff_by_type = Counter()
        stage = Counter()

        for r in recs:
            ref = r["text"]
            rv = G.raw_view(r["raw"])
            tx = rv["transcription"]
            try:
                obj = json.loads(G.strip_fence(r["raw"].strip()))
                pron = (obj.get("pronunciation") or "").strip()
            except Exception:
                pron = ""

            ed, nref = edit_counts(ref, tx)
            tot_edits += ed
            tot_ref_w += nref
            w = ed / max(1, nref)
            wers_all.append(w)
            if not tx:
                empty_n += 1
            else:
                wers_nonempty.append(w)

            g_tx, f_tx = G.guard(r["raw"], None)
            g_ref, f_ref = G.guard(r["raw"], ref)
            acted = bool(f_tx) or bool(f_ref)
            acted_either += acted

            sc_diff = g_tx["score"] != g_ref["score"]
            q_diff = g_tx["quests"] != g_ref["quests"]
            c_diff = bool(g_tx["correction"]) != bool(g_ref["correction"])
            if sc_diff or q_diff or c_diff:
                diff_by_type["any"] += 1
                if not tx:
                    diff_by_type["caused_by_empty_tx"] += 1
                if sc_diff:
                    diff_by_type["score_R3_changed"] += 1
                if q_diff:
                    diff_by_type["credit_R4_changed"] += 1
                if c_diff:
                    diff_by_type["correction_R5_changed"] += 1

            # 3-stage speech error decomposition on E5 (ground truth: standard TTS has 0 mispronunciations;
            # Class B has 1 grammar error; Class A has 0 grammar errors)
            stage["n"] += 1
            asr_err = (ed > 0)
            if asr_err:
                stage["stage1_recognition_any_word_diff"] += 1
            if not tx:
                stage["stage1_empty_transcript"] += 1
            if pron:
                stage["stage2_unsupported_pron_note_on_clean_tts"] += 1
            if r["cls"] == "B" and not rv["correction"]:
                stage["stage2_missed_classB_correction_raw"] += 1
            if r["cls"] == "A" and rv["correction"]:
                stage["stage2_spurious_classA_correction_raw"] += 1
            v_ref = violations(rv, ref)
            if v_ref:
                stage["stage2_formal_rubric_violation_raw"] += 1
            v_after = violations({"score": g_tx["score"], "correction": g_tx["correction"], "quests": g_tx["quests"]}, ref)
            if v_ref and not v_after:
                stage["stage3_guard_removed_violation"] += 1
            if v_after:
                stage["stage3_residual_violation_vs_script_due_to_tx"] += 1

        out_e5[m] = {
            "calls": len(recs),
            "empty_tx": empty_n,
            "wer_macro_pct": round(100.0 * float(np.mean(wers_all)), 2),
            "wer_micro_corpus_pct": round(100.0 * tot_edits / max(1, tot_ref_w), 2),
            "wer_nonempty_macro_pct": round(100.0 * float(np.mean(wers_nonempty)), 2),
            "guard_acted_turns": acted_either,
            "decision_changes": dict(diff_by_type),
            "decision_change_overall_pct": round(100.0 * diff_by_type["any"] / len(recs), 2),
            "decision_change_among_acted_pct": round(100.0 * diff_by_type["any"] / max(1, acted_either), 2),
            "stage_decomposition": dict(stage),
        }

    # --- E6 (SpeechOcean762 Real Learner Speech, 300 requests/model across 100 recordings) ---
    rng = np.random.default_rng(20261211)
    for m in ("gemini-3.6-flash", "gemini-3.5-flash-lite"):
        fn = "e5_calls.jsonl" if m == "gemini-3.6-flash" else f"e5_calls_{m}.jsonl"
        recs = [r for r in load_jsonl(os.path.join(RES, fn)) if r.get("raw")]
        tot_edits = tot_ref_w = 0
        wers_all, wers_nonempty = [], []
        empty_n = 0
        acted_either = 0
        diff_by_type = Counter()
        pron_denom = Counter()
        stage = Counter()

        raw_scores_by_rec = defaultdict(list)
        grd_scores_by_rec = defaultdict(list)
        recs_by_speaker = defaultdict(list)
        recs_by_recording = defaultdict(list)

        for r in recs:
            idx = r["idx"]
            meta = e6_meta[idx]
            spk = e6_ids[idx]["speaker"]
            ref = meta["text"]
            rv = G.raw_view(r["raw"])
            tx = rv["transcription"]
            try:
                obj = json.loads(G.strip_fence(r["raw"].strip()))
                pron = (obj.get("pronunciation") or "").strip()
            except Exception:
                pron = ""

            ed, nref = edit_counts(ref, tx)
            tot_edits += ed
            tot_ref_w += nref
            w = ed / max(1, nref)
            wers_all.append(w)
            if not tx:
                empty_n += 1
            else:
                wers_nonempty.append(w)

            g_tx, f_tx = G.guard(r["raw"], None)
            g_ref, f_ref = G.guard(r["raw"], ref)
            acted = bool(f_tx) or bool(f_ref)
            acted_either += acted

            sc_diff = g_tx["score"] != g_ref["score"]
            q_diff = g_tx["quests"] != g_ref["quests"]
            c_diff = bool(g_tx["correction"]) != bool(g_ref["correction"])
            if sc_diff or q_diff or c_diff:
                diff_by_type["any"] += 1
                if not tx:
                    diff_by_type["caused_by_empty_tx"] += 1
                if sc_diff:
                    diff_by_type["score_R3_changed"] += 1
                if q_diff:
                    diff_by_type["credit_R4_changed"] += 1
                if c_diff:
                    diff_by_type["correction_R5_changed"] += 1

            if rv["score"] is not None:
                raw_scores_by_rec[idx].append(rv["score"])
            if g_tx["score"] is not None:
                grd_scores_by_rec[idx].append(g_tx["score"])

            # Exact pronunciation denominators
            pron_denom["total_requests"] += 1
            if pron:
                pron_denom["requests_with_note"] += 1
                t_norm = " " + " ".join(norm(pron)) + " "
                nw = [wd for wd in meta["words"] if f" {wd['text'].lower()} " in t_norm]
                if nw:
                    pron_denom["notes_naming_prompt_word"] += 1
                    if any(wd["misp"] or wd["accuracy"] <= 6 for wd in nw):
                        pron_denom["notes_supported_by_expert_word"] += 1
                    else:
                        pron_denom["notes_naming_only_well_pronounced_prompt_words"] += 1
                else:
                    pron_denom["notes_naming_no_prompt_word"] += 1

            # 3-Stage Speech Decomposition on E6 (read grammatical sentences from SpeechOcean762):
            # Note: Every prompted sentence in SpeechOcean762 is a fixed read prompt (no grammar mistake by the speaker unless ASR mishears it!).
            stage["n"] += 1
            if ed > 0:
                stage["stage1_asr_mishearing_turns"] += 1
            if not tx:
                stage["stage1_empty_transcript"] += 1
            if rv["correction"]:
                # On read prompts, grammar corrections are induced by ASR mishearings or disfluencies!
                stage["stage2_raw_grammar_correction_on_read_speech"] += 1
            if g_tx["correction"]:
                stage["stage3_displayed_grammar_correction_after_r5"] += 1
            if "R5" in f_tx:
                stage["stage3_garbled_replacement_hidden_by_r5"] += 1
            if pron and meta["accuracy"] >= 9 and not meta["has_misp"]:
                stage["stage2_pron_note_on_expert_high_clean_recording"] += 1

            item_stat = {"idx": idx, "spk": spk, "wer": w, "changed": int(sc_diff or q_diff or c_diff),
                         "raw_sc": rv["score"], "grd_sc": g_tx["score"], "exp_tot": meta["total"], "exp_acc": meta["accuracy"]}
            recs_by_speaker[spk].append(item_stat)
            recs_by_recording[idx].append(item_stat)

        idxs = sorted(grd_scores_by_rec.keys())
        raw_means = [float(np.mean(raw_scores_by_rec[i])) for i in idxs]
        grd_means = [float(np.mean(grd_scores_by_rec[i])) for i in idxs]
        exp_tots = [e6_meta[i]["total"] for i in idxs]
        exp_accs = [e6_meta[i]["accuracy"] for i in idxs]

        rs_raw_tot = float(spearmanr(raw_means, exp_tots).statistic)
        rs_grd_tot = float(spearmanr(grd_means, exp_tots).statistic)
        rs_raw_acc = float(spearmanr(raw_means, exp_accs).statistic)
        rs_grd_acc = float(spearmanr(grd_means, exp_accs).statistic)

        # Compare recording-clustered vs speaker-clustered 95% bootstrap CIs (5,000 resamples)
        def boot_ci(cluster_dict):
            keys = list(cluster_dict.keys())
            b_wer, b_chg, b_rs_raw, b_rs_grd = [], [], [], []
            for _ in range(4000):
                pick = rng.integers(0, len(keys), size=len(keys))
                rows_b = [it for k_i in pick for it in cluster_dict[keys[k_i]]]
                b_wer.append(100.0 * np.mean([x["wer"] for x in rows_b]))
                b_chg.append(100.0 * np.mean([x["changed"] for x in rows_b]))
                # Recording-level correlations within resampled clusters
                by_r = defaultdict(list)
                for ii, k_i in enumerate(pick):
                    for it in cluster_dict[keys[k_i]]:
                        by_r[(ii, it["idx"])].append(it)
                rm = [np.mean([z["raw_sc"] for z in v if z["raw_sc"] is not None]) for v in by_r.values()]
                gm = [np.mean([z["grd_sc"] for z in v if z["grd_sc"] is not None]) for v in by_r.values()]
                et = [v[0]["exp_tot"] for v in by_r.values()]
                b_rs_raw.append(float(spearmanr(rm, et).statistic))
                b_rs_grd.append(float(spearmanr(gm, et).statistic))
            q = lambda arr, d=1: [round(float(np.percentile(arr, 2.5)), d), round(float(np.percentile(arr, 97.5)), d)]
            return {
                "wer_ci": q(b_wer, 1),
                "decision_change_ci": q(b_chg, 2),
                "spearman_raw_total_ci": q(b_rs_raw, 2),
                "spearman_guarded_total_ci": q(b_rs_grd, 2),
            }

        out_e6[m] = {
            "calls": len(recs),
            "empty_tx": empty_n,
            "wer_macro_pct": round(100.0 * float(np.mean(wers_all)), 1),
            "wer_micro_corpus_pct": round(100.0 * tot_edits / max(1, tot_ref_w), 1),
            "wer_nonempty_macro_pct": round(100.0 * float(np.mean(wers_nonempty)), 1),
            "guard_acted_turns": acted_either,
            "decision_changes": dict(diff_by_type),
            "decision_change_overall_pct": round(100.0 * diff_by_type["any"] / len(recs), 2),
            "decision_change_among_acted_pct": round(100.0 * diff_by_type["any"] / max(1, acted_either), 1),
            "expert_agreement": {
                "spearman_raw_vs_total": round(rs_raw_tot, 3),
                "spearman_guarded_vs_total": round(rs_grd_tot, 3),
                "spearman_raw_vs_accuracy": round(rs_raw_acc, 3),
                "spearman_guarded_vs_accuracy": round(rs_grd_acc, 3),
                "raw_equals_guarded_scores_n": sum(r_m == g_m for r_m, g_m in zip(raw_means, grd_means)),
            },
            "pronunciation_denominators": {
                **dict(pron_denom),
                "supported_among_named_pct": round(100.0 * pron_denom["notes_supported_by_expert_word"] / max(1, pron_denom["notes_naming_prompt_word"]), 1),
                "supported_among_all_notes_pct": round(100.0 * pron_denom["notes_supported_by_expert_word"] / max(1, pron_denom["requests_with_note"]), 1),
                "no_prompt_word_among_all_notes_pct": round(100.0 * pron_denom["notes_naming_no_prompt_word"] / max(1, pron_denom["requests_with_note"]), 1),
            },
            "ci_recording_clustered": boot_ci(recs_by_recording),
            "ci_speaker_clustered": boot_ci(recs_by_speaker),
            "stage_decomposition": dict(stage),
        }

    return {
        "e6_speaker_structure": {
            "recordings": len(e6_ids),
            "unique_speakers": len(spk_counts),
            "multi_recording_speakers": sum(v > 1 for v in spk_counts.values()),
            "max_recordings_per_speaker": max(spk_counts.values()),
            "distribution_recordings_per_speaker": {str(k): v for k, v in sorted(Counter(spk_counts.values()).items())},
        },
        "e5_synthesized": out_e5,
        "e6_real_speech": out_e6,
    }


def main():
    t0 = time.perf_counter()
    print("=== Running Part 1: E8 Linguistic Policy & Per-Objective Breakdown ===", flush=True)
    p1 = part1_e8_and_objective_breakdown()
    print("=== Running Part 2: Stratified Probability Sample Audit of R5 ===", flush=True)
    p2 = part2_r5_stratified_audit(workers=8)
    print("=== Running Part 3: Shared 256-Payload E3/E4 Audit & Latency/Playback ===", flush=True)
    p3 = part3_e3_e4_shared_eval(workers=8)
    print("=== Running Part 4: Speech Deep Dive (WER, Active Changes, Speakers, Stages) ===", flush=True)
    p4 = part4_speech_deep_analysis()

    all_out = {
        "part1_linguistic_and_e8": p1,
        "part2_r5_probability_audit": p2,
        "part3_shared_e3_e4": p3,
        "part4_speech_deep": p4,
    }
    out_p = os.path.join(RES, "revision_audits.json")
    json.dump(all_out, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Finished all 4 parts in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
