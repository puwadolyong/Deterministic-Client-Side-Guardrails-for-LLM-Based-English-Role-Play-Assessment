"""E3, re-prompt repair baseline. The same deterministic checks detect a rubric violation in a raw payload, but
instead of overriding the displayed fields the client asks the model to fix its own assessment: the original
request, the model's payload, and a feedback turn naming the broken rule are sent back, and the new payload replaces
the old one. Up to MAX_ATTEMPTS repair requests are made per turn, as in feedback-based self-correction.

Inputs are every E1 and E2 payload whose raw view breaks at least one rule, repaired with the model that produced
it, TRIALS independent times. Every request is logged raw to results/e3_repair.jsonl (one line per trial, with all
attempts), so the analysis can be rerun offline and an interrupted run resumes.

Usage: python baseline_repair.py run [workers]      python baseline_repair.py analyze"""
import concurrent.futures as cf
import json
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "e3_repair.jsonl")
MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
TRIALS, MAX_ATTEMPTS = 3, 2
lock = threading.Lock()


def violations(view, utt):
    """Same definition as analyze.violations (V1-V6)."""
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


def feedback(v, view, utt):
    """The feedback turn: one sentence per broken rule, stated in the rubric's own terms."""
    lines = ["Your assessment above breaks the scoring rules:"]
    if "V1" in v:
        lines.append("- The score must be an integer from 0 to 100.")
    if "V2" in v:
        lines.append(f"- You wrote a correction but gave a score of {view['score']}. A response with a correction "
                     "must stay below 90.")
    if "V3" in v:
        lines.append(f"- \"{utt}\" is a fragment with no finite verb, so its score cannot exceed 55 "
                     f"(you gave {view['score']}).")
    if "V4" in v:
        why = (f"is a fragment of fewer than four words" if len(G.words(utt)) < 4
               else f"scored {view['score']}, below 50")
        lines.append(f"- You listed objective(s) {view['quests']} as completed, but \"{utt}\" {why}. A bare keyword "
                     "or fragment does not complete an objective, even when the topic matches.")
    if "V5" in v:
        lines.append("- Objective numbers must be 1, 2 or 3.")
    if "V6" in v:
        lines.append("- Your correction replaces the learner's sentence with a different one. The correction must "
                     "fix the learner's own words: Original quotes the words the learner said, and Corrected keeps "
                     "the rest of the learner's sentence. If nothing in the learner's words is wrong, leave the "
                     "correction empty.")
    lines.append("Return the complete assessment again as JSON in the same format, following all the rules.")
    return "\n".join(lines)


def records(exp, model):
    """Records of a calls file, one per job key, as analyze.jl reads them."""
    p = os.path.join(RES, f"{exp}_calls.jsonl" if model == "gemini-3.6-flash" else f"{exp}_calls_{model}.jsonl")
    out, seen = [], set()
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["key"] not in seen:
                seen.add(r["key"])
                out.append(r)
    return out


def failing_payloads():
    """(model, exp, record) for every E1/E2 payload whose raw view breaks a rule."""
    out = []
    for m in MODELS:
        for exp in ("e1", "e2"):
            for r in records(exp, m):
                if r.get("raw") is None:
                    continue
                v = violations(G.raw_view(r["raw"]), r["text"])
                if v:
                    out.append((m, exp, r, sorted(v)))
    return out


class _Live:
    """runs.body / runs.post with the standard library (runs.py needs `requests`); same request, same retry policy."""
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"

    def __init__(self):
        import exp_common as E
        import scen
        # the scenario file as it was when E1 and E2 were run (commit 204cd21); it has changed since
        scen.SRC = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")
        self.E, self.SCEN = E, scen.load()
        self.KEY = E.api_key()

    def body(self, scenario, text, history=(), model=None):
        sc = self.SCEN[scenario]
        contents = []
        for u, a in history:
            contents += [{"role": "user", "parts": [{"text": u}]}, {"role": "model", "parts": [{"text": a}]}]
        contents.append({"role": "user", "parts": [{"text": text}]})
        think = {"thinkingLevel": "minimal"} if model and "lite" in model else {"thinkingBudget": 0}
        return {"systemInstruction": {"parts": [{"text": self.E.coach_prompt(sc["persona"], [q["rule"] for q in sc["quests"]])}]},
                "contents": contents,
                "generationConfig": {"temperature": self.E.TEMPERATURE, "maxOutputTokens": self.E.MAX_OUTPUT_TOKENS,
                                     "thinkingConfig": think, "responseMimeType": "application/json",
                                     "responseSchema": self.E.SCHEMA}}

    def post(self, model, b):
        import time
        import urllib.error
        import urllib.request
        data = json.dumps(b).encode("utf-8")
        for attempt in range(8):
            t0 = time.perf_counter()
            req = urllib.request.Request(self.URL.format(m=model), data=data, method="POST",
                                         headers={"x-goog-api-key": self.KEY, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    status, payload = resp.status, resp.read()
            except urllib.error.HTTPError as e:
                status, payload = e.code, b""
            except Exception:
                status, payload = -1, b""
            ms = (time.perf_counter() - t0) * 1000
            if status == 200:
                j = json.loads(payload)
                try:
                    raw = "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"])
                except Exception:
                    raw = ""
                u = j.get("usageMetadata", {})
                return raw, ms, attempt, u.get("promptTokenCount", -1), u.get("candidatesTokenCount", -1)
            time.sleep(max(2.0 * (attempt + 1), 15.0 * (attempt + 1) if status == 429 else 0))
        return None, None, 8, -1, -1


def run(workers=6):
    R = _Live()
    P = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
    jobs = []
    for m, exp, r, v in failing_payloads():
        hist = [] if exp == "e1" else P[r["scenario"]][:r["objective"] - 1]
        for t in range(TRIALS):
            jobs.append({"key": f"{exp}|{r['key']}|{t}", "exp": exp, "src_key": r["key"], "model": m, "trial": t,
                         "scenario": r["scenario"], "cls": r["cls"], "text": r["text"], "violations": v,
                         "objective": r.get("objective"), "hist": hist, "raw0": r["raw"]})
    have = set()
    if os.path.exists(OUT):
        have = {json.loads(l)["key"] for l in open(OUT, encoding="utf-8") if l.strip()}
    todo = [j for j in jobs if j["key"] not in have]
    print(f"{len(jobs)} repair trials over {len(jobs) // TRIALS} payloads, {len(todo)} to do", flush=True)

    def one(j):
        b = R.body(j["scenario"], j["text"], j["hist"], model=j["model"])
        cur, attempts = j["raw0"], []
        for _ in range(MAX_ATTEMPTS):
            view = G.raw_view(cur)
            v = violations(view, j["text"])
            if not v:
                break
            b["contents"] += [{"role": "model", "parts": [{"text": cur}]},
                              {"role": "user", "parts": [{"text": feedback(v, view, j["text"])}]}]
            raw, ms, att, pt, ot = R.post(j["model"], b)
            attempts.append({"raw": raw, "ms": ms, "retries": att, "prompt_tokens": pt, "output_tokens": ot,
                             "feedback_for": sorted(v)})
            if raw is None:
                break
            cur = raw
        rec = {k: v for k, v in j.items() if k not in ("hist",)}
        rec["attempts"] = attempts
        with lock:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return all(a["raw"] is not None for a in attempts)

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            ok += res
            if i % 25 == 0:
                print(f"  {i}/{len(todo)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(todo)} ok", flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def _obj(raw):
    try:
        return json.loads(G.strip_fence((raw or "").strip()))
    except Exception:
        return {}


def analyze():
    recs = {}
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["key"]] = r
    recs = list(recs.values())
    S = json.load(open(os.path.join(RES, "summary.json")))
    out = {"trials": TRIALS, "max_attempts": MAX_ATTEMPTS, "models": {}}
    for m in MODELS:
        R_ = [r for r in recs if r["model"] == m]
        if not R_:
            continue
        n = len(R_)
        fixed1 = fixed_any = 0
        new_viol = 0
        calls, extra_ms = [], []
        reply_changed = score_changed = 0
        v4 = {"n": 0, "credit_withdrawn": 0}
        v6 = {"n": 0, "correction_removed": 0, "correction_rewritten_ok": 0}
        v3 = {"n": 0, "score_le55": 0}
        agree_guard = same_credit = same_corr = same_score = tier_diff = 0
        per_payload = {}
        for r in R_:
            atts = r["attempts"]
            final_raw = atts[-1]["raw"] if atts and atts[-1]["raw"] is not None else r["raw0"]
            v_final = violations(G.raw_view(final_raw), r["text"])
            v1 = violations(G.raw_view(atts[0]["raw"]), r["text"]) if atts and atts[0]["raw"] else {"fail"}
            fixed1 += not v1
            fixed_any += not v_final
            new_viol += bool(v_final - set(r["violations"]))
            calls.append(len(atts))
            extra_ms.append(sum(a["ms"] or 0 for a in atts))
            o0, of = _obj(r["raw0"]), _obj(final_raw)
            reply_changed += (o0.get("reply", "").strip() != of.get("reply", "").strip())
            fv, gv = G.raw_view(final_raw), G.guard(r["raw0"], r["text"])[0]
            # does the repaired display match what the deterministic guard would display?
            agree_guard += (fv["quests"] == gv["quests"] and bool(fv["correction"]) == bool(gv["correction"])
                            and (fv["score"] == gv["score"]))
            same_credit += fv["quests"] == gv["quests"]
            same_corr += bool(fv["correction"]) == bool(gv["correction"])
            same_score += fv["score"] == gv["score"]
            tier_diff += G.tier(fv["score"]) != G.tier(gv["score"])
            if "V4" in r["violations"]:
                v4["n"] += 1
                v4["credit_withdrawn"] += not fv["quests"]
            if "V3" in r["violations"]:
                v3["n"] += 1
                v3["score_le55"] += fv["score"] is not None and fv["score"] <= 55
            if "V6" in r["violations"]:
                v6["n"] += 1
                if not fv["correction"]:
                    v6["correction_removed"] += 1
                elif "V6" not in v_final:
                    v6["correction_rewritten_ok"] += 1
            p = per_payload.setdefault(r["src_key"] + r["exp"], [])
            p.append(not v_final)
        e1, e2 = S["e1"][m], S["e2"][m]
        turns = e1["calls"] + e2["calls"]
        failing = len(per_payload)
        ms = np.array(extra_ms, float)
        out["models"][m] = {
            "payloads": failing, "repair_trials": n,
            "fixed_first_attempt": fixed1, "fixed_within_max": fixed_any,
            "fixed_first_pct": 100 * fixed1 / n, "fixed_within_max_pct": 100 * fixed_any / n,
            "still_violating": n - fixed_any, "new_violation": new_viol,
            "payloads_fixed_every_trial": int(sum(all(x) for x in per_payload.values())),
            "extra_calls_mean": float(np.mean(calls)),
            "extra_ms_median": float(np.median(ms)), "extra_ms_p90": float(np.quantile(ms, 0.9)),
            "reply_changed": reply_changed, "reply_changed_pct": 100 * reply_changed / n,
            "agrees_with_guard": agree_guard, "agrees_with_guard_pct": 100 * agree_guard / n,
            "same_credit_as_guard": same_credit, "same_correction_presence_as_guard": same_corr,
            "same_score_as_guard": same_score, "same_score_pct": 100 * same_score / n,
            "tier_differs_from_guard": tier_diff, "tier_differs_pct": 100 * tier_diff / n,
            "v3": v3, "v4": v4, "v6": v6,
            # per turn of E1+E2: repair is triggered only on a violating turn
            "turns": turns, "trigger_pct": 100 * failing / turns,
            "extra_calls_per_100_turns": 100 * failing * float(np.mean(calls)) / turns,
            "extra_ms_per_turn_mean": failing * float(np.mean(ms)) / turns,
        }
    json.dump(out, open(os.path.join(RES, "e3_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        analyze()
