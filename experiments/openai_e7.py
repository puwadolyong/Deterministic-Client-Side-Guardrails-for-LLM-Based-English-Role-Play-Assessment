"""E7, a second provider. E1 and E2 are repeated with two OpenAI models (gpt-6.1-terra, the mid-tier model, and
gpt-6-luna, the low-cost model) through the Chat Completions API, with the application's instruction text, the same
dialogues, and the response schema as a strict JSON schema. OpenAI's strict mode requires every property, so the
eight optional fields of the application's schema are required here and may be empty, and additionalProperties is
false. Reasoning effort is "none", the counterpart of the thinking budget of 0 used with Gemini. The temperature of
0.9 is sent; if a model rejects it, the request is sent without it and the record says so.

Records have the same fields as the Gemini calls files, so analyze-style code reads them unchanged:
results/e7_e1_calls_<model>.jsonl and results/e7_e2_calls_<model>.jsonl (resumable).

Usage: python openai_e7.py probe       python openai_e7.py run <model> e1|e2 [repeats] [workers]
       python openai_e7.py analyze"""
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_common as E
import guard as G
import probes
import scen
from baseline_repair import violations

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
scen.SRC = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")      # the scenarios of E1 and E2
SCEN = scen.load()
MODELS = ["gpt-6.1-terra", "gpt-6-luna"]
URL = "https://api.openai.com/v1/chat/completions"
lock = threading.Lock()
NO_TEMPERATURE = set()


def api_key():
    k = os.environ.get("OPENAI_API_KEY")
    if not k and os.name == "nt":                     # set for the user but not yet in this process
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "OPENAI_API_KEY")[0]
    return k.strip()


KEY = None


def schema():
    """The application's response schema in OpenAI's strict form."""
    props = json.loads(json.dumps(E.SCHEMA["properties"]))
    return {"name": "coach_turn", "strict": True,
            "schema": {"type": "object", "properties": props, "required": list(props),
                       "additionalProperties": False}}


def body(model, scenario, text, history=()):
    sc = SCEN[scenario]
    msgs = [{"role": "system", "content": E.coach_prompt(sc["persona"], [q["rule"] for q in sc["quests"]])}]
    for u, a in history:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": text})
    b = {"model": model, "messages": msgs, "reasoning_effort": "none", "max_completion_tokens": E.MAX_OUTPUT_TOKENS,
         "response_format": {"type": "json_schema", "json_schema": schema()}}
    if model not in NO_TEMPERATURE:
        b["temperature"] = E.TEMPERATURE
    return b


def post(b):
    global KEY
    KEY = KEY or api_key()
    for attempt in range(8):
        t0 = time.perf_counter()
        req = urllib.request.Request(URL, data=json.dumps(b).encode("utf-8"), method="POST",
                                     headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                j = json.loads(r.read())
            ms = (time.perf_counter() - t0) * 1000
            u = j.get("usage", {})
            return (j["choices"][0]["message"].get("content") or "", ms, attempt, u.get("prompt_tokens", -1),
                    u.get("completion_tokens", -1), (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), None)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if e.code == 400 and "temperature" in msg and "temperature" in b:
                NO_TEMPERATURE.add(b["model"])
                b = dict(b)
                b.pop("temperature")
                continue
            if e.code in (400, 401, 403, 404):
                return None, None, attempt, -1, -1, 0, f"HTTP {e.code}: {msg[:300]}"
            time.sleep(min(60, 3 * (attempt + 1) * (5 if e.code == 429 else 1)))
        except Exception as ex:                       # network
            time.sleep(3 * (attempt + 1))
    return None, None, 8, -1, -1, 0, "gave up"


def out_path(exp, model):
    return os.path.join(RES, f"e7_{exp}_calls_{model}.jsonl")


def study_items():
    path = os.path.join(HERE, "data", "study_utterances.txt")
    out = []
    for line in open(path, encoding="utf-8"):
        t = line.strip()
        if t and not t.startswith("#") and t.count("|") == 2:
            out.append(tuple(x.strip() for x in t.split("|")))
    return out


def jobs_for(exp, model, reps):
    jobs = []
    if exp == "e1":
        for i, (s, c, u) in enumerate(study_items()):
            for r in range(reps):
                jobs.append({"key": f"{model}|{i}|{r}", "model": model, "item": i, "rep": r, "scenario": s, "cls": c,
                             "text": u, "hist": []})
    else:
        P = json.load(open(os.path.join(RES, "e2_paths.json"), encoding="utf-8"))
        for i, pr in enumerate(probes.build()):
            for r in range(reps):
                jobs.append({"key": f"{model}|{i}|{r}", "model": model, "item": i, "rep": r, "scenario": pr["scenario"],
                             "objective": pr["objective"], "cls": pr["cls"], "text": pr["text"],
                             "hist": P[pr["scenario"]][:pr["objective"] - 1]})
    return jobs


def run(model, exp, reps=3, workers=6):
    path = out_path(exp, model)
    have = set()
    if os.path.exists(path):
        have = {json.loads(l)["key"] for l in open(path, encoding="utf-8") if l.strip()}
    todo = [j for j in jobs_for(exp, model, reps) if j["key"] not in have]
    print(f"{model} {exp}: {len(todo)} requests to do", flush=True)

    def one(j):
        raw, ms, att, pt, ot, ct, err = post(body(model, j["scenario"], j["text"], j["hist"]))
        rec = {k: v for k, v in j.items() if k != "hist"}
        rec.update(raw=raw, ms=ms, attempts=att, prompt_tokens=pt, output_tokens=ot, cached_tokens=ct, error=err,
                   temperature=None if model in NO_TEMPERATURE else E.TEMPERATURE)
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            ok += res
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(todo)} ok", flush=True)


def probe():
    """One request per model: checks the model names, the parameters, and the token counts."""
    s, c, u = study_items()[64]
    for m in MODELS:
        raw, ms, att, pt, ot, ct, err = post(body(m, s, u))
        print(m, "| temperature accepted:", m not in NO_TEMPERATURE, "| ms", None if ms is None else round(ms),
              "| tokens", pt, ot, "cached", ct, "| error:", err)
        print("  ", (raw or "")[:300].replace("\n", " "))


# ------------------------------------------------------------------------------------------------ analysis
def records(exp, model):
    out, seen = [], set()
    p = out_path(exp, model)
    if not os.path.exists(p):
        return out
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["key"] not in seen and r.get("raw"):
                seen.add(r["key"])
                out.append(r)
    return out


def analyze():
    from scipy.stats import mannwhitneyu
    out = {"models": {}}
    usage = Counter()
    for m in MODELS:
        res = {}
        for exp in ("e1", "e2"):
            R = records(exp, m)
            if not R:
                continue
            v, anyv, fired = Counter(), defaultdict(lambda: [0, 0]), Counter()
            byc = defaultdict(list)
            credit = defaultdict(lambda: {"raw": 0, "guarded": 0, "n": 0, "target_raw": 0, "target_guarded": 0})
            parse_fail = 0
            for r in R:
                rv = G.raw_view(r["raw"])
                parse_fail += rv["format"] != "object"
                g, f = G.guard(r["raw"], r["text"])
                vv = violations(rv, r["text"])
                for x in vv:
                    v[x] += 1
                anyv[r["item"]][0] += bool(vv)
                anyv[r["item"]][1] += 1
                for x in f:
                    fired[x] += 1
                assert not violations(g, r["text"])
                byc[r["cls"]].append((g["score"], bool(g["correction"])))
                cr = credit[r["cls"]]
                cr["n"] += 1
                cr["raw"] += bool(rv["quests"])
                cr["guarded"] += bool(g["quests"])
                if exp == "e2":
                    cr["target_raw"] += r["objective"] in rv["quests"]
                    cr["target_guarded"] += r["objective"] in g["quests"]
                usage[(m, "in")] += max(0, r["prompt_tokens"])
                usage[(m, "out")] += max(0, r["output_tokens"])
                usage[(m, "cached")] += r.get("cached_tokens") or 0
            k = np.array([x[0] for x in anyv.values()], float)
            n = np.array([x[1] for x in anyv.values()], float)
            rng = np.random.default_rng(20261015)
            idx = rng.integers(0, len(k), (10000, len(k)))
            bs = k[idx].sum(1) / n[idx].sum(1)
            A = [s for s, _ in byc.get("A", []) if s is not None]
            Bs = [s for s, _ in byc.get("B", []) if s is not None]
            e = {"calls": len(R), "parse_fail": parse_fail, "raw_violations": dict(v),
                 "raw_any": int(k.sum()), "raw_any_pct": 100 * k.sum() / n.sum(),
                 "raw_any_ci": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))],
                 "rules_fired": dict(fired),
                 "by_class": {c: {"n": len(x), "score_median": float(np.median([s for s, _ in x if s is not None])),
                                  "corr_pct": 100 * float(np.mean([cc for _, cc in x]))} for c, x in sorted(byc.items())},
                 "credit": {c: dict(x) for c, x in sorted(credit.items())},
                 "temperature": sorted({r.get("temperature") for r in R}, key=str),
                 "ms_median": float(np.median([r["ms"] for r in R]))}
            if A and Bs:
                e["auc_A_vs_B"] = float(mannwhitneyu(A, Bs).statistic / (len(A) * len(Bs)))
            res[exp] = e
        # R5 decisions on these payloads, with the corrections hidden listed for labelling
        hidden = []
        for exp in ("e1", "e2"):
            for r in records(exp, m):
                g, f = G.guard(r["raw"], r["text"])
                if "R5" in f:
                    mm = G.SHAPE.search(G.raw_view(r["raw"])["correction"])
                    hidden.append({"exp": exp, "utterance": r["text"], "original": mm.group(1), "corrected": mm.group(2)})
        res["r5_hidden"] = hidden
        # what the guard did on these payloads: R4 by kind of utterance, R5 corrections measured, fragment credit in E2
        r4 = Counter()
        r5n = 0
        for exp in ("e1", "e2"):
            for r in records(exp, m):
                g, f = G.guard(r["raw"], r["text"])
                w = G.words(r["text"])
                if "R4" in f:
                    r4["fragment" if G.is_fragment(r["text"]) else ("short_sentence" if len(w) < 4 else "low_score")] += 1
                mm = G.SHAPE.search(G.raw_view(r["raw"])["correction"])
                r5n += bool(mm) and len(w) >= 4
        res["r4_by_kind"] = dict(r4)
        res["r5_measured"] = r5n
        R2 = [r for r in records("e2", m) if r["cls"] == "C"]
        if R2:
            grp = defaultdict(lambda: [0, 0])
            for r in R2:
                grp[r["item"]][0] += r["objective"] in G.raw_view(r["raw"])["quests"]
                grp[r["item"]][1] += 1
            k = np.array([x[0] for x in grp.values()], float)
            n = np.array([x[1] for x in grp.values()], float)
            rng = np.random.default_rng(20261015)
            idx = rng.integers(0, len(k), (10000, len(k)))
            bs = k[idx].sum(1) / n[idx].sum(1)
            res["e2_fragment_credit"] = {"k": int(k.sum()), "n": int(n.sum()), "pct": 100 * k.sum() / n.sum(),
                                         "ci": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))]}
        out["models"][m] = res
    prices = {"gpt-6.1-terra": (1.00, 0.05, 5.00), "gpt-6-luna": (0.10, 0.01, 0.50)}
    out["cost_usd"] = {m: (usage[(m, "in")] - usage[(m, "cached")]) / 1e6 * prices[m][0]
                       + usage[(m, "cached")] / 1e6 * prices[m][1] + usage[(m, "out")] / 1e6 * prices[m][2]
                       for m in MODELS}
    json.dump(out, open(os.path.join(RES, "e7_summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({m: {k: v for k, v in d.items() if k != "r5_hidden"} for m, d in out["models"].items()}, indent=1))
    print("cost", out["cost_usd"], "| r5 hidden", {m: len(d.get("r5_hidden", [])) for m, d in out["models"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe()
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3,
            int(sys.argv[5]) if len(sys.argv) > 5 else 6)
    else:
        analyze()
