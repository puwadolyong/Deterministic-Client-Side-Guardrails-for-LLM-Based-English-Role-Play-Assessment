"""Live experiments. Every response is appended, raw and before any parsing, to a JSON-lines file,
so the analysis can be rerun without contacting the service and an interrupted run resumes.

  E1  repeatability and rubric conformance: the 256 scripted study utterances (8 scenarios x
      4 classes x 8), each sent as the first turn of its scene, R times per model.
  E2  objective tracking: for each of the 30 objectives of the 10 scenarios with objectives, the
      hint sentence (A), a version with learner errors (B) and a bare fragment (C), sent at the
      objective's position in a dialogue whose earlier turns accomplished the earlier objectives.

Usage: python runs.py e1|e2 [model] [repeats]"""
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_common as E
import probes
import scen

URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
KEY = E.api_key()
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
STUDY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "study_utterances.txt")
SCEN = scen.load()
lock = threading.Lock()


def body(scenario, text, history=(), model=None):
    sc = SCEN[scenario]
    rules = [q["rule"] for q in sc["quests"]]
    contents = []
    for u, a in history:
        contents += [{"role": "user", "parts": [{"text": u}]}, {"role": "model", "parts": [{"text": a}]}]
    contents.append({"role": "user", "parts": [{"text": text}]})
    return {"systemInstruction": {"parts": [{"text": E.coach_prompt(sc["persona"], rules)}]},
            "contents": contents,
            "generationConfig": {"temperature": E.TEMPERATURE, "maxOutputTokens": E.MAX_OUTPUT_TOKENS,
                                 "thinkingConfig": thinking(model),
                                 "responseMimeType": "application/json", "responseSchema": E.SCHEMA}}


def thinking(model):
    """No reasoning, as in the application. The lite model rejects a zero budget and takes the
    lowest thinking level instead."""
    return {"thinkingLevel": "minimal"} if model and "lite" in model else {"thinkingBudget": 0}


def post(model, b):
    data = json.dumps(b).encode("utf-8")
    for attempt in range(8):
        t0 = time.perf_counter()
        try:
            r = requests.post(URL.format(m=model), data=data, timeout=90,
                              headers={"x-goog-api-key": KEY, "Content-Type": "application/json"})
            ms, status = (time.perf_counter() - t0) * 1000, r.status_code
        except requests.RequestException:
            ms, status, r = (time.perf_counter() - t0) * 1000, -1, None
        if status == 200:
            j = r.json()
            try:
                raw = "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"])
            except Exception:
                raw = ""
            u = j.get("usageMetadata", {})
            return raw, ms, attempt, u.get("promptTokenCount", -1), u.get("candidatesTokenCount", -1)
        time.sleep(max(2.0 * (attempt + 1), 15.0 * (attempt + 1) if status == 429 else 0))
    return None, None, 8, -1, -1


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                keys.add(json.loads(line)["key"])
    return keys


def run(jobs, path, workers=6):
    have = done_keys(path)
    todo = [j for j in jobs if j["key"] not in have]
    print(f"{len(jobs)} jobs, {len(todo)} to do -> {os.path.basename(path)}", flush=True)

    def one(j):
        raw, ms, att, pt, ot = post(j["model"], j["body"])
        rec = {k: v for k, v in j.items() if k != "body"}
        rec.update(raw=raw, ms=ms, attempts=att, prompt_tokens=pt, output_tokens=ot)
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            ok += res
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(todo)} ok", flush=True)


def out_path(exp, model):
    """The deployed model's calls in e?_calls.jsonl, any other model's in its own file, so that two
    models can be run at the same time without sharing a file."""
    return os.path.join(RES, f"{exp}_calls.jsonl" if model == E.MODEL else f"{exp}_calls_{model}.jsonl")


def study_items():
    out = []
    for line in open(STUDY, encoding="utf-8"):
        t = line.strip()
        if t and not t.startswith("#") and t.count("|") == 2:
            s, c, u = (x.strip() for x in t.split("|"))
            out.append((s, c, u))
    return out


def e1(model, reps):
    jobs = []
    for i, (s, c, u) in enumerate(study_items()):
        for r in range(reps):
            jobs.append({"key": f"{model}|{i}|{r}", "model": model, "item": i, "rep": r, "scenario": s, "cls": c,
                         "text": u, "body": body(s, u, model=model)})
    run(jobs, out_path("e1", model))


def paths(model):
    """The dialogue before each objective: the hint sentences of the earlier objectives, with the
    replies the deployed model gave to them, generated once and frozen."""
    p = os.path.join(RES, "e2_paths.json")
    P = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    for name, sc in SCEN.items():
        if not sc["quests"] or name in P:
            continue
        hist = []
        for q in sc["quests"][:-1]:
            raw = post(model, body(name, q["hint"], hist))[0]
            reply = json.loads(raw)["reply"]
            hist.append([q["hint"], reply])
        P[name] = hist
        json.dump(P, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return P


def e2(model, reps):
    P = paths(E.MODEL)
    jobs = []
    for i, pr in enumerate(probes.build()):
        hist = P[pr["scenario"]][:pr["objective"] - 1]
        for r in range(reps):
            jobs.append({"key": f"{model}|{i}|{r}", "model": model, "item": i, "rep": r, "scenario": pr["scenario"],
                         "objective": pr["objective"], "cls": pr["cls"], "text": pr["text"],
                         "body": body(pr["scenario"], pr["text"], hist, model=model)})
    run(jobs, out_path("e2", model))


if __name__ == "__main__":
    which = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else E.MODEL
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    {"e1": e1, "e2": e2}[which](model, reps)
