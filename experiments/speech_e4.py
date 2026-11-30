"""E4, the speech path. The 256 scripted study utterances, synthesized to 16 kHz mono WAV with the two built-in
Windows voices (synth_sapi.ps1), are sent as the first turn of their scene the way the license server sends a voice
turn (GeminiProxy.cs): the voice instruction text followed by the audio as inline data, with the instruction text,
schema and settings of E1. On this path the guard's utterance u is the model's transcription, so the analysis
compares the transcription with the script and the guard's decisions on the transcription with its decisions on the
script. Raw responses go to results/e4_calls[_model].jsonl (resumable).

Usage: python speech_e4.py run <model> [repeats] [workers]      python speech_e4.py analyze"""
import base64
import concurrent.futures as cf
import json
import os
import sys
import threading
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
from baseline_repair import MODELS, _Live, violations

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
AUDIO = os.path.join(HERE, "audio_sapi")
VOICE_INSTRUCTION = ("Listen to my spoken English in this audio. Transcribe it, coach it, reply in character, and list "
                     "any quest objectives I accomplished. If you cannot hear any actual speech in the audio, return an "
                     "empty transcription rather than guessing at what I might have said.")
lock = threading.Lock()


def out_path(model):
    return os.path.join(RES, "e4_calls.jsonl" if model == "gemini-3.6-flash" else f"e4_calls_{model}.jsonl")


def items():
    return json.load(open(os.path.join(AUDIO, "index.json"), encoding="utf-8-sig"))


def run(model, reps=3, workers=6):
    R = _Live()
    path = out_path(model)
    have = set()
    if os.path.exists(path):
        have = {json.loads(l)["key"] for l in open(path, encoding="utf-8") if l.strip()}
    jobs = [(it, r) for it in items() for r in range(reps) if f"{model}|{it['item']}|{r}" not in have]
    print(f"{model}: {len(jobs)} requests to do", flush=True)

    def one(job):
        it, r = job
        b = R.body(it["scenario"], "", model=model)
        wav = base64.b64encode(open(os.path.join(AUDIO, it["wav"]), "rb").read()).decode("ascii")
        b["contents"][-1]["parts"] = [{"text": VOICE_INSTRUCTION},
                                      {"inlineData": {"mimeType": "audio/wav", "data": wav}}]
        raw, ms, att, pt, ot = R.post(model, b)
        rec = {"key": f"{model}|{it['item']}|{r}", "model": model, "item": it["item"], "rep": r,
               "scenario": it["scenario"], "cls": it["cls"], "text": it["text"], "voice": it["voice"],
               "raw": raw, "ms": ms, "attempts": att, "prompt_tokens": pt, "output_tokens": ot}
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return raw is not None

    ok = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, jobs), 1):
            ok += res
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} ok={ok}", flush=True)
    print(f"finished: {ok}/{len(jobs)} ok", flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def norm(s):
    return [w.lower().replace("’", "'") for w in G.words(s)]


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def _obj(raw):
    try:
        return json.loads(G.strip_fence((raw or "").strip()))
    except Exception:
        return {}


def records(path):
    out, seen = [], set()
    if not os.path.exists(path):
        return out
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["key"] not in seen and r.get("raw") is not None:
                seen.add(r["key"])
                out.append(r)
    return out


def analyze():
    S = json.load(open(os.path.join(RES, "summary.json")))
    out = {"models": {}}
    for m in MODELS:
        R = records(out_path(m))
        if not R:
            continue
        res = {"calls": len(R), "voices": dict(Counter(r["voice"] for r in R))}
        by = defaultdict(list)
        viol_tx, viol_script, any_tx = Counter(), Counter(), 0
        dis = Counter()
        empty_tx = 0
        pron = 0
        for r in R:
            o = _obj(r["raw"])
            tx = (o.get("transcription") or "").strip()
            empty_tx += not tx
            pron += bool((o.get("pronunciation") or "").strip())
            raw_v = G.raw_view(r["raw"])
            g_tx = G.guard(r["raw"], None)[0]                 # as the application: u = the model's transcription
            g_sc = G.guard(r["raw"], r["text"])[0]            # with the words actually spoken
            v_tx = violations(raw_v, tx) if tx else set()
            v_sc = violations(raw_v, r["text"])
            for x in v_tx:
                viol_tx[x] += 1
            for x in v_sc:
                viol_script[x] += 1
            any_tx += bool(v_sc)
            for k in ("score", "quests"):
                dis[k] += g_tx[k] != g_sc[k]
            dis["correction"] += bool(g_tx["correction"]) != bool(g_sc["correction"])
            dis["any"] += (g_tx["score"], g_tx["quests"], bool(g_tx["correction"])) != \
                          (g_sc["score"], g_sc["quests"], bool(g_sc["correction"]))
            dis["frag_tx_vs_script"] += G.is_fragment(tx) != G.is_fragment(r["text"]) if tx else 0
            dis["guarded_view_violates_script"] += bool(violations(g_tx, r["text"]))
            by[r["cls"]].append({"wer": wer(r["text"], tx) if tx else 1.0, "exact": norm(tx) == norm(r["text"]),
                                 "score": g_tx["score"], "corr": bool(g_tx["correction"]),
                                 "credit": bool(g_tx["quests"]), "pron": bool((o.get("pronunciation") or "").strip())})
        e1 = S["e1"][m]["by_class"]
        res["by_class"] = {c: {"n": len(v), "wer_mean": float(np.mean([x["wer"] for x in v])),
                               "exact_pct": 100 * float(np.mean([x["exact"] for x in v])),
                               "score_median": float(np.median([x["score"] for x in v if x["score"] is not None])),
                               "corr_pct": 100 * float(np.mean([x["corr"] for x in v])),
                               "credit_pct": 100 * float(np.mean([x["credit"] for x in v])),
                               "pron_pct": 100 * float(np.mean([x["pron"] for x in v])),
                               "typed_score_median": e1[c]["guarded"]["score_median"],
                               "typed_corr_pct": e1[c]["guarded"]["corr_pct"]}
                           for c, v in sorted(by.items())}
        allx = [x for v in by.values() for x in v]
        res.update({"wer_mean": float(np.mean([x["wer"] for x in allx])),
                    "exact_pct": 100 * float(np.mean([x["exact"] for x in allx])),
                    "empty_transcription": empty_tx, "pronunciation_note_pct": 100 * pron / len(R),
                    "raw_violations_script": dict(viol_script), "raw_any_script": any_tx,
                    "raw_any_script_pct": 100 * any_tx / len(R),
                    "raw_violations_transcription": dict(viol_tx),
                    "guard_disagreement": dict(dis), "guard_disagreement_pct": 100 * dis["any"] / len(R),
                    "guarded_view_violates_script_pct": 100 * dis["guarded_view_violates_script"] / len(R),
                    "request_ms_median": float(np.median([r["ms"] for r in R]))})
        # class B: does the transcription keep the learner's error? (exact transcription of the erroneous script)
        B = [r for r in R if r["cls"] == "B"]
        kept = sum(norm((_obj(r["raw"]).get("transcription") or "")) == norm(r["text"]) for r in B)
        res["classB_error_kept_in_transcription_pct"] = 100 * kept / len(B)
        # labelled differences (e4_labels.json): spelling only, error removed, or another word heard
        LAB = {(x["script"], x["transcription"]): x["label"]
               for x in json.load(open(os.path.join(HERE, "e4_labels.json"), encoding="utf-8"))["items"]}
        cb, corr_after = Counter(), Counter()
        for r in B:
            o = _obj(r["raw"])
            tx = (o.get("transcription") or "").strip()
            lab = "exact" if norm(tx) == norm(r["text"]) else LAB[(r["text"], tx)]
            cb[lab] += 1
            if lab == "corrected":
                corr_after["displayed"] += bool(G.guard(r["raw"], None)[0]["correction"])
                corr_after["n"] += 1
        res["classB_transcription"] = dict(cb)
        res["classB_error_kept_pct"] = 100 * (cb["exact"] + cb["kept"]) / len(B)
        res["classB_corrected_pct"] = 100 * cb["corrected"] / len(B)
        res["classB_corrected_still_got_correction"] = dict(corr_after)
        # empty transcriptions: the guard's utterance conditions abstain
        E = [r for r in R if not (_obj(r["raw"]).get("transcription") or "").strip()]
        res["empty"] = {"n": len(E), "by_class": dict(Counter(r["cls"] for r in E)),
                        "score_zero": sum(G.raw_view(r["raw"])["score"] == 0 for r in E),
                        "credited": sum(bool(G.raw_view(r["raw"])["quests"]) for r in E)}
        res["r2_fired"] = sum("R2" in G.guard(r["raw"], None)[1] for r in R)
        res["r5_hidden"] = sum("R5" in G.guard(r["raw"], None)[1] for r in R)
        res["typed_r2_fired"] = 0
        out["models"][m] = res
    json.dump(out, open(os.path.join(RES, "e4_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 6)
    else:
        analyze()
