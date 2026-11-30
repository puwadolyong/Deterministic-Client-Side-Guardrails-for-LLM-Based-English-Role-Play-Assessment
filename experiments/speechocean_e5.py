"""E5, real learner speech. The stratified sample of 100 SpeechOcean762 test recordings (non-native English read
speech with expert sentence- and word-level scores), drawn with
random.Random(42) (33 low / 33 mid / 34 high accuracy, balanced adult/youth), is sent to each model as a voice turn of
the application's free-conversation scene, exactly as speech_e4.py sends a turn. The guard's utterance u is the
model's transcription; the reference is the prompted text. Raw responses: results/e5_calls[_model].jsonl.

Usage: python speechocean_e5.py run <model> [repeats] [workers]     python speechocean_e5.py analyze"""
import base64
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import threading
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
import scen
from baseline_repair import MODELS, _Live, violations
from speech_e4 import VOICE_INSTRUCTION, _obj, norm, wer

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PARQUET = os.environ.get("SPEECHOCEAN_PARQUET") or os.path.join(
    os.path.expanduser("~"), ".cache", "huggingface", "hub", "datasets--mispeech--speechocean762", "snapshots",
    "06385584fad212b26134c656fdd3ccf9f093f33e", "data", "test-00000-of-00001.parquet")
# download once with: huggingface-cli download mispeech/speechocean762 data/test-00000-of-00001.parquet --repo-type dataset
SCENE = "FreeTalk"
lock = threading.Lock()


def sample():
    """The stratified selection, reproduced step for step (same seed, same order of draws)."""
    import pyarrow.parquet as pq
    rows = pq.read_table(PARQUET).to_pylist()
    rng = random.Random(42)
    for idx, r in enumerate(rows):
        r["_idx"] = idx
        r["_has_misp"] = any(bool(w.get("mispronunciations")) for w in r["words"])
    low = [r for r in rows if r["accuracy"] <= 5]
    mid = [r for r in rows if 6 <= r["accuracy"] <= 7]
    hi = [r for r in rows if r["accuracy"] >= 8]

    def pick(pool, k):
        adults = [r for r in pool if r["age"] > 15]
        youth = [r for r in pool if r["age"] <= 15]
        rng.shuffle(adults)
        rng.shuffle(youth)
        half = k // 2
        res = adults[:half] + youth[: k - half]
        if len(res) < k:
            rem = [r for r in pool if r not in res]
            rng.shuffle(rem)
            res += rem[: k - len(res)]
        return res[:k]

    return pick(low, 33) + pick(mid, 33) + pick(hi, 34)


def out_path(model):
    return os.path.join(RES, "e5_calls.jsonl" if model == "gemini-3.6-flash" else f"e5_calls_{model}.jsonl")


def run(model, reps=3, workers=5):
    S = sample()
    meta = [{"idx": r["_idx"], "text": r["text"], "accuracy": r["accuracy"], "fluency": r["fluency"],
             "prosodic": r["prosodic"], "total": r["total"], "age": r["age"], "has_misp": r["_has_misp"],
             "words": [{"text": w["text"], "accuracy": w["accuracy"], "total": w["total"],
                        "misp": bool(w.get("mispronunciations"))} for w in r["words"]]} for r in S]
    json.dump(meta, open(os.path.join(RES, "e5_sample.json"), "w", encoding="utf-8"), indent=1)
    R = _Live()
    path = out_path(model)
    have = set()
    if os.path.exists(path):
        have = {json.loads(l)["key"] for l in open(path, encoding="utf-8") if l.strip()}
    jobs = [(r, k) for r in S for k in range(reps) if f"{model}|{r['_idx']}|{k}" not in have]
    print(f"{model}: {len(jobs)} requests to do", flush=True)

    def one(job):
        r, k = job
        b = R.body(SCENE, "", model=model)
        b["contents"][-1]["parts"] = [{"text": VOICE_INSTRUCTION},
                                      {"inlineData": {"mimeType": "audio/wav",
                                                      "data": base64.b64encode(r["audio"]["bytes"]).decode("ascii")}}]
        raw, ms, att, pt, ot = R.post(model, b)
        rec = {"key": f"{model}|{r['_idx']}|{k}", "model": model, "idx": r["_idx"], "rep": k, "text": r["text"],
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
def stratum(acc):
    return "low" if acc <= 5 else ("mid" if acc <= 7 else "high")


def named_words(note, words):
    """Words of the prompted text that a pronunciation note names."""
    t = " " + " ".join(norm(note)) + " "
    return [w for w in words if f" {w['text'].lower()} " in t]


def analyze():
    meta = {m["idx"]: m for m in json.load(open(os.path.join(RES, "e5_sample.json"), encoding="utf-8"))}
    out = {"sample": {"n": len(meta), "by_stratum": dict(Counter(stratum(m["accuracy"]) for m in meta.values())),
                      "with_misp": sum(m["has_misp"] for m in meta.values())}, "models": {}}
    for mdl in MODELS:
        recs, seen = [], set()
        if not os.path.exists(out_path(mdl)):
            continue
        for l in open(out_path(mdl), encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["key"] not in seen and r.get("raw"):
                    seen.add(r["key"])
                    recs.append(r)
        res = {"calls": len(recs)}
        st = {k: Counter() for k in ("low", "mid", "high")}
        scores, notes = {}, Counter()
        wers, exact_misp, n_misp = [], 0, 0
        viol, dis, fired, empty = Counter(), Counter(), Counter(), 0
        for r in recs:
            m = meta[r["idx"]]
            o = _obj(r["raw"])
            tx = (o.get("transcription") or "").strip()
            empty += not tx
            s = stratum(m["accuracy"])
            g_tx, f_tx = G.guard(r["raw"], None)
            g_ref = G.guard(r["raw"], m["text"])[0]
            for x in f_tx:
                fired[x] += 1
            rv = G.raw_view(r["raw"])
            v = violations(rv, m["text"])
            for x in v:
                viol[x] += 1
            viol["any"] += bool(v)
            dis["any"] += (g_tx["score"], g_tx["quests"], bool(g_tx["correction"])) != \
                          (g_ref["score"], g_ref["quests"], bool(g_ref["correction"]))
            w = wer(m["text"], tx) if tx else 1.0
            wers.append(w)
            if m["has_misp"]:
                n_misp += 1
                exact_misp += norm(tx) == norm(m["text"])
            note = (o.get("pronunciation") or "").strip()
            st[s]["n"] += 1
            st[s]["note"] += bool(note)
            st[s]["corr"] += bool(g_tx["correction"])
            if g_tx["correction"] == "" and "R5" in f_tx:
                c = G.SHAPE.search(G.raw_view(r["raw"])["correction"])
                notes["r5_hidden"] += 1
                notes["r5_hidden_is_prompt"] += bool(c) and norm(c.group(2)) == norm(m["text"])
            if note:
                nw = named_words(note, m["words"])
                notes["notes"] += 1
                notes["on_sentence_acc_le6"] += m["accuracy"] <= 6
                notes["names_a_word"] += bool(nw)
                notes["supported"] += any(x["misp"] or x["accuracy"] <= 6 for x in nw)
            if g_tx["score"] is not None:
                scores.setdefault(r["idx"], []).append(g_tx["score"])
        idxs = sorted(scores)
        ms_ = [float(np.mean(scores[i])) for i in idxs]
        rho_t = spearmanr(ms_, [meta[i]["total"] for i in idxs])
        rho_a = spearmanr(ms_, [meta[i]["accuracy"] for i in idxs])
        res.update({
            "wer_mean": float(np.mean(wers)), "empty": empty,
            "misp_items_transcribed_as_prompt_pct": 100 * exact_misp / max(1, n_misp), "misp_requests": n_misp,
            "by_stratum": {k: {"n": v["n"], "note_pct": 100 * v["note"] / max(1, v["n"]),
                               "corr_pct": 100 * v["corr"] / max(1, v["n"]),
                               "score_median": float(np.median([float(np.mean(scores[i])) for i in idxs
                                                                if stratum(meta[i]["accuracy"]) == k]))}
                           for k, v in st.items()},
            "spearman_total": float(rho_t.statistic), "spearman_total_p": float(rho_t.pvalue),
            "spearman_accuracy": float(rho_a.statistic),
            "notes": dict(notes), "note_precision_pct": 100 * notes["supported"] / max(1, notes["names_a_word"]),
            "note_on_low_sentence_pct": 100 * notes["on_sentence_acc_le6"] / max(1, notes["notes"]),
            "raw_violations": dict(viol), "raw_any_pct": 100 * viol["any"] / len(recs),
            "rules_fired": dict(fired), "guard_disagreement": dis["any"],
            "guard_disagreement_pct": 100 * dis["any"] / len(recs),
            "request_ms_median": float(np.median([r["ms"] for r in recs])),
        })
        out["models"][mdl] = res
    json.dump(out, open(os.path.join(RES, "e5_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 5)
    elif sys.argv[1] == "check":
        S = sample()
        theirs = {x["idx"] for x in json.load(open(os.path.join(RES, "e5_sample.json"), encoding="utf-8"))}
        mine = {r["_idx"] for r in S}
        print(len(mine), "same as the released sample:", mine == theirs, Counter(stratum(r["accuracy"]) for r in S),
              "adults", sum(r["age"] > 15 for r in S), "with_misp", sum(r["_has_misp"] for r in S),
              "scene ok:", SCENE in scen.load(), "rules:", len(scen.load()[SCENE]["quests"]))
    else:
        analyze()
