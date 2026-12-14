"""Extra E9 counts for the revision (no API calls; needs spaCy for G_ctx UD).

- Responses that end with a closing code fence but have no opening fence: the reference parser
  (guard.strip_fence, like the client) cannot read them, so every policy, raw included, sees no score and no credit.
- Causes of the correct credits that G_ctx (UD) withdrew on E9-T: R4 score floor, R4 licensing, or the
  dialogue-state (already completed) gate.
- Repair requests on E9-T: flagged turns and usable repaired responses.

Run:  .venv\\Scripts\\python e9_extra_counts.py   ->  results/e9_extra_counts.json
"""
import json
import os
from collections import Counter, defaultdict

import guard as G
import policies as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CALLS = [json.loads(l) for l in open(os.path.join(RES, "e9_calls.jsonl"), encoding="utf-8") if l.strip()]
REPAIR = [json.loads(l) for l in open(os.path.join(RES, "e9_repair.jsonl"), encoding="utf-8") if l.strip()]


def tail_fence(raw):
    s = (raw or "").strip()
    return s.endswith("```") and not s.startswith("```")


def fence_counts():
    out = defaultdict(lambda: {"n": 0, "unparsed_tail_fence": 0, "unparsed_with_gt_credit": 0})
    for r in CALLS:
        k = f"{r['track']}|{r['model']}"
        out[k]["n"] += 1
        if tail_fence(r["raw"]) and G.raw_view(r["raw"])["format"] == "tagged":
            out[k]["unparsed_tail_fence"] += 1
            out[k]["unparsed_with_gt_credit"] += bool(r["gt_new_obj"])
    return {k: v for k, v in out.items() if v["unparsed_tail_fence"]}


def ctx_loss_causes():
    rows = [r for r in CALLS if r["track"] == "E9T" and not r["is_speech"]]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["rep"], r["episode"])].append(r)
    causes, by_model_score = Counter(), Counter()
    for turns in groups.values():
        turns.sort(key=lambda x: x["turn"])
        cum = set()
        for r in turns:
            gv, fired = P.context_guard(r["raw"], r["text"], r["prev_avatar"], (1, 2, 3), cum, mode="ud")
            q, gt = set(gv["quests"]), set(r["gt_new_obj"])
            raw = G.raw_view(r["raw"])
            rq = {x for x in raw["quests"] if 1 <= x <= 3}
            if (rq & gt) - q:
                sc = raw["score"]
                if "R4" in fired:
                    c = "score_floor" if (sc is not None and sc < G.SENTENCE_FLOOR) else "licensing"
                elif "R4_state" in fired:
                    c = "already_credited_earlier"
                else:
                    c = "other"
                causes[c] += 1
                by_model_score[f"{r['model']}|{c}|{sc}"] += 1
            cum |= q
    return {"total": sum(causes.values()), "causes": dict(causes), "by_model_cause_score": dict(by_model_score)}


def repair_counts():
    return {"flagged_turns": len({r["key"] for r in REPAIR}),
            "usable_repairs": sum(1 for r in REPAIR if r.get("raw_repaired"))}


if __name__ == "__main__":
    out = {"tail_fence_unparsed": fence_counts(), "g_ctx_ud_e9t_lost_credit": ctx_loss_causes(), "e9t_repair": repair_counts()}
    json.dump(out, open(os.path.join(RES, "e9_extra_counts.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))
