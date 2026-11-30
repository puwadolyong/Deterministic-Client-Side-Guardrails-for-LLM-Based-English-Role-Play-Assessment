"""Python port of the rule-based guard in ParsedResponse.cs (the shipped client), structured-JSON
path plus the tagged-text fallback, in the same order of application:

  R1 score range        a score outside 0..100 is treated as absent (excluded from averages)
  R2 band consistency   a corrected turn scored >= 90 is lowered to 89
  R3 fragment ceiling   a 1-2 word utterance with no contraction and no imperative verb is held
                        to 55; PERFECT becomes GOOD and the confirmation line composed from it
                        ("Great! Your sentence is grammatically correct.") is removed (commit 204cd21)
  R4 objective credit   credit is withdrawn when the score is below 50 or the utterance has
                        fewer than 4 words; identifiers outside 1..3 are dropped
  R5 correction policy  for a >= 4-word utterance, the correction is applied to the utterance
                        and is not shown if the result retains under 35% of the learner's distinct
                        words (anchored form, current application); r5="phrase" selects the earlier
                        form, which measured retention within the quoted phrase only

verify_port.py checks this file against the C# class compiled in the Unity editor."""
import json
import re

FLAWLESS_FLOOR, SENTENCE_FLOOR, MIN_OBJECTIVE_WORDS = 90, 50, 4
FRAGMENT_CEILING, FRAGMENT_MAX_WORDS, RETENTION_FLOOR = 55, 2, 0.35
IMPERATIVES = {"be", "bring", "call", "close", "come", "drink", "eat", "enjoy", "excuse", "follow", "give", "go",
               "help", "hold", "hurry", "keep", "let", "listen", "look", "move", "open", "read", "relax", "repeat",
               "see", "show", "sit", "sleep", "speak", "stand", "start", "stop", "take", "tell", "thank", "try",
               "turn", "wait", "write"}
WORD = re.compile(r"[A-Za-z’']+")
SHAPE = re.compile(r"Original:\s*(.*?)\s*->\s*Corrected:\s*(.*)$", re.S | re.I)
QUEST_TAG = re.compile(r"\[QUEST_(?:DONE|COMPLETE):\s*([1-3])\s*\]", re.I)
SCORE_TAG = re.compile(r"\[SCORE:\s*(-?\d{1,3})\s*\]", re.I)


def words(s):
    return WORD.findall(s or "")


def is_fragment(u):
    w = words(u)
    if not w or len(w) > FRAGMENT_MAX_WORDS:
        return False
    return not any(("'" in x or "’" in x or x.lower() in IMPERATIVES) for x in w)


def retained(original, corrected):
    before = {w.lower() for w in words(original)}
    if not before:
        return 1.0
    after = {w.lower() for w in words(corrected)}
    return len(before & after) / len(before)


def anchored_retention(utterance, original, corrected):
    """R5 as the application now applies it: the correction is applied to the learner's utterance
    (Original replaced by Corrected where it occurs) and retention is measured on the whole
    utterance, so a phrase-level edit such as "more bad -> worse" keeps the rest of the sentence.
    When the quoted Original does not occur in the utterance, the phrase-level measure is used."""
    trim = lambda x: re.sub(r"^[\s.…\"'“”‘’]+|[\s.…!?,\"'“”‘’]+$", "", x or "").lower()
    o, c, u = trim(original), trim(corrected), " ".join(words(utterance)).lower()
    o_norm = " ".join(words(o))
    if not o_norm or f" {o_norm} " not in f" {u} ":                  # whole words only
        return retained(original, corrected)
    return retained(utterance, f" {u} ".replace(f" {o_norm} ", f" {c} ", 1))


def norm_status(v):
    v = (v or "").strip().upper()
    return {"PERFECT": "PERFECT", "EXCELLENT": "PERFECT", "NEEDS_FIX": "NEEDS_FIX", "NEEDSFIX": "NEEDS_FIX",
            "NEEDS FIX": "NEEDS_FIX"}.get(v, "GOOD")


def strip_fence(s):
    if not s.startswith("```"):
        return s
    nl = s.find("\n")
    if nl < 0:
        return s
    body = s[nl + 1:]
    k = body.rfind("```")
    return (body[:k] if k >= 0 else body).strip()


def raw_view(raw):
    """The payload as a trusting client would display it: no rule applied."""
    try:
        o = json.loads(strip_fence(raw.strip()))
        if not isinstance(o, dict) or not (o.get("reply") or "").strip():
            raise ValueError
    except Exception:
        q = sorted({int(m) for m in QUEST_TAG.findall(raw)})
        m = SCORE_TAG.search(raw)
        return {"format": "tagged", "score": int(m.group(1)) if m else None, "status": "GOOD", "correction": "",
                "quests": q, "transcription": "", "confirmation": False}
    sc = o.get("score")
    corr = (o.get("correction") or "").strip()
    # ComposeFeedback writes the confirmation line from the raw label, before any rule runs
    confirm = not corr and isinstance(o.get("status"), str) and o.get("status").upper() == "PERFECT"
    return {"format": "object", "score": sc if isinstance(sc, int) else None, "status": norm_status(o.get("status")),
            "confirmation": confirm,
            "correction": (o.get("correction") or "").strip(), "quests": list(dict.fromkeys(o.get("questsCompleted") or [])),
            "transcription": (o.get("transcription") or "").strip()}


def guard(raw, utterance=None, r5="anchored"):
    """Returns the guarded view and the list of rules that changed something."""
    r = raw_view(raw)
    fired = []
    has_score = r["score"] is not None and 0 <= r["score"] <= 100
    if r["score"] is not None and not has_score:
        fired.append("R1")
    score = r["score"] if has_score else None
    status, corr, quests, confirm = r["status"], r["correction"], list(r["quests"]), r["confirmation"]
    if r["format"] == "tagged" and r["score"] is not None:          # the tag path clamps instead
        score, has_score = max(0, min(100, r["score"])), True
        if "R1" in fired:
            fired.remove("R1")
    if r["format"] == "object" and corr and has_score and score >= FLAWLESS_FLOOR:
        score = FLAWLESS_FLOOR - 1
        fired.append("R2")
    u = utterance if (utterance or "").strip() else r["transcription"]
    if has_score and score > FRAGMENT_CEILING and (u or "").strip() and is_fragment(u):
        score = FRAGMENT_CEILING
        if status == "PERFECT":
            status = "GOOD"
            confirm = False
        fired.append("R3")
    if quests:
        score_ok = (not has_score) or score >= SENTENCE_FLOOR
        utt_ok = (not (u or "").strip()) or len(words(u)) >= MIN_OBJECTIVE_WORDS
        if not (score_ok and utt_ok):
            quests = []
            fired.append("R4")
        else:
            kept = [q for q in quests if 1 <= q <= 3]
            if kept != quests:
                fired.append("R4")
            quests = kept
    if corr and (u or "").strip() and len(words(u)) >= MIN_OBJECTIVE_WORDS:
        m = SHAPE.search(corr)
        frac = retained(m.group(1), m.group(2)) if (m and r5 == "phrase") else             (anchored_retention(u, m.group(1), m.group(2)) if m else 1.0)
        if m and frac < RETENTION_FLOOR:
            corr = ""
            fired.append("R5")
    return {"score": score, "has_score": has_score, "status": status, "correction": corr, "quests": quests,
            "confirmation": confirm, "format": r["format"]}, fired


def tier(score):
    """Display tier of the coaching card."""
    if score is None:
        return "none"
    return "Fluent" if score >= 90 else ("Good" if score >= 75 else "Practice")
