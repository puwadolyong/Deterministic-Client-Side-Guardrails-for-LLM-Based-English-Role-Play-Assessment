"""Deterministic local post-processing policies compared in the revised manuscript:

  1. simple_filter     (G_simple) Minimal payload-internal rubric filter (R1 score range, R2 band
                                  consistency, R4 score floor s >= 50 and ID range 1..max_obj; no
                                  utterance-length heuristics, no fragment cap, no R5 filter).
  2. shipped_guard     (G_word)   The shipped client guard (Algorithm 1, commit 204cd21): R1-R5
                                  with the 2-word fragment proxy, 4-word objective cutoff, and
                                  frozen anchored R5 (tau = 0.35).
  3. finite_verb_guard (G_verb)   Replaces the word-count proxies in R3 and R4 with an explicit
                                  finite-verb / imperative / verbal-contraction predicate, tested
                                  in two runtimes: Universal Dependencies parsing (spaCy
                                  en_core_web_sm, mode="ud") and a zero-dependency lexical/
                                  morphological analyzer (mode="lex"). R5 remains frozen at 0.35.
  4. context_guard     (G_ctx)    Extends G_verb with dialogue-state objective gating
                                  (Q intersect (Q_avail \\ Q_done)), licensing of contextually
                                  complete elliptical replies after a direct avatar question, and
                                  suppression of hidden R5 replacements that reappear identically
                                  in betterPhrasing.
"""
import json
import re
import guard as G

_NLP = None

AUX_FINITE = {
    "am", "is", "are", "was", "were",
    "do", "does", "did",
    "have", "has", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
}

PRON_SUBJ = {"i", "you", "we", "they", "he", "she", "it", "there", "here", "that", "this", "who", "what"}

VERBAL_CONTRACTIONS_S = {
    "it's", "that's", "what's", "there's", "here's", "he's", "she's",
    "who's", "where's", "how's", "when's", "why's", "let's",
}

VERBAL_CONTRACTION_SUFFIXES = ("n't", "'m", "'re", "'ve", "'ll", "'d")

# Expanded clause-initial imperative / request verbs common in L2 role-play tasks
IMPERATIVE_LEX = set(G.IMPERATIVES) | {
    "add", "ask", "book", "cancel", "change", "charge", "check", "choose", "confirm",
    "count", "describe", "explain", "fill", "find", "fix", "get", "hand", "include",
    "make", "pack", "pass", "pay", "pick", "place", "print", "put", "recommend",
    "refund", "reserve", "return", "ring", "save", "send", "serve", "share", "sign",
    "spell", "split", "suggest", "switch", "taste", "transfer", "upgrade", "use",
    "wash", "wrap",
}

IRREGULAR_FINITE = {
    "went", "came", "saw", "took", "made", "got", "gave", "told", "said", "felt",
    "hurt", "left", "lost", "paid", "bought", "brought", "thought", "kept", "meant",
    "found", "heard", "held", "knew", "met", "put", "ran", "sat", "sent", "slept",
    "spoke", "spent", "stood", "understood", "woke", "wore", "wrote", "ate", "drank",
    "broke", "chose", "drove", "fell", "flew", "forgot", "grew",
}

COMMON_BASE_VERBS = IMPERATIVE_LEX | {
    "accept", "ache", "agree", "arrive", "believe", "belong", "cough", "cost",
    "cough", "decide", "depend", "dislike", "expect", "feel", "finish", "fit",
    "forget", "happen", "hate", "hear", "hope", "hurt", "intend", "know", "last",
    "learn", "leave", "like", "live", "love", "matter", "mean", "mind", "miss",
    "need", "notice", "order", "own", "plan", "prefer", "prepare", "promise",
    "realize", "recognize", "remember", "seem", "smell", "sound", "stay", "study",
    "suppose", "travel", "understand", "visit", "want", "wish", "work", "worry",
}

DETERMINERS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her",
    "its", "our", "their", "no", "any", "some", "each", "every", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten",
}

POLITE_FILLERS = {"please", "thanks", "thank", "you", "excuse", "me", "sorry", "hi", "hello", "hey", "yes", "no", "okay", "ok", "well", "um", "uh"}


def get_nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["ner"])
    return _NLP


def _norm_apos(w):
    return w.lower().replace("’", "'")


def has_verbal_contraction(tokens_norm):
    for t in tokens_norm:
        if t in VERBAL_CONTRACTIONS_S:
            return True
        if any(t.endswith(suf) and len(t) > len(suf) for suf in VERBAL_CONTRACTION_SUFFIXES):
            return True
    return False


def has_finite_verb_lex(utterance):
    """Zero-dependency lexical/morphological check for a finite clause or imperative."""
    raw_toks = G.words(utterance)
    if not raw_toks:
        return False
    toks = [_norm_apos(w) for w in raw_toks]

    if has_verbal_contraction(toks):
        return True
    if any(t in AUX_FINITE or t in IRREGULAR_FINITE for t in toks):
        return True

    # Strip leading polite discourse markers ("Please recommend something", "Excuse me, stop here")
    i = 0
    while i < len(toks) and toks[i] in {"please", "hi", "hello", "hey", "ok", "okay", "well"}:
        i += 1
    if i < len(toks):
        first = toks[i]
        # Imperative at clause start (excluding fixed formula "thank you" when checking task clauses?
        # Note: rubric treats bare "thank you" as formulaic, whereas "Recommend something?" or "Stop here" is imperative)
        if first in IMPERATIVE_LEX and first not in {"thank"}:
            # Ensure not preceded by a determiner and not a bare noun compound like "return ticket"
            if len(toks) - i == 1 or toks[i + 1] not in {"ticket", "flight", "room", "card", "number", "form", "bag"}:
                return True

    # Subject + base/inflected verb pattern
    for idx, t in enumerate(toks):
        prev = toks[idx - 1] if idx > 0 else ""
        if prev in {"i", "you", "we", "they", "who"} and t in COMMON_BASE_VERBS:
            return True
        # Regular past -ed verb (not immediately after determiner as prenominal adjective followed by noun)
        if len(t) > 4 and t.endswith("ed") and t not in {"iced", "fried", "grilled", "boiled", "baked", "bottled", "canned", "mixed", "used", "tired", "worried", "interested", "crowded"}:
            if prev not in DETERMINERS:
                return True
        # 3sg -s finite verb: e.g. "It hurts", "My head aches", "She loves Canada"
        if idx > 0 and prev not in DETERMINERS and prev not in {"to"}:
            if t.endswith("ies") and len(t) > 4 and (t[:-3] + "y") in COMMON_BASE_VERBS:
                return True
            if t.endswith("es") and len(t) > 3 and (t[:-2] in COMMON_BASE_VERBS or t[:-1] in COMMON_BASE_VERBS):
                return True
            if t.endswith("s") and not t.endswith("ss") and len(t) > 3 and t[:-1] in COMMON_BASE_VERBS:
                return True
    return False


def has_finite_verb_ud(utterance):
    """Universal Dependencies finite-verb / imperative check via spaCy en_core_web_sm."""
    text = (utterance or "").strip()
    if not text:
        return False
    raw_toks = [_norm_apos(w) for w in G.words(text)]
    if not raw_toks:
        return False
    if has_verbal_contraction(raw_toks):
        return True

    doc = get_nlp()(text)
    for tok in doc:
        # Explicit UD finite verb or auxiliary (excludes possessive PART "'s")
        if tok.pos_ in ("VERB", "AUX") and "Fin" in tok.morph.get("VerbForm"):
            return True
        # Modal auxiliary MD
        if tok.tag_ == "MD":
            return True
        # Root verb in VBP/VBZ/VBD
        if tok.tag_ in ("VBP", "VBZ", "VBD") and tok.pos_ in ("VERB", "AUX"):
            return True
        # Clause-initial imperative VB (excluding to-infinitive fragments such as "To go, please.")
        if tok.tag_ == "VB" and tok.dep_ in ("ROOT", "conj", "parataxis"):
            has_to = any(c.lower_ == "to" and c.dep_ in ("aux", "mark") for c in tok.children) or (
                tok.i > 0 and doc[tok.i - 1].lower_ == "to"
            )
            if not has_to:
                return True

    # Short 2-word POS-ambiguous imperatives/3sg clauses where small statistical taggers occasionally noun-tag
    # sentence-initial verbs without punctuation (e.g., "Recommend something?", "It hurts.")
    if len(raw_toks) <= 3:
        first = raw_toks[0]
        if first in IMPERATIVE_LEX and first not in {"thank"}:
            if len(raw_toks) == 1 or raw_toks[1] not in {"ticket", "flight", "room", "card", "number", "form"}:
                return True
        if len(raw_toks) >= 2 and raw_toks[0] in {"it", "he", "she", "that", "this"}:
            sec = raw_toks[1]
            if sec.endswith("s") and sec[:-1] in COMMON_BASE_VERBS:
                return True
    return False


def has_finite_verb(utterance, mode="ud"):
    return has_finite_verb_ud(utterance) if mode == "ud" else has_finite_verb_lex(utterance)


def is_elliptical_reply_licensed(utterance, prev_avatar_turn):
    """True when the avatar's immediately preceding turn asks a direct question and the learner
    supplies a multi-word or polarity+content elliptical answer (e.g., 'To go, please.' after
    'For here or to go?', or 'Five nights at Grand Hotel' after 'How long will you be staying?')."""
    prev = (prev_avatar_turn or "").strip()
    if "?" not in prev:
        return False
    toks = [_norm_apos(w) for w in G.words(utterance)]
    if len(toks) < 2:
        return False
    # Exclude bare 1-content-word topic labels ("Wifi", "Receipt?") unless accompanied by communicative framing
    content = [t for t in toks if t not in {"please", "thanks", "thank", "you", "um", "uh"}]
    if len(content) >= 2:
        return True
    if toks[0] in {"yes", "no", "sure", "okay", "ok", "for", "by", "to", "in", "at", "on", "with", "without"} and len(toks) >= 2:
        return True
    return False


def _parse_full_json(raw):
    try:
        o = json.loads(G.strip_fence((raw or "").strip()))
        if isinstance(o, dict) and (o.get("reply") or "").strip():
            return o
    except Exception:
        pass
    return None


def simple_filter(raw, utterance=None, max_obj=3):
    """Minimal local rubric-aware filter (G_simple): R1 + R2 + R4 score-floor & ID range only."""
    r = G.raw_view(raw)
    fired = []
    has_score = r["score"] is not None and 0 <= r["score"] <= 100
    if r["score"] is not None and not has_score:
        fired.append("R1")
    score = r["score"] if has_score else None
    status, corr, quests, confirm = r["status"], r["correction"], list(r["quests"]), r["confirmation"]
    if r["format"] == "tagged" and r["score"] is not None:
        score, has_score = max(0, min(100, r["score"])), True
        if "R1" in fired:
            fired.remove("R1")
    if r["format"] == "object" and corr and has_score and score >= G.FLAWLESS_FLOOR:
        score = G.FLAWLESS_FLOOR - 1
        fired.append("R2")
    if quests:
        if has_score and score < G.SENTENCE_FLOOR:
            quests = []
            fired.append("R4")
        else:
            kept = [q for q in quests if 1 <= q <= max_obj]
            if kept != quests:
                fired.append("R4")
            quests = kept
    return {
        "score": score, "has_score": has_score, "status": status, "correction": corr,
        "quests": quests, "confirmation": confirm, "format": r["format"],
    }, fired


def finite_verb_guard(raw, utterance=None, mode="ud", tau=G.RETENTION_FLOOR, max_obj=3):
    """Finite-verb / dependency guard (G_verb): R3' and R4' use finite-verb clausal status; R5 frozen at tau."""
    r = G.raw_view(raw)
    fired = []
    has_score = r["score"] is not None and 0 <= r["score"] <= 100
    if r["score"] is not None and not has_score:
        fired.append("R1")
    score = r["score"] if has_score else None
    status, corr, quests, confirm = r["status"], r["correction"], list(r["quests"]), r["confirmation"]
    if r["format"] == "tagged" and r["score"] is not None:
        score, has_score = max(0, min(100, r["score"])), True
        if "R1" in fired:
            fired.remove("R1")
    if r["format"] == "object" and corr and has_score and score >= G.FLAWLESS_FLOOR:
        score = G.FLAWLESS_FLOOR - 1
        fired.append("R2")

    u = utterance if (utterance or "").strip() else r["transcription"]
    has_u = bool((u or "").strip())
    clausal = has_finite_verb(u, mode=mode) if has_u else True

    # R3': verbless ceiling directly operationalizes "a response without a finite verb cannot exceed 55"
    if has_score and score > G.FRAGMENT_CEILING and has_u and not clausal:
        score = G.FRAGMENT_CEILING
        if status == "PERFECT":
            status = "GOOD"
            confirm = False
        fired.append("R3")

    # R4': objective credit requires score >= 50 and a finite clause
    if quests:
        score_ok = (not has_score) or score >= G.SENTENCE_FLOOR
        utt_ok = (not has_u) or clausal
        if not (score_ok and utt_ok):
            quests = []
            fired.append("R4")
        else:
            kept = [q for q in quests if 1 <= q <= max_obj]
            if kept != quests:
                fired.append("R4")
            quests = kept

    # R5: frozen anchored retention threshold on multi-word clausal turns
    if corr and has_u and len(G.words(u)) >= G.MIN_OBJECTIVE_WORDS:
        m = G.SHAPE.search(corr)
        if m and G.anchored_retention(u, m.group(1), m.group(2)) < tau:
            corr = ""
            fired.append("R5")

    return {
        "score": score, "has_score": has_score, "status": status, "correction": corr,
        "quests": quests, "confirmation": confirm, "format": r["format"],
    }, fired


def context_guard(raw, utterance=None, prev_avatar_turn="", active_objectives=(1, 2, 3),
                  completed_objectives=(), mode="ud", tau=G.RETENTION_FLOOR):
    """Context-sensitive dialogue-state policy (G_ctx):
       - Licenses contextually complete elliptical replies after a direct avatar question
       - Filters objectives against active_objectives \\ completed_objectives
       - Suppresses hidden R5 replacement text if it reappears identically in betterPhrasing
    """
    r = G.raw_view(raw)
    obj = _parse_full_json(raw)
    better = ((obj or {}).get("betterPhrasing") or "").strip()
    fired = []
    has_score = r["score"] is not None and 0 <= r["score"] <= 100
    if r["score"] is not None and not has_score:
        fired.append("R1")
    score = r["score"] if has_score else None
    status, corr, quests, confirm = r["status"], r["correction"], list(r["quests"]), r["confirmation"]
    if r["format"] == "tagged" and r["score"] is not None:
        score, has_score = max(0, min(100, r["score"])), True
        if "R1" in fired:
            fired.remove("R1")
    if r["format"] == "object" and corr and has_score and score >= G.FLAWLESS_FLOOR:
        score = G.FLAWLESS_FLOOR - 1
        fired.append("R2")

    u = utterance if (utterance or "").strip() else r["transcription"]
    has_u = bool((u or "").strip())
    clausal = has_finite_verb(u, mode=mode) if has_u else True
    elliptical_ok = is_elliptical_reply_licensed(u, prev_avatar_turn) if has_u else False
    licensed = clausal or elliptical_ok

    if has_score and score > G.FRAGMENT_CEILING and has_u and not licensed:
        score = G.FRAGMENT_CEILING
        if status == "PERFECT":
            status = "GOOD"
            confirm = False
        fired.append("R3")

    avail = set(active_objectives) - set(completed_objectives)
    if quests:
        score_ok = (not has_score) or score >= G.SENTENCE_FLOOR
        utt_ok = (not has_u) or licensed
        if not (score_ok and utt_ok):
            quests = []
            fired.append("R4")
        else:
            kept = [q for q in quests if q in avail]
            if kept != quests:
                fired.append("R4_state")
            quests = kept

    better_suppressed = False
    if corr and has_u and len(G.words(u)) >= G.MIN_OBJECTIVE_WORDS:
        m = G.SHAPE.search(corr)
        if m and G.anchored_retention(u, m.group(1), m.group(2)) < tau:
            hidden_rhs = " ".join(w.lower() for w in G.words(m.group(2)))
            corr = ""
            fired.append("R5")
            if better and " ".join(w.lower() for w in G.words(better)) == hidden_rhs:
                better = ""
                better_suppressed = True

    return {
        "score": score, "has_score": has_score, "status": status, "correction": corr,
        "betterPhrasing": better, "better_suppressed": better_suppressed,
        "quests": quests, "confirmation": confirm, "format": r["format"],
    }, fired
