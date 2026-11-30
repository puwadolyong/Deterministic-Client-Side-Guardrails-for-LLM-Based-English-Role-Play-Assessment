"""Shared pieces for the latency experiments: paths, the on-device voice, the production
sentence chunker (a line-for-line port of SpeechChunker.cs), the scenario library, and the
production coaching prompt / response schema (ports of CoachPrompt.cs and CoachTurnSchema)."""
import json
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KOKORO_DIR = os.environ.get("KOKORO_DIR", "")          # only needed for the on-device voice helpers
SCENARIOS_CS = os.path.join(HERE, "snapshot", "BuiltInScenarios_204cd21.cs")
TURN_LOGS = [os.path.join(HERE, "data", "turns_run1.jsonl"), os.path.join(HERE, "data", "turns_run2.jsonl")]
KEY_FILE = os.path.join(HERE, "gemini.key")             # git-ignored; or set GEMINI_API_KEY


def api_key():
    """The Gemini API key, from GEMINI_API_KEY or from a git-ignored gemini.key next to this file."""
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k.strip()
    return open(KEY_FILE, encoding="utf-8").read().strip()


RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

MODEL = "gemini-3.6-flash"          # GeminiProxy.DefaultModel
TEMPERATURE = 0.9                   # GeminiProxy.Temperature
MAX_OUTPUT_TOKENS = 800
VOICE_SID, VOICE_SPEED, THREADS = 0, 1.05, 4   # GeminiAvatarController defaults


# ---------------------------------------------------------------- on-device voice
def load_tts(threads=THREADS):
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=os.path.join(KOKORO_DIR, "model.onnx"),
                voices=os.path.join(KOKORO_DIR, "voices.bin"),
                tokens=os.path.join(KOKORO_DIR, "tokens.txt"),
                data_dir=os.path.join(KOKORO_DIR, "espeak-ng-data"),
            ),
            num_threads=threads,
            provider="cpu",
        ),
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(cfg)


def synth(tts, text, sid=VOICE_SID, speed=VOICE_SPEED):
    """Returns (samples float32, sample_rate, wall-clock synthesis ms)."""
    t0 = time.perf_counter()
    audio = tts.generate(text, sid=sid, speed=speed)
    ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(audio.samples, dtype=np.float32), audio.sample_rate, ms


# ---------------------------------------------------------------- SpeechChunker.cs port
SPOKEN_MS_PER_CHAR = 52.0
SYNTH_FIXED_MS = 220.0
SYNTH_MS_PER_CHAR = 18.8
SAFETY = 1.3
_SENT_END = re.compile(r"(?<=[.!?])\s+")
_ABBR = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "mt.", "vs.", "etc.", "e.g.", "i.e.", "a.m.", "p.m.", "no."}


def sentences(text):
    out, pending = [], ""
    for piece in _SENT_END.split(text.strip()):
        if not piece:
            continue
        pending = piece if not pending else pending + " " + piece
        last = pending.rsplit(" ", 1)[-1].lower()
        if last not in _ABBR:
            out.append(pending)
            pending = ""
    if pending:
        out.append(pending)
    return out


def covers(playing, nxt):
    return len(playing) * SPOKEN_MS_PER_CHAR >= (SYNTH_FIXED_MS + len(nxt) * SYNTH_MS_PER_CHAR) * SAFETY


def adaptive_chunks(text):
    s = sentences(text)
    if not s:
        return []
    chunks, cur = [], s[0]
    for nxt in s[1:]:
        if covers(cur, nxt):
            chunks.append(cur)
            cur = nxt
        else:
            cur = cur + " " + nxt
    chunks.append(cur)
    return chunks


def schedule(chunk_stats):
    """chunk_stats: list of (synth_ms, audio_ms) in playback order, synthesised one after
    another on a single worker while earlier chunks play. Returns time to first audio, total
    silent gap after playback started, number of gaps > 20 ms, and completion time (ms)."""
    ready, t = [], 0.0
    for s, _ in chunk_stats:
        t += s
        ready.append(t)
    start = ready[0]
    play_end = start + chunk_stats[0][1]
    gap_total, gaps = 0.0, 0
    for i in range(1, len(chunk_stats)):
        begin = max(ready[i], play_end)
        gap = begin - play_end
        if gap > 20.0:
            gaps += 1
        gap_total += max(0.0, gap)
        play_end = begin + chunk_stats[i][1]
    return start, gap_total, gaps, play_end


# ---------------------------------------------------------------- data
def load_turns():
    turns = []
    for path in TURN_LOGS:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    turns.append(json.loads(line))
    return turns


def reply_of(raw):
    try:
        return json.loads(raw).get("reply", "") or ""
    except Exception:
        m = re.search(r"\[SPOKEN\](.*?)\[/SPOKEN\]", raw, re.S)
        return m.group(1).strip() if m else ""


def load_scenarios():
    """Persona and objective evaluation rules per scenario, parsed from BuiltInScenarios.cs."""
    src = open(SCENARIOS_CS, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"case PracticeScenario\.(\w+):(.*?)(?=case PracticeScenario\.|\Z)", src, re.S):
        name, body = m.group(1), m.group(2)
        pm = re.search(r'Persona\s*=\s*"((?:[^"\\]|\\.)*)"', body)
        rules = []
        for q in re.finditer(r"new ScenarioQuestDefinition\((.*?)\)\s*[,}]", body, re.S):
            strs = re.findall(r'"((?:[^"\\]|\\.)*)"', q.group(1))
            if len(strs) >= 4:
                rules.append(strs[3])
        if pm:
            out[name] = {"persona": pm.group(1), "rules": rules}
    return out


# ---------------------------------------------------------------- CoachPrompt.cs port
OBJECTIVE_RULES = (
    "QUEST EVALUATION RULES:\n"
    "- List a quest number in questsCompleted only when the user actually accomplished that objective with an understandable sentence.\n"
    "- A bare keyword or fragment does not complete an objective even when the topic matches: \"total price\" is not asking for the total, it is naming a subject. The learner is here to practise saying the whole thing.\n"
    "- An objective also does not count when it makes no sense at this point in the conversation - asking the total before ordering anything, for instance.\n"
    "- Be encouraging and friendly in your reply, but do not hand out objectives that were not earned.\n\n")


def coach_prompt(persona, rules, explain_in_thai=True):
    objectives = ""
    if rules:
        objectives = "SCENARIO QUEST OBJECTIVES TO EVALUATE:\n" + "".join(
            f"- Quest {i + 1}: {r}\n" for i, r in enumerate(rules)) + "\n" + OBJECTIVE_RULES
    thai = ("IMPORTANT: Write all feedback in clear, simple English, with no emojis. The one exception is the tipThai field, which is written in Thai.\n\n"
            if explain_in_thai else
            "IMPORTANT: Write ALL feedback in clear, simple English (Simple English only, no Thai text, no emojis).\n\n")
    with open(os.path.join(HERE, "coach_prompt_body.txt"), encoding="utf-8") as f:
        body = f.read()
    if explain_in_thai:
        body = body.replace("{TIPTHAI}", "- tipThai: the same explanation as tip, written in natural Thai for a Thai first-language learner.\n")
    else:
        body = body.replace("{TIPTHAI}", "- tipThai: leave this an empty string.\n")
    return persona + "\n\n" + objectives + thai + body


SCHEMA = {
    "type": "object",
    "properties": {
        "transcription": {"type": "string"}, "score": {"type": "integer"},
        "status": {"type": "string", "enum": ["PERFECT", "GOOD", "NEEDS_FIX"]},
        "correction": {"type": "string"}, "tip": {"type": "string"}, "betterPhrasing": {"type": "string"},
        "pronunciation": {"type": "string"}, "tipThai": {"type": "string"}, "reply": {"type": "string"},
        "emotion": {"type": "string", "enum": ["neutral", "happy", "sad", "angry", "surprised", "fear", "disgust", "thinking"]},
        "emotionIntensity": {"type": "integer"},
        "questsCompleted": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["score", "status", "reply", "emotion"],
    "propertyOrdering": ["transcription", "score", "status", "correction", "pronunciation", "tip", "tipThai",
                         "betterPhrasing", "reply", "emotion", "emotionIntensity", "questsCompleted"],
}
VOICE_INSTRUCTION = ("Listen to my spoken English in this audio. Transcribe it, coach it, reply in character, and list any "
                     "quest objectives I accomplished. If you cannot hear any actual speech in the audio, return an empty "
                     "transcription rather than guessing at what I might have said.")
