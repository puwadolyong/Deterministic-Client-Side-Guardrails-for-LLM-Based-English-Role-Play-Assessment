"""Compares guard.py with the shipped C# ParsedResponse.Parse on every recorded payload
(results/port_cs.csv is written by the class itself, run inside the Unity editor at the commit named
below). Fields compared: displayed score, status, presence of a correction, objectives credited, and
presence of the PERFECT confirmation line ("Great! Your sentence is grammatically correct.")."""
import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G
HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = "204cd21"                      # Unity repository HEAD when port_cs.csv was written
cases = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "results", "port_cases.txt"))]
cs = [l.rstrip("\n").split(",") for l in open(os.path.join(HERE, "results", "port_cs.csv"))]
assert len(cases) == len(cs)
d = lambda s: base64.b64decode(s).decode("utf-8")
bad = 0
for (raw, utt), row in zip(cases, cs):
    g, _ = G.guard(d(raw), d(utt) or None)
    mine = ["" if g["score"] is None else str(g["score"]), g["status"], "1" if g["correction"] else "0",
            ";".join(map(str, sorted(g["quests"]) if g["format"] == "tagged" else g["quests"])),
            "1" if g["confirmation"] else "0"]
    if mine != row[1:]:
        bad += 1
        print("MISMATCH", row, mine)
msg = (f"{len(cs)} payloads, {bad} mismatches (commit {COMMIT}; fields: score, status, correction present, "
       f"objectives, confirmation line)")
print(msg)
open(os.path.join(HERE, "results", "port_check.txt"), "w").write(msg + "\n")
