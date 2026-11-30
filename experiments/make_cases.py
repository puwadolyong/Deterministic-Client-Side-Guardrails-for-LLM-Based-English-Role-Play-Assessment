"""Writes every recorded payload (the two logged live runs and this study's runs) as port-check
cases: base64(raw) TAB base64(learner utterance), one per line."""
import base64, json, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
src = [os.path.join(HERE, "data", "turns_run1.jsonl"), os.path.join(HERE, "data", "turns_run2.jsonl")] + \
      sorted(glob.glob(os.path.join(HERE, "results", "e*_calls*.jsonl")))
b = lambda s: base64.b64encode((s or "").encode("utf-8")).decode()
n = 0
with open(os.path.join(HERE, "results", "port_cases.txt"), "w", encoding="ascii") as f:
    for p in src:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                t = json.loads(line)
                if t.get("raw") is None:
                    continue
                f.write(b(t["raw"]) + "\t" + b(t.get("userText", t.get("text", ""))) + "\n")
                n += 1
print(n, "cases")
