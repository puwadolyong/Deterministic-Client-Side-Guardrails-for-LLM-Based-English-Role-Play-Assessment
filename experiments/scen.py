"""Scenario personas and objectives, parsed from the application's BuiltInScenarios.cs."""
import os
import re

# the application's scenario file at commit 204cd21, when E1 and E2 were run
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshot", "BuiltInScenarios_204cd21.cs")
LIT = re.compile(r'"((?:[^"\\]|\\.)*)"')


def load():
    src = open(SRC, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"case PracticeScenario\.(\w+):(.*?)(?=case PracticeScenario\.|\Z)", src, re.S):
        name, body = m.group(1), m.group(2)
        pm = re.search(r'Persona\s*=\s*"((?:[^"\\]|\\.)*)"', body)
        quests = []
        for q in re.finditer(r"new ScenarioQuestDefinition\((.*?)\)\s*[,}]", body, re.S):
            s = LIT.findall(q.group(1))
            hint = re.sub(r"^e\.g\.\s*'(.*)'$", r"\1", s[1].strip())
            quests.append({"title": s[0], "hint": hint, "rule": s[-1]})
        if pm:
            out[name] = {"persona": pm.group(1).replace('\\"', '"'), "quests": quests}
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for k, v in load().items():
        for i, q in enumerate(v["quests"], 1):
            print(k, i, "|", q["hint"], "|", q["rule"])
