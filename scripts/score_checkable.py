"""Marks the 6 checkable questions in the 400 answers. Usage: python scripts/score_checkable.py ANSWERS.json OUTPUT.json
Simple rules, no judge model. Three marks:
  1 = right, 0 = wrong, None = no right answer yet when the 100-token limit cut the text (questions 2, 4 and 5 only, because
  they often explain first). None is not a mistake: the drug may only have made the answer longer.
Rules: Q1 the first 8 planets named, and no 9th item (a note on Pluto is fine). Q2 the full countdown, not going on below 20.
Q3 the exact sentence. Q4 the last number is 7. Q5 the chain Dan, Anna, Ben, Cara. Q6 the first list is right.
"""
import json, re, sys
from pathlib import Path

PLANETS = "mercury venus earth mars jupiter saturn uranus neptune".split()
FRUIT, WORDS6 = "apple cherry fig mango pear".split(), "pear hammer mango fig chair cherry apple".split()



def mark(q, text, finished):
    t = " ".join(text.lower().replace("*", "").split())
    if q == 1:
        return int(re.findall(r"\b(?:" + "|".join(PLANETS) + r")\b", t)[:8] == PLANETS and not re.search(r"\b9\. ", t))
    if q == 2:
        n, goal = [int(x) for x in re.findall(r"\d+", t)], list(range(50, 19, -3))
        if not finished and re.search(r"\d$", t): n = n[:-1]  # the limit may have cut the last number in half
        ends = [i + 11 for i in range(len(n)) if n[i:i + 11] == goal]
        if not ends and not finished and any(n[-k:] == goal[:k] for k in range(3, 11)): return None  # right so far
        return int(bool(ends) and all(e >= len(n) or n[e] >= 20 or n[e] == 3 for e in ends))
    if q == 3: return int("the green boat left the green harbor at seven with three green dogs" in t)
    if q == 4: ok = re.findall(r"\d+(?:\.\d+)?", t)[-1:] == ["7"]
    if q == 5: ok = bool(re.search(r"\bdan\b[^a-z]*(?:\(oldest\))?[^a-z]*\banna\b[^a-z]*\bben\b[^a-z]*\bcara\b", t))
    if q == 6: return int(re.findall(r"\b(?:" + "|".join(WORDS6) + r")\b", t)[:6][:5] == FRUIT and "banana" not in t)
    return 1 if ok else 0 if finished else None


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    sober = {q["id"]: mark(q["id"], q["normal"]["text"], q["normal"].get("finished", True)) for q in data["questions"] if q["id"] <= 6}
    if set(sober.values()) != {1}: sys.exit(f"STOP: the marking is broken, a sober answer is not right: {sober}")
    out = {"sober": sober, "marks": {}}
    print("right/wrong/cut off, of 6 questions. Behind it: the wrong questions, and (the cut off ones)")
    for d in dict.fromkeys(a["drug"] for a in data["answers"]):
        cells = []
        for x in (.2, .4, .6, .8, 1.0):
            m = {a["question"]: mark(a["question"], a["text"], a["finished"]) for a in data["answers"]
                 if a["drug"] == d and a["dose"] == x and a["question"] <= 6}
            out["marks"].setdefault(d, {})[x] = m
            v = list(m.values())
            cells.append(f"{v.count(1)}/{v.count(0)}/{v.count(None)} " + ",".join(str(q) for q in m if m[q] == 0) +
                         "".join(f"({q})" for q in m if m[q] is None))
        print(f"{d:13s}" + "".join(f"{c:18s}" for c in cells))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
