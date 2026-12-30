"""Opens the blind reading of the Echo test and applies the rule written in docs/candidates.md before the run.

Usage: python scripts/echo_analysis.py FOLDER READER1.json READER2.json
A reader file is a list of {"id", "strange" 0-3, "broken" 0-3}. The two readers are averaged.
"""
import json, math, sys
from pathlib import Path


SCREENED = tuple(f"self1 {i}" for i in (1, 2, 4, 5, 8, 13))  # Echo was picked partly on these


def sign_test(wins, losses):
    """One-sided: chance of at least this many wins if Echo and control were the same. Ties are left out."""
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.0


def one_to_one(answers, limit=1.5):
    """Pairs (Echo, control) of one question that are each other's nearest in KL, at most `limit` apart.
    No answer is used twice. With reuse, a useless drug would pass about 10% of the time instead of 5% (review 023)."""
    good, groups, pairs = lambda k: k is not None and 0 < k < math.inf, {}, []
    for i, a in enumerate(answers):
        if a["question"].startswith("self") and good(a["kl"]):
            groups.setdefault(a["question"], ([], []))[a["control"]].append(i)
    def gap(i, j):
        a, b = answers[i]["kl"], answers[j]["kl"]
        return max(a, b) / min(a, b)
    far = lambda x, y: x > y * (1 + 1e-9)  # equally near answers make no pair
    for echo, control in groups.values():
        for i in echo:
            for j in control:
                if gap(i, j) <= limit and all(far(gap(i, k), gap(i, j)) for k in control if k != j) and all(
                        far(gap(k, j), gap(i, j)) for k in echo if k != i):
                    pairs.append((i, j))
    return pairs


def check_reader(reader, ids):
    if any(type(r["id"]) is not int for r in reader) or sorted(r["id"] for r in reader) != sorted(ids):
        raise ValueError("a reader skipped or repeated an id")
    if any(type(r[f]) is not int or not 0 <= r[f] <= 3 for r in reader for f in ("strange", "broken")):
        raise ValueError("a score is not a whole number from 0 to 3")


def analyse(answers, key, readers, skip=()):
    if len(readers) != 2: raise ValueError("two readers are needed")
    for reader in readers: check_reader(reader, [k["id"] for k in key])
    by = [{r["id"]: r for r in reader} for reader in readers]
    score = {k["answer"]: {f: sum(b[k["id"]][f] for b in by) / len(by) for f in ("strange", "broken")} for k in key}
    table = {}
    for i, a in enumerate(answers):
        if a["question"].startswith("self"):
            t = table.setdefault((a["c"], a["control"]), {"strange": 0, "broken": 0, "kl": 0, "repeats": 0, "n": 0})
            for f in ("strange", "broken"): t[f] += score[i][f]
            for f in ("kl", "repeats"): t[f] += a[f]
            t["n"] += 1
    table = {k: {f: (v if f == "n" else v / t["n"]) for f, v in t.items()} for k, t in table.items()}
    diffs = {}  # one number per question: mean of (Echo - control) over its allowed pairs
    for i, j in one_to_one(answers):
        if answers[i]["question"] not in skip and max(score[i]["broken"], score[j]["broken"]) <= 1:
            diffs.setdefault(answers[i]["question"], []).append(score[i]["strange"] - score[j]["strange"])
    mean = {q: sum(d) / len(d) for q, d in diffs.items()}
    wins, losses = sum(d > 0 for d in mean.values()), sum(d < 0 for d in mean.values())
    p = sign_test(wins, losses)
    return {"table": table, "questions_compared": len(mean), "wins": wins, "losses": losses, "ties": len(mean) - wins - losses,
            "p_one_sided": p, "mean_difference": sum(mean.values()) / len(mean) if mean else None,
            "passes": len(mean) >= 12 and p < 0.05, "score": score, "per_question": mean}


if __name__ == "__main__":
    d = Path(sys.argv[1])
    if len(sys.argv) != 4 or Path(sys.argv[2]).samefile(sys.argv[3]): sys.exit("STOP: two different reader files are needed")
    load = lambda p: json.loads(Path(p).read_text())
    data = load(d / "answers.json"), load(d / "key.json"), [load(p) for p in sys.argv[2:]]
    r = analyse(*data)
    for (c, control), t in sorted(r["table"].items()): print(f"c={c} {'control' if control else 'Echo   '}", {k: round(v, 2) for k, v in t.items()})
    normal = [v for k, v in r["score"].items() if isinstance(k, str)]
    print("normal answers: strange", round(sum(v["strange"] for v in normal) / len(normal), 2))
    print({k: v for k, v in r.items() if k not in ("table", "score", "per_question")})
    print("without the 6 questions of the screening:", {k: v for k, v in analyse(*data, skip=SCREENED).items() if k not in ("table", "score", "per_question")})
    print({q: round(v, 2) for q, v in sorted(r["per_question"].items())})
