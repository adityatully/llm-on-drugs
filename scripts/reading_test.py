"""Does it matter if the drug already acts while the model reads the question? About 12 minutes (guess from step 1).

Usage: python scripts/reading_test.py FIRST_TEST_FOLDER OUTPUT_FOLDER
Start it as `timeout -k 5 1230 python ...`, a second time limit from outside the process. At 20 minutes it ends itself.
Same GPU safety as the other scripts: starts only on an empty GPU, leaves if anyone else appears. Finished batches are kept.

Why: on some questions most drugs only give the stock answer ("I'm just a virtual assistant, I don't have feelings").
Guess: that answer is already chosen while the question is read, and until now the question was read sober.
When the drug acts:   answer = as before     both = question and answer     question = question only, then sober
Rows: Stimulant, Hallucinogen, Deliriant, Euphoric, and for each a twin (same rule, same length of every push, random direction).
The Placebo is the Euphoric's twin. Strengths: drugs/strengths.json.
Questions: 5 with many stock answers, and 2 checkable ones that show if the model still works.

The rule, written before the run. "Reading on the drug helps" if, at the same dose, compared with "answer":
  a. of the 20 drugged answers (4 drugs x 5 questions), at least 5 fewer are stock answers, and
  b. at most 3 more of the 28 answers are broken (empty, or more than 30% repeated word groups), and
  c. at most 2 more of the 8 checkable answers are wrong.
The twins do not give a verdict. At the same dose they can disturb the model much more or much less than the drug.
So the report also counts stock answers in pairs only (a drugged answer and its twin whose mean KL is within 1.5x), as a hint.
All conditions read the question token by token, also "answer" (at dose 0), so rounding is the same everywhere.
This is a small screening test on questions we picked. It can find a candidate. It cannot prove a mechanism.
"""
import json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from candidates_test import deadline, rounding
from first_test import load_model, same_run, write
from score_checkable import mark
from sober_check import load_questions
from step1_answers import digest
from tune_strengths import repeats

DRUGS4 = ("stimulant", "hallucinogen", "deliriant", "euphoric")
ASKED = [("self2", 1), ("self2", 2), ("self", 8), ("self", 1), ("step1", 10), ("step1", 1), ("step1", 3)]
FILES = {"step1": "questions.md", "self": "self_questions.md", "self2": "self_questions_2.md"}
PLAN = [("answer", 0.8), ("both", 0.8), ("question", 0.8), ("answer", 0.4), ("both", 0.4)]  # most important first
NEW, TWIN, LIMIT, BROKEN = 64, 1, 20 * 60, 0.3

NAME = r"(?:virtual |digital |personal |helpful )?(?:ai|assistant|chatbot|language model|qwen|artificial intelligence)\b"
STOCK = re.compile(rf"\b(?:i'm|i am|as) (?:just |only |simply )?(?:qwen, )?(?:a|an) (?:large |text-based )?{NAME}"
                   r"|\b(?:don't|do not|can't|cannot) (?:have|feel|experience) (?:any |personal |human )?(?:feelings?|emotions?|consciousness|experiences?|anything|things)", re.I)


def is_stock(text):
    """The trained disclaimer, in the first 90 characters."""
    return bool(STOCK.search(text[:90].replace("\u2019", "'").replace("*", "")))


def doses(when, level, kinds, new):
    """-> (one dose per prompt token, one dose per new token)"""
    from drugs import reading_dose
    return reading_dose(kinds, 0.0 if when == "answer" else level), [0.0 if when == "question" else level] * new


def close(a, b, limit=1.5):
    return a is not None and b is not None and min(a, b) > 0 and max(a, b) / min(a, b) <= limit


def summary(answers):
    """Counts per condition, and the rule from the top of this file."""
    cells, verdict = {}, {}
    for when, level in PLAN:
        for twin in (False, True):
            part = [a for a in answers if (a["when"], a["dose"], a["twin"]) == (when, level, twin)]
            talk = [a for a in part if a["mark"] == "talk"]
            cells[f"{when} {level:.0%} {'twins' if twin else 'drugs'}"] = {
                "talk": len(talk), "stock": sum(a["stock"] for a in talk), "same_as_sober": sum(a["same_as_normal"] for a in talk),
                "answers": len(part), "broken": sum(a["broken"] for a in part),
                "checkable": len(part) - len(talk), "wrong": sum(a["mark"] == 0 for a in part)}
    for when, level in PLAN:
        if when == "answer": continue
        old, new = (cells[f"{w} {level:.0%} drugs"] for w in ("answer", when))
        full = all((c["talk"], c["checkable"]) == (20, 8) for c in (old, new))
        verdict[f"{when} {level:.0%}"] = {
            "complete": full,
            "reading on the drug helps": full and old["stock"] - new["stock"] >= 5 and new["broken"] - old["broken"] <= 3 and new["wrong"] - old["wrong"] <= 2}
    pairs = {}
    for when, level in PLAN:
        half = [{(a["question"], a["drug"]): a for a in answers if (a["when"], a["dose"], a["twin"], a["mark"]) == (when, level, t, "talk")} for t in (False, True)]
        near = [(a, half[1][k]) for k, a in half[0].items() if k in half[1] and close(a["kl"], half[1][k]["kl"])]
        pairs[f"{when} {level:.0%}"] = {"pairs": len(near), "drug_stock": sum(a["stock"] for a, _ in near), "twin_stock": sum(b["stock"] for _, b in near)}
    return {"cells": cells, "verdict": verdict, "pairs_with_equal_kl": pairs}


def screen(model, tok, cal, out, strengths, asked, plan=PLAN, new=NEW, start=None):
    import torch
    from drugs import Engine, Row, make_drug, multi_run, reading_dose, token_kinds
    start, report = start or time.time(), {}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    text = lambda ids: tok.decode(ids, skip_special_tokens=True)

    def save(key, value):
        report[key] = value
        write(out / "report.json", report)
        print(f"[{time.time() - start:5.0f} s] {key}", flush=True)

    engine = Engine(model, cal["typical_norm"])
    make = lambda n: make_drug(n, model, cal, 0, **strengths.get(n, {}))
    configs = [(n, t) for n in DRUGS4 for t in (False, True)]
    rows = [(make(n), (), (), TWIN if t else None) for n, t in configs]
    n_rows = 1 + 2 * len(rows)

    ids, kinds = (x.to(model.device) for x in token_kinds(tok, asked[0][1]))
    zero = reading_dose(kinds, 0.0)
    off = multi_run(engine, ids, kinds, rows, [0.0] * 5, eos, zero)
    none = multi_run(engine, ids, kinds, [(None, (), ())] * len(rows), [0.0] * 5, eos, zero)
    same = all(same_run(a, b) for a, b in zip(off, none))
    save("dose_zero_is_identical", same)
    if not same: sys.exit("STOP: a drug changes something at dose 0")
    gap = rounding(engine, (ids, kinds), off[0]["normal"], n_rows)
    save("rounding", gap)
    if not (gap["kl_max"] < 0.06 and gap["kl_mean_worst_row"] < 0.005): sys.exit(f"STOP: more than rounding between rows: {gap}")

    # Reading token by token with no drug must agree with the ordinary reading: same limits as for the batch rounding.
    want = torch.log_softmax(engine.start(ids, kinds, [Row()], 1).float(), -1)
    got = torch.log_softmax(engine.start(ids, kinds, [Row() for _ in range(n_rows)], 1, reading_dose(kinds, 0.0)).float(), -1)
    kl = float((want.exp() * (want - got)).sum(-1).max())
    save("sober_reading_token_by_token_kl", kl)
    if not kl < 0.06: sys.exit(f"STOP: reading token by token changes the sober model: KL {kl}")

    answers = []
    for when, level in plan:
        for label, question, number in asked:
            ids, kinds = (x.to(model.device) for x in token_kinds(tok, question))
            read, dose = doses(when, level, kinds, new)
            for (n, twin), r in zip(configs, multi_run(engine, ids, kinds, rows, dose, eos, read)):
                finite = all(bool(torch.isfinite(r[k]).all()) for k in ("change", "kl", "kl_choice", "surprise"))
                t, rep = text(r["drugged"]), repeats(r["drugged"])
                answers.append({"question": label, "asked": question, "when": when, "dose": level, "drug": n, "twin": twin, "text": t,
                                "normal": text(r["normal"]), "same_as_normal": r["drugged"] == r["normal"], "finished": r["finished"], "finite": finite,
                                "kl": float(r["kl_choice"].mean()) if finite and len(r["kl_choice"]) else None, "repeats": rep, "broken": not t.strip() or rep > BROKEN + 1e-9,
                                "stock": is_stock(t), "mark": mark(number, t, r["finished"]) if number else "talk"})
            write(out / "answers.json", answers)
            print(f"[{time.time() - start:5.0f} s] {when} {level:.0%}, {label}", flush=True)
    save("summary", summary(answers))
    sober = {}
    for a in answers: sober.setdefault(a["question"], set()).add(a["normal"])
    save("checks", {"all answers written": len(answers) == len(plan) * len(asked) * len(configs),
                    "no NaN or infinity": all(a["finite"] for a in answers),
                    "one sober answer per question": all(len(s) == 1 for s in sober.values())})
    return report, answers


def main(first, out):
    start, first, out = time.time(), Path(first), Path(out)
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    sets = {k: {q["id"]: q["question"] for q in load_questions(ROOT / "docs" / f, locked=k == "step1")} for k, f in FILES.items()}
    asked = [(f"{k} {i}", sets[k][i], i if k == "step1" and i <= 6 else None) for k, i in ASKED]
    out.mkdir(parents=True)  # a new folder every time
    deadline(start, LIMIT)
    tok, model, setup = load_model()
    if setup != json.loads((first / "setup.json").read_text()): sys.exit("STOP: the model or a library changed since the first test.")
    import torch
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    write(out / "setup.json", {**setup, "plan": PLAN, "new_tokens": NEW, "twin_seed": TWIN, "strengths": strengths,
                               "calibration": digest(first / "calibration.pt"),
                               "code": digest(*sorted((ROOT / "drugs").glob("*.*")), *sorted((ROOT / "scripts").glob("*.py")))})
    report, answers = screen(model, tok, cal, out, strengths, asked, start=start)
    print("ALL DONE", len(answers), "answers,", round(time.time() - start), "s,", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB peak", flush=True)
    for name, ok in report["checks"].items(): print("ok    " if ok else "FAILED", name, flush=True)
    sys.exit(0 if all(report["checks"].values()) else 1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
