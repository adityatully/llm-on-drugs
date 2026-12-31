"""Amnesia: does the model forget names when the copying heads are turned down? About 9 minutes (guess).

Usage: python scripts/amnesia_test.py FIRST_TEST_FOLDER OUTPUT_FOLDER
Start it as `timeout -k 5 930 python ...`, a second time limit from outside the process. At 15 minutes it ends itself.
Same GPU safety as the other scripts: starts only on an empty GPU, leaves if anyone else appears. Finished batches are kept.

1. Find the heads: copy score on 8 random texts that are read twice (drugs/amnesia.py).
2. How many heads? K = 8, 16, 32, 64, 96, on 4 new texts. Take the smallest K where the drug copies at most half as well
   as the sober model, and control A at least 80% as well.
3. Check that K on 8 more new texts, with both controls and the same limits. If it fails, or no K fits: stop. The drug does not work.
4. 20 prompts with two names each (docs/amnesia_prompts.json). The prompt is read sober, the drug acts while the model answers.
   Drug and control A at 40%, 70% and 100%, control B at 100%.
Controls A and B: as many other heads, in the same layers, with a low copy score and a similar output size on ordinary answers
(each head within 3x, all together within 1.25x).

The rule, written before the run. Only prompts count where the sober answer has both names (at least 15 of 20, else no verdict).
"It forgets names" if, at 100%:
  a. the drug loses at least a quarter of all names more than the worse one of the two controls, and
  b. at most 3 drugged answers are broken (empty, shorter than half the sober answer, or more than 30% repeated word groups).
With a missing answer, NaN or a failed check there is no verdict.
A K without two such controls is skipped. The controls have the same number and size of heads, but not the same KL. So the report also gives the KL of a typical (median) word.
If the drug's KL is much larger than the controls', "more damage" stays a possible explanation.
A lost name means: the exact name is not in the answer. Read the texts to see if it was replaced, left out or misspelled.

Repeated text may use other heads than names do. So the report also has the heads that look at a name in the prompt just before
the sober model writes it, and how many of them the drug turned down.
"""
import json, re, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from candidates_test import deadline, rounding
from first_test import load_model, same_run, write
from step1_answers import digest
from tune_strengths import repeats

KS, N, LOW = (8, 16, 32, 64, 96), 50, 0.05
FIND, SWEEP, CHECK = range(0, 8), range(100, 104), range(200, 208)  # seeds of the random texts, never shared
WEAK, STRONG, SOBER_MIN = 0.5, 0.8, 0.7
CONFIGS = [("amnesia", 0.4), ("control A", 0.4), ("amnesia", 0.7), ("control A", 0.7), ("amnesia", 1.0), ("control A", 1.0), ("control B", 1.0)]
NEW, LIMIT, BROKEN = 64, 15 * 60, 0.3


def choose_k(acc):
    """acc: {"sober": x, k: {"amnesia": x, "control A": x}}. The smallest k that hits the copying and spares the control."""
    good = [k for k, a in acc.items() if k != "sober" and works(acc["sober"], a["amnesia"], [a["control A"]])]
    return min(good, default=None)


def works(sober, drug, controls):
    e = 1e-5  # the rates are rounded, and exactly on the limit counts as passed
    return sober >= SOBER_MIN - e and drug <= WEAK * sober + e and all(c >= STRONG * sober - e for c in controls)


def missing(text, names):
    return [n for n in names if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, re.I)]


def summary(answers, prompts, checks=()):
    """The rule from the top of this file."""
    valid = {a["prompt"] for a in answers if not a["sober_missing"]}
    cells = {}
    for name, level in CONFIGS:
        part = [a for a in answers if (a["drug"], a["dose"]) == (name, level) and a["prompt"] in valid]
        kls = [a["kl_median"] for a in part if a["kl_median"] is not None]
        cells[f"{name} {level:.0%}"] = {"answers": len(part), "names": sum(len(a["names"]) for a in part), "lost": sum(len(a["missing"]) for a in part),
                                        "broken": sum(a["broken"] for a in part), "median_kl": statistics.median(kls) if kls else None}
    drug, *controls = (cells[f"{n} 100%"] for n in ("amnesia", "control A", "control B"))
    enough = all(checks) and len(answers) == prompts * len(CONFIGS) and all(a["finite"] for a in answers) and len(valid) >= 0.75 * prompts and all(c["answers"] == len(valid) for c in cells.values())
    return {"prompts_that_count": len(valid), "cells": cells, "enough": enough,
            "it forgets names": enough and drug["lost"] - max(c["lost"] for c in controls) >= 0.25 * drug["names"] and drug["broken"] <= 3}


def places(ids, tok, name):
    """Where the whole name starts: the places of the word pieces that hold its first letter."""
    ends, text = [], ""
    for t in ids:
        text += tok.decode([t])
        ends.append(len(text))
    return [next(i for i, e in enumerate(ends) if e > m.start()) for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I)]


def is_broken(text, words, sober):
    return not text.strip() or len(words) < len(sober) / 2 or repeats(words) > BROKEN + 1e-9


def screen(model, tok, cal, sizes, first, vocab, out, prompts, start=None, new=NEW, n=N, ks=KS):
    import torch
    from drugs import Amnesia, Engine, multi_run, token_kinds
    from drugs.amnesia import LookProbe, control_heads, copy_scores, random_texts, read_twice, top_heads
    start, report = start or time.time(), {}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    text = lambda ids: tok.decode(ids, skip_special_tokens=True)

    def save(key, value):
        report[key] = value
        write(out / "report.json", report)
        print(f"[{time.time() - start:5.0f} s] {key}", flush=True)

    engine = Engine(model, cal["typical_norm"])
    texts = lambda seeds: random_texts(seeds, n, *vocab)

    # 1. The heads
    each, acc = copy_scores(engine, first, texts(FIND))               # [8, L, H]
    score, most = each.mean(0), max(ks)
    halves = [set(top_heads(each[i::2].mean(0), 32 if most >= 32 else most)) for i in (0, 1)]
    save("heads", {"sober_copying": float(acc.mean()), "top": [[l, h, round(float(score[l, h]), 3)] for l, h in top_heads(score, most)],
                   "same_heads_in_both_halves": [len(halves[0] & halves[1]), len(halves[0])],
                   "copy_score": [[round(float(x), 4) for x in row] for row in score], "size": [[round(float(x), 3) for x in row] for row in sizes]})

    # 2. How many
    groups, drugs = {}, [None]
    for k in ks:
        chosen = top_heads(score, k)
        control_a = control_heads(chosen, score, sizes, LOW)
        control_b = control_a and control_heads(chosen, score, sizes, LOW, avoid=control_a)
        if not control_b: continue  # too few quiet heads in one layer
        groups[k] = {"amnesia": chosen, "control A": control_a, "control B": control_b}
        drugs += [Amnesia(chosen), Amnesia(control_a)]
    if not groups: sys.exit("STOP: no fair control exists for any number of heads")
    acc = read_twice(engine, first, texts(SWEEP), drugs)[0].mean(1).tolist()
    table = {"sober": acc[0], **{k: {"amnesia": acc[1 + 2 * i], "control A": acc[2 + 2 * i]} for i, k in enumerate(groups)}}
    k = choose_k(table)
    save("copying_by_number_of_heads", {**{str(key): v for key, v in table.items()}, "chosen": k})
    if k is None: sys.exit("STOP: no number of heads hits the copying and spares the control. No names were tested.")

    # 3. Again on new texts, with a second control
    heads = groups[k]
    chosen = heads["amnesia"]
    acc = read_twice(engine, first, texts(CHECK), [None, *map(Amnesia, heads.values())])[0].mean(1).tolist()
    ok = works(acc[0], acc[1], acc[2:])
    save("check_on_new_texts", {"sober": acc[0], **dict(zip(heads, acc[1:])), "works": ok, "heads": heads,
                                "size": {name: sum(float(sizes[x]) for x in hs) for name, hs in heads.items()},
                                "copy_score": {name: sum(float(score[x]) for x in hs) / k for name, hs in heads.items()}})
    if not ok: sys.exit("STOP: the drug does not hit the copying on new texts, or a control does. No names were tested.")

    # 4. Names
    rows = []
    for name, level in CONFIGS:
        drug = Amnesia(heads[name])
        drug.strength = level
        rows.append((drug, (), ()))
    ids, kinds = (x.to(model.device) for x in token_kinds(tok, prompts[0]["prompt"]))
    everyone = [*rows, (LookProbe(len(ids)), (), ())]
    off = multi_run(engine, ids, kinds, everyone, [0.0] * 5, eos)
    none = multi_run(engine, ids, kinds, [(None, (), ())] * len(everyone), [0.0] * 5, eos)
    same = all(same_run(a, b) for a, b in zip(off, none))
    save("dose_zero_is_identical", same)
    if not same: sys.exit("STOP: a drug changes something at dose 0")
    gap = rounding(engine, (ids, kinds), off[0]["normal"], 1 + 2 * len(everyone))
    save("rounding", gap)
    if not (gap["kl_max"] < 0.06 and gap["kl_mean_worst_row"] < 0.005): sys.exit(f"STOP: more than rounding between rows: {gap}")

    answers, looks, quiet = [], [], True
    for p in prompts:
        ids, kinds = (x.to(model.device) for x in token_kinds(tok, p["prompt"]))
        probe = LookProbe(len(ids))
        *results, watched = multi_run(engine, ids, kinds, [*rows, (probe, (), ())], [1.0] * new, eos)
        quiet = quiet and float(watched["push"].max() if len(watched["push"]) else 0) == 0
        for name in p["names"]:
            asked, said = places(ids.tolist(), tok, name), places(watched["drugged"], tok, name)
            if asked and said and said[0]: looks.append(probe.look(said[0] - 1, asked).cpu())  # while the piece before it is read, the name is chosen
        for (name, level), r in zip(CONFIGS, results):
            finite, t = all(bool(torch.isfinite(r[x]).all()) for x in ("change", "kl_choice")), text(r["drugged"])
            answers.append({"prompt": p["id"], "asked": p["prompt"], "names": p["names"], "drug": name, "dose": level, "text": t, "sober": text(r["normal"]),
                            "missing": missing(t, p["names"]), "sober_missing": missing(text(r["normal"]), p["names"]), "finite": finite,
                            "kl_median": float(r["kl_choice"].median()) if finite and len(r["kl_choice"]) else None,
                            "finished": r["finished"], "broken": is_broken(t, r["drugged"], r["normal"])})
        write(out / "answers.json", answers)
        print(f"[{time.time() - start:5.0f} s] prompt {p['id']}", flush=True)
    if looks:
        look = torch.stack(looks).mean(0)                              # [L, H]
        best = top_heads(look, k)
        save("heads_that_look_at_the_name", {"names_seen": len(looks), "top": [[l, h, round(float(look[l, h]), 3)] for l, h in best],
                                             "also_turned_down": len(set(best) & set(chosen)), "of": k})
    checks = {"all answers written": len(answers) == len(prompts) * len(CONFIGS), "no NaN or infinity": all(a["finite"] for a in answers),
                    "the probe changed nothing": quiet}
    save("checks", checks)
    save("summary", summary(answers, len(prompts), checks.values()))  # last: no verdict if a check failed
    return report, answers


def main(first_test, out):
    start, first_test, out = time.time(), Path(first_test), Path(out)
    failed = [k for k, ok in json.loads((first_test / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    prompts = json.loads((ROOT / "docs/amnesia_prompts.json").read_text())["prompts"]
    out.mkdir(parents=True)  # a new folder every time
    deadline(start, LIMIT)
    tok, model, setup = load_model()
    if setup != json.loads((first_test / "setup.json").read_text()): sys.exit("STOP: the model or a library changed since the first test.")
    import torch
    from drugs.amnesia import head_sizes
    from drugs.calibrate import load_texts
    cal = torch.load(first_test / "calibration.pt", map_location=model.device, weights_only=True)
    build, held_out, _ = load_texts(tok, model.device)
    sizes = head_sizes(model, build["neutral"] + held_out["neutral"])
    write(out / "setup.json", {**setup, "ks": KS, "text_length": N, "low": LOW, "seeds": [list(x) for x in (FIND, SWEEP, CHECK)], "new_tokens": NEW,
                               "configs": CONFIGS, "calibration": digest(first_test / "calibration.pt"), "prompts": digest(ROOT / "docs/amnesia_prompts.json"),
                               "code": digest(*sorted((ROOT / "drugs").glob("*.*")), *sorted((ROOT / "scripts").glob("*.py")))})
    first = tok("<|im_start|>", add_special_tokens=False)["input_ids"]
    assert len(first) == 1
    report, answers = screen(model, tok, cal, sizes, first[0], (1000, 100000), out, prompts, start=start)
    print("ALL DONE", len(answers), "answers,", round(time.time() - start), "s,", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB peak", flush=True)
    for name, ok in report["checks"].items(): print("ok    " if ok else "FAILED", name, flush=True)
    sys.exit(0 if all(report["checks"].values()) else 1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
