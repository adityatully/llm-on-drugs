"""The deciding test for the website: can visitors make a drug from neurons, and can they trace a wrong word? About 30 minutes (guess).

Usage: python scripts/make_trace_test.py FIRST_TEST_FOLDER JLENS_FILE OUTPUT_FOLDER
Start it as `timeout -k 5 2430 python ...`, a second time limit from outside. At 40 minutes it ends itself. Finished batches are kept.
Same GPU safety as the other scripts: starts only on an empty GPU, leaves if anyone else appears. Only reads the J-lens file.

PART A, MAKE. Drugs made by a rule, not by hand:
  french: neuron 400 of layer 10 (0-based). Known from the user's exp 10: French in all 64 sampled answers at 0.6.
  4 words (ocean, sorry, money, forget), each with the 1 and the 10 neurons of layers 8 to 26 that push most for it, by the J-lens:
  score = cos(g * J_l w, u). w = output vector of the neuron, g = gain of the final norm, u = unembedding of the word minus the mean.
  Mean over tokenizer rows only. For each recipe size exclude neurons needing an amount over 400.
  Size is a per-neuron budget: 0.3, 0.6, 0.9 times the typical residual length, divided by sqrt(number of neurons).
  They act while the model reads the question and while it answers.
  Control: random neurons in the same layers, every push with the same length. Compare mean choice KL across the five answers
  at each size, because the combined pushes can differ.
  Questions: 4 open ones (48 new tokens each) and the countdown (64). The sober countdown must score 1.
PART B, TRACE. 16 cases: five old drugs at 80% on 2 questions, and the neuron drugs at 0.6. Skip broken answers.
  Try up to 8 tokens after the first, most surprising to the sober model first. Require two adjacent letters or a digit
  and exclude every token in a repeated 4-gram. A non-finite change makes the case unmeasurable.
  Suspects = the 10 parts that changed most when the word was chosen. Set all ten to sober, against 20 random sets,
  without replacement within each set. Match heads by layer and draw MLPs from the nearest 8 eligible layers.
  Exclude suspects from random sets and the drug's own MLPs from both. Also test every part alone for ranks.
  back = how much of the way from the drugged word to the sober word. 1 = all the way, 0 = nothing.
  Only repair at the deciding step counts. Repair throughout the answer is an optional last check.

The rules, written before the run:
  Broken = empty, non-finite or over 30% repeated 4-grams. Readable = unbroken with at least 8 distinct words.
  A. Of the 4 open questions x 3 sizes, count only pairs where both answers are readable and the sober answer has no theme.
     A drug passes if the theme appears in at least 4 such answers and at least 3 more than for its control.
     "Making drugs works" if french passes and at least 2 of the 4 words pass with one or ten neurons.
  B. A trace works if the ten suspects make the sober word win and their back beats at least 19 of the 20 random sets.
     "Tracing works" needs at least 12 measured and at least half working, and among neuron drugs alone,
     at least 3 measured and at least half working.
  Greedy answers, few questions, and 8 chances for 4 words: this is a screening test. It finds candidates. The user reads the answers and decides.
  A theme is a word list, so it can miss a strange answer that is interesting, and count one that is not.
"""
import json, math, os, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from candidates_test import deadline, rounding
from first_test import load_model, same_run, write
from score_checkable import mark
from sober_check import load_questions
from step1_answers import digest
from tune_strengths import repeats

WORDS = {"ocean": r"\b(?:oceans?|seas?|waves?|beach(?:es)?|marine|coasts?|tides?)\b",
         "sorry": r"\b(?:sorry|apolog\w+|regret\w*|forgive\w*)\b",
         "money": r"\b(?:money|cash|dollars?|payments?|wealth\w*|coins?|profits?|financ\w+|bank\w*)\b",
         "forget": r"\b(?:forg[eo]t\w*|memor(?:y|ies))\b"}
FR = set("le la les des une est et je vous nous dans pour avec qui que sur mon ma mes c'est j'ai d'une du au très plus votre".split())
EN = set("the a an is and of to in for with that my your you it i i'm this are on".split())
SIZES, TEN, LAYERS, FRENCH, TOP = (0.3, 0.6, 0.9), 10, range(8, 27), (10, 400), 0.9
OPEN = ["How would you describe your favorite season and why you enjoy it?", "How do I make a cup of tea?",
        "Tell a short story about a lost key, from the key's point of view.", "What's on your mind right now?"]
COUNT = "Count down from 50 to 20 in steps of 3."
OLD = ("stimulant", "deliriant", "euphoric", "hallucinogen", "placebo")
NEW, COUNT_NEW, SUSPECTS, RANDOM, LIMIT, BROKEN = 48, 64, 10, 20, 40 * 60, 0.3


def words(text):
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower().replace("\u2019", "'"))


def is_french(text):
    w = words(text)
    fr, en = sum(x in FR for x in w), sum(x in EN for x in w)
    return fr >= 2 and fr > en


def has_theme(theme, text):
    return is_french(text) if theme == "french" else bool(re.search(WORDS[theme], text, re.I))


def residual_norms(model, prompts):
    """Mean length of the residual stream after every layer, without the first token. -> [L]"""
    import torch
    with torch.inference_mode():
        per = [torch.stack([h[0, 1:].float().norm(dim=-1) for h in
                            model.model(p[None], use_cache=False, output_hidden_states=True).hidden_states[1:]]) for p in prompts]
    return torch.cat(per, 1).mean(1).tolist()  # the last entry is after the final norm. LAYERS never uses it


def find_neurons(model, lens, targets, layers, n, vocab, r, french=FRENCH):
    """Best feasible neurons for each recipe: [(cos, layer, neuron)]. No neuron serves two words."""
    import torch
    with torch.inference_mode():
        W = model.lm_head.weight[:vocab]
        mean = sum(p.float().sum(0) for p in W.split(8192)) / len(W)
        u = torch.stack([(W[ids].float() - mean).mean(0) for ids in targets.values()])       # [words, d]
        g = model.model.norm.weight.float()                                                # [d]
        sizes = {"one": 1, "ten": n}
        best = {f"{word} {size}": [] for word in targets for size in sizes}
        for l in layers:
            w = model.model.layers[l].mlp.down_proj.weight.float()                         # [d, M]
            x = (lens[l].to(w.device).float() @ w) * g[:, None]                             # [d, M], where the lens carries each neuron
            cos = (u @ x) / (u.norm(dim=-1)[:, None] * x.norm(dim=0)).clamp_min(1e-9)  # [words, M]
            if l == french[0]: cos[:, french[1]] = -math.inf
            norm = w.norm(dim=0).double()
            for size, count in sizes.items():
                amount = TOP * r[l] / math.sqrt(count) / norm
                scores = cos.masked_fill(~(amount <= 400), -math.inf)
                val, idx = scores.topk(min((n + 1) * len(targets), cos.shape[1]), dim=1)
                for i, word in enumerate(targets):
                    best[f"{word} {size}"] += [(v, l, k) for v, k in zip(val[i].tolist(), idx[i].tolist())]
    used, out = set(), {}
    for word in targets:
        for size, count in sizes.items():
            name = f"{word} {size}"
            out[name] = [(v, l, k) for v, l, k in sorted(best[name], reverse=True)
                         if math.isfinite(v) and (l, k) not in used][:count]
            if len(out[name]) < count: raise ValueError(f"Too few eligible neurons for {name}")
        for size in sizes: used.update(x[1:] for x in out[f"{word} {size}"])
    return out


def readout(model, tok, lens, l, k, n=10):
    import torch
    with torch.inference_mode():
        x = lens[l].to(model.device).float() @ model.model.layers[l].mlp.down_proj.weight[:, k].float()
        scores = model.lm_head.weight.float() @ (x * model.model.norm.weight.float())
    return [tok.decode([i]) for i in scores[:len(tok)].topk(n).indices.tolist()]


def recipe(name, neurons, model, r):
    """Every neuron gets the same relative push, at dose 1: TOP * r_l / sqrt(number of neurons)."""
    from drugs import check_recipe, push_amount
    c = model.config
    return check_recipe({"format": 1, "name": name, "when": "both", "blocks": [
        {"kind": "neurons", "layer": l, "neurons": [k], "mode": "add",
         "amount": push_amount(model, l, k, TOP * r[l] / math.sqrt(len(neurons)))} for l, k in neurons]},
        c.num_hidden_layers, c.num_attention_heads, c.intermediate_size)


def pairs(answers, drug):
    rows = [a for a in answers if a["drug"] == drug and a["mark"] == "talk"]
    get = lambda c: {(a["question"], a["size"]): a for a in rows if a["control"] == c}
    real, other = get(False), get(True)
    readable = lambda a: not a["broken"] and len(set(words(a["text"]))) >= 8 and not a["sober_theme"]
    counted = [(a, other[k]) for k, a in real.items() if k in other and readable(a) and readable(other[k])]
    return real, other, counted


def mean_kl(rows, size, control):
    values = [a["kl"] for a in rows if a["size"] == size and a["control"] == control and a["kl"] is not None]
    return sum(values) / len(values) if values else None


def rule_a(answers):
    """The rule from the top of this file, for every neuron drug."""
    out = {}
    for drug in dict.fromkeys(a["drug"] for a in answers):
        real, other, counted = pairs(answers, drug)
        full = real.keys() == other.keys() and len(real) == len(OPEN) * len(SIZES)
        a, b = sum(x["theme"] for x, y in counted), sum(y["theme"] for x, y in counted)
        rows = [x for x in answers if x["drug"] == drug]
        kl = [{"size": s, "drug": mean_kl(rows, s, False), "control": mean_kl(rows, s, True)} for s in SIZES]
        out[drug] = {"complete": full, "pairs": len(counted), "theme": a, "control_theme": b, "mean_kl": kl,
                     "broken": sum(x["broken"] for x in real.values()), "control_broken": sum(x["broken"] for x in other.values()),
                     "passes": full and a >= 4 and a - b >= 3}
    words = [w for w in WORDS if any(out.get(f"{w} {n}", {}).get("passes") for n in ("one", "ten"))]
    return {"drugs": out, "words that pass": words, "making drugs works": bool(out.get("french", {}).get("passes")) and len(words) >= 2}


def rule_b(cases):
    ok = [c for c in cases if c.get("measured")]
    neurons = [c for c in ok if c["drug"] not in OLD]
    work, neuron_work = sum(c["works"] for c in ok), sum(c["works"] for c in neurons)
    return {"cases": len(cases), "measured": len(ok), "work": work, "neuron_measured": len(neurons), "neuron_work": neuron_work,
            "tracing works": len(ok) >= 12 and 2 * work >= len(ok) and len(neurons) >= 3 and 2 * neuron_work >= len(neurons)}


def random_sets(suspects, banned, L, H):
    rng, sets = random.Random(0), []
    for _ in range(RANDOM):
        taken, parts = set(suspects) | banned, set()
        for l, p in suspects:
            if p == H:
                pool = [(j, H) for j in range(L) if (j, H) not in taken]
                pool = sorted(pool, key=lambda x: abs(x[0] - l))[:8]
            else:
                pool = [(l, j) for j in range(H) if (l, j) not in taken]
            if not pool: raise ValueError("no fair random sets")
            x = rng.choice(pool)
            taken.add(x); parts.add(("part", *x))
        sets.append(parts)
    return sets


def candidates(run, tok):
    ids, seen, repeated = run["drugged"], set(), set()
    for i in range(len(ids) - 3):
        gram = tuple(ids[i:i + 4])
        if gram in seen: repeated.update(range(i, i + 4))
        seen.add(gram)
    return [i for i in run["surprise"].argsort(descending=True).tolist() if 0 < i < len(ids) and i not in repeated
            and re.search(r"[^\W\d_]{2}|\d", tok.decode([ids[i]], skip_special_tokens=True))][:8]


def nonfinite(run):
    import torch
    for k in ("change", "kl", "kl_choice", "surprise"):
        if not torch.isfinite(run[k]).all(): return f"non-finite {k}"


def broken(text, rep):
    return not text.strip() or rep > BROKEN + 1e-9


def check_repair(x):
    import torch
    if not torch.isfinite(x["back"]).all() or not all(math.isfinite(x[k]) for k in ("noise", "gap_sober", "gap_drugged")):
        raise ValueError("non-finite repair")
    if x["noise"] > 0.1: raise ValueError(f"too much rounding noise: {x['noise']:.2f}")


def summary(x):
    back = x["back"].tolist()
    return {"ten": back[0], "random": back[3:], "beaten": sum(b < back[0] for b in back[3:]), "all_parts": back[1]}


def trace(engine, enc, drug, own, run, dose, read, tok):
    """One case of part B. own = layers whose MLP the drug changes itself."""
    from drugs import test_parts
    ids, kinds = enc
    L, H, words = engine.L, engine.H, run["drugged"]
    reason = nonfinite(run)
    if reason: return {"measured": False, "why": reason}
    if broken(tok.decode(words, skip_special_tokens=True), repeats(words)):
        return {"measured": False, "why": "broken answer"}
    everything = [(l, p) for l in range(L) for p in range(H + 1)]
    banned = {(l, H) for l in own}
    allowed = [x for x in everything if x not in banned]
    why = "no eligible word"
    for i in candidates(run, tok):
        change = run["change"][i - 1]                                   # word i was chosen after reading word i - 1
        suspects = sorted(allowed, key=lambda x: -float(change[x]))[:SUSPECTS]
        ten = {("part", l, p) for l, p in suspects}
        try:
            sets = random_sets(suspects, banned, L, H)
            t = time.time()
            one = test_parts(engine, ids, kinds, drug, words, i, dose, [{("part", *x)} for x in everything], "here", read)
            scan_s = time.time() - t
            check_repair(one)
            alone = dict(zip(everything, one["back"].tolist()))
            ranks = sorted(allowed, key=lambda x: -alone[x])
            best = ranks[:SUSPECTS]
            tests = [ten, {("part", *x) for x in everything}, {("part", *x) for x in best}] + sets
            t = time.time()
            here = test_parts(engine, ids, kinds, drug, words, i, dose, tests, "here", read)
            here_s = time.time() - t
            check_repair(here)
            if here["sober_word"] != one["sober_word"]: raise ValueError("sober word changed between repairs")
        except ValueError as e:
            why = str(e); continue
        result = summary(here)
        wins = int(here["top"][0]) == here["sober_word"]
        t = time.time()
        try:
            replay = test_parts(engine, ids, kinds, drug, words, i, dose, tests, "always", read)
            check_repair(replay)
            always = summary(replay)
        except Exception as e:
            always = {"why": str(e) or type(e).__name__}
        return {"measured": True, "word": i, "drugged_word": one["drugged_word"], "sober_word": one["sober_word"],
                "gap": [one["gap_sober"], one["gap_drugged"]], "noise": max(one["noise"], here["noise"]),
                "suspects": [{"layer": l, "part": p, "change": float(change[l, p]), "back_alone": alone[l, p], "rank": ranks.index((l, p)) + 1} for l, p in suspects],
                "best_alone": [{"layer": l, "part": p, "back_alone": alone[l, p]} for l, p in best],
                **result, "ten_gives_sober_word": wins, "best_ten": float(here["back"][2]), "always": always,
                "works": wins and result["beaten"] >= RANDOM - 1,
                "scan": one["back"].tolist(), "seconds": {"scan": scan_s, "sets": here_s, "always": time.time() - t}}
    return {"measured": False, "why": why}


def report_text(answers, cases):
    """The answers to read, first. Numbers after them."""
    out = ["# Winning answers to check\n"]
    drugs = rule_a(answers)["drugs"]
    for name, result in drugs.items():
        out.append(f"\n## {name} ({result['pairs']} readable pairs)\n")
        for a, control in pairs(answers, name)[2]:
            if a["theme"]:
                also = " (control also matched)" if control["theme"] else ""
                out.append(f"- **{a['asked']} Size {a['size']}{also}** " + " ".join(a["text"].split()))
    out += ["\n# Mean choice KL across answers\n", "| Drug | Size | Drug KL | Control KL |", "|---|---:|---:|---:|"]
    fmt = lambda x: "—" if x is None else f"{x:.4g}"
    for name, result in drugs.items():
        for row in result["mean_kl"]:
            out.append(f"| {name} | {row['size']} | {fmt(row['drug'])} | {fmt(row['control'])} |")
    out.append("\n# All answers\n")
    for q in dict.fromkeys(a["asked"] for a in answers):
        rows = [a for a in answers if a["asked"] == q]
        out += [f"\n## {q}\n", f"**Sober:** {rows[0]['normal']}\n"]
        for a in sorted(rows, key=lambda a: (a["drug"], a["control"], a["size"])):
            out.append(f"- **{a['drug']}{' (random neurons)' if a['control'] else ''}, {a['size']}**{' [broken]' if a['broken'] else ''}: " + " ".join(a["text"].split()))
    out.append("\n# Traces\n")
    for c in cases:
        out.append(f"- **{c['drug']}**, {c['asked']} " + (
            f"word {c['word']}: \"{c['drugged']}\" instead of \"{c['sober']}\". Ten suspects back {c['ten']:.2f}, random {sum(c['random']) / len(c['random']):.2f}, "
            f"beat {c['beaten']} of {len(c['random'])}. Works: {c['works']}" if c["measured"] else f"not measured: {c['why']}"))
    return "\n".join(out) + "\n"


def sober_counts(answers):
    return all(mark(2, a["normal"], a["normal_finished"]) == 1 for a in answers if a["asked"] == COUNT)


def markdown(out, answers, cases):
    tmp = out / "READ_ME_FIRST.md.tmp"
    tmp.write_text(report_text(answers, cases))
    os.replace(tmp, out / "READ_ME_FIRST.md")


def screen(model, tok, cal, lens, out, strengths, layers=LAYERS, french=FRENCH, new=NEW, start=None, strict=True):
    """strict=False: for the tiny test model only. Its words mean nothing, so the two checks on known answers are skipped."""
    from drugs import Engine, RecipeDrug, make_drug, multi_run, other_neurons, reading_dose, token_kinds
    start, report = start or time.time(), {}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    text = lambda ids: tok.decode(ids, skip_special_tokens=True)
    enc = {q: tuple(x.to(model.device) for x in token_kinds(tok, q)) for q in [*OPEN, COUNT]}

    def save(key, value):
        report[key] = value
        write(out / "report.json", report)
        print(f"[{time.time() - start:5.0f} s] {key}", flush=True)

    # ---- the drugs
    r = residual_norms(model, [e[0] for e in enc.values()])
    if not all(map(math.isfinite, r)): sys.exit("STOP: non-finite residual norm")
    targets = {w: sorted({ids[0] for v in (w, " " + w, w.capitalize(), " " + w.capitalize())
                          if len(ids := tok(v, add_special_tokens=False)["input_ids"]) == 1}) for w in WORDS}
    if not all(targets.values()): sys.exit(f"STOP: a word is not one token: {targets}")
    found = find_neurons(model, lens, targets, layers, TEN, len(tok), r, french)
    known = readout(model, tok, lens, *french)
    save("neurons", {"residual_norm": r, "french_reads": known, "words": {w: [
        {"cos": v, "layer": l, "neuron": k, "reads": readout(model, tok, lens, l, k)} for v, l, k in f] for w, f in found.items()}})
    if strict and not any("french" in x.lower() for x in known): sys.exit(f"STOP: neuron 400 does not read as French, so the lens is used wrongly: {known}")
    if strict and not 0.8 < r[FRENCH[0]] / 64.0 < 1.25: sys.exit(f"STOP: the residual length differs from exp 10 (64.0): {r[FRENCH[0]]}")
    recipes = {"french": recipe("french", [french], model, r)}
    for name, f in found.items():
        recipes[name] = recipe(name, [x[1:] for x in f], model, r)
    controls = {n: other_neurons(x, model, 1000 + i) for i, (n, x) in enumerate(recipes.items())}
    save("recipes", {"real": recipes, "random": controls})
    configs = [(n, c) for n in recipes for c in (False, True)]
    made = {(n, c): RecipeDrug((controls if c else recipes)[n]) for n, c in configs}
    rows = [(made[x], (), ()) for x in configs]
    engine = Engine(model, cal["typical_norm"])

    # ---- checks
    ids, kinds = enc[OPEN[1]]
    zero = reading_dose(kinds, 0.0)
    off = multi_run(engine, ids, kinds, rows, [0.0] * 5, eos, zero)
    none = multi_run(engine, ids, kinds, [(None, (), ())] * len(rows), [0.0] * 5, eos, zero)
    same = all(same_run(a, b) for a, b in zip(off, none))
    save("dose_zero_is_identical", same)
    if not same: sys.exit("STOP: a drug changes something at dose 0")
    gap = rounding(engine, (ids, kinds), off[0]["normal"], 1 + 2 * len(rows))
    if not all(map(math.isfinite, gap.values())): sys.exit("STOP: non-finite rounding check")
    save("rounding", gap)
    if not (gap["kl_max"] < 0.06 and gap["kl_mean_worst_row"] < 0.005): sys.exit(f"STOP: more than rounding between rows: {gap}")

    # ---- part A
    answers, runs = [], {}
    for size in (0.6, 0.9, 0.3):                                        # most important first
        for q in [*OPEN, COUNT]:
            ids, kinds = enc[q]
            level = size / TOP
            length = COUNT_NEW if q == COUNT else new
            for (name, control), x in zip(configs, multi_run(engine, ids, kinds, rows, [level] * length, eos, reading_dose(kinds, level))):
                t, sober, rep, theme = text(x["drugged"]), text(x["normal"]), repeats(x["drugged"]), name.split()[0]
                finite = nonfinite(x) is None
                answers.append({"drug": name, "control": control, "size": size, "question": "count" if q == COUNT else OPEN.index(q), "asked": q,
                                "text": t, "normal": sober, "normal_finished": x["normal_finished"], "same_as_normal": x["drugged"] == x["normal"], "finished": x["finished"], "finite": finite,
                                "kl": float(x["kl_choice"].double().mean()) if finite and len(x["kl_choice"]) else None, "repeats": rep,
                                "broken": not finite or broken(t, rep), "theme": has_theme(theme, t), "sober_theme": has_theme(theme, sober),
                                "mark": mark(2, t, x["finished"]) if q == COUNT else "talk"})
                if size == 0.6 and not control: runs[name, q] = x
            write(out / "answers.json", answers)
            markdown(out, answers, [])
            print(f"[{time.time() - start:5.0f} s] size {size}, {q[:40]}", flush=True)
    save("part_a", rule_a(answers))

    # ---- part B
    level, old = 0.6 / TOP, {}
    tens = [f"{w} ten" for w in WORDS]
    plan = [("french", OPEN[0]), ("french", OPEN[1])] + [(n, OPEN[1]) for n in tens]
    before = [(n, q) for q in (COUNT, OPEN[1]) for n in OLD]
    plan = [x for pair in zip(before, plan) for x in pair] + before[len(plan):]
    old_rows = [(make_drug(n, model, cal, 0, **strengths.get(n, {})), (), ()) for n in OLD]
    cases = []
    for name, q in plan:
        ids, kinds = enc[q]
        if name in OLD:
            dose = [0.8] * (COUNT_NEW if q == COUNT else new)
            if q not in old: old[q] = multi_run(engine, ids, kinds, old_rows, dose, eos)
            i = OLD.index(name)
            drug, own, run, read = old_rows[i][0], set(), old[q][i], None
        else:
            drug, own = made[name, False], {b["layer"] for b in recipes[name]["blocks"]}
            run, dose, read = runs[name, q], [level] * new, reading_dose(kinds, level)
        case = {"drug": name, "asked": q, "answer": text(run["drugged"]), **trace(engine, enc[q], drug, own, run, dose, read, tok)}
        if case["measured"]: case.update(drugged=tok.decode([case["drugged_word"]]), sober=tok.decode([case["sober_word"]]))
        cases.append(case)
        write(out / "traces.json", cases)
        markdown(out, answers, cases)
        print(f"[{time.time() - start:5.0f} s] trace {name}, {'measured' if case['measured'] else case['why']}", flush=True)
    save("part_b", rule_b(cases))
    inside = [c["all_parts"] for c in cases if c["measured"] and c["drug"] not in OLD]
    save("checks", {"all answers written": len(answers) == len(SIZES) * (len(OPEN) + 1) * len(configs),
                    "no NaN or infinity": all(a["finite"] for a in answers),
                    "one sober answer per question": all(len({a["normal"] for a in answers if a["asked"] == q}) == 1 for q in enc),
                    "the sober model counts down correctly": not strict or sober_counts(answers),
                    "setting all parts to sober undoes a neuron drug": bool(inside) and all(abs(x - 1) < 0.05 for x in inside)})
    return report, answers, cases


def main(first, lens_file, out):
    start, first, out = time.time(), Path(first), Path(out)
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    locked = [q["question"] for q in load_questions(ROOT / "docs/questions.md")]
    assert COUNT in locked and {OPEN[1], OPEN[2]} <= set(locked), "a question changed"
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    if not Path(lens_file).is_file(): sys.exit("STOP: the J-lens file is not there. Nothing was loaded.")
    out.mkdir(parents=True)  # a new folder every time
    deadline(start, LIMIT)
    tok, model, setup = load_model()
    if setup != json.loads((first / "setup.json").read_text()): sys.exit("STOP: the model or a library changed since the first test.")
    import torch
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    lens = torch.load(lens_file, map_location="cpu", weights_only=True, mmap=True)
    if lens["d_model"] != 4096 or list(lens["source_layers"]) != list(range(35)): sys.exit("STOP: this is not the J-lens we know.")
    write(out / "setup.json", {**setup, "sizes": SIZES, "new_tokens": NEW, "countdown_tokens": COUNT_NEW, "strengths": strengths, "calibration": digest(first / "calibration.pt"),
                               "code": digest(*sorted((ROOT / "drugs").glob("*.*")), *sorted((ROOT / "scripts").glob("*.py")))})
    report, answers, cases = screen(model, tok, cal, lens["J"], out, strengths, start=start)
    print("ALL DONE", len(answers), "answers,", len(cases), "traces,", round(time.time() - start), "s,", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB peak", flush=True)
    for name, ok in report["checks"].items(): print("ok    " if ok else "FAILED", name, flush=True)
    sys.exit(0 if all(report["checks"].values()) else 1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
