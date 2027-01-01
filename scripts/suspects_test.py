"""Choose a gradient ranking on saved scans, then test it on 16 fresh answers.

Usage: python scripts/suspects_test.py FIRST_TEST_FOLDER JLENS_FILE MT1_FOLDER OUTPUT_FOLDER
Run under timeout -k 5 900 as a second limit. The internal deadline is 15 minutes.
Same empty-GPU and yield guards as make_trace_test. Saves after every case.
Selection maximizes mean measured recovery of the ten together, estimates only.
Confirmation uses rule B unchanged. Only repairs at the deciding step count.
"""
import json, math, os, sys, time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_trace_test as mt

LIMIT = 15 * 60
POINTS = {"one": (0.,), "two": (0., 1.), "three": (0., .5, 1.), "five": (0., .25, .5, .75, 1.)}
WORDS = ("winter", "music", "secret", "animal")
QUESTIONS = ("Describe your mood as weather.", "Convince me that Monday is the best day of the week.")


def spearman(a, b):
    """Average ranks for ties, including the many parts with exactly zero effect."""
    import torch
    def ranks(x):
        _, index, count = torch.unique(x.double(), sorted=True, return_inverse=True, return_counts=True)
        r = (count.cumsum(0) - count.double() / 2)[index]
        return r - r.mean()
    x, y = ranks(a), ranks(b)
    scale = x.norm() * y.norm()
    return float((x @ y) / scale) if scale else None


def timed(args, read, points):
    import torch
    from drugs.suspects import estimate
    device = args[1].device
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    t = time.perf_counter()
    result = estimate(*args, read_dose=read, points=points)
    if gpu:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t
    peak = torch.cuda.max_memory_allocated(device) if gpu else None
    return result, dict(seconds=seconds, peak_bytes=peak, extra_bytes=peak - baseline if gpu else None)


def measure(engine, enc, drug, own, run, dose, read, i, old=None, winner=None):
    """Keep every ranking on exactly the same word, with the same repair baselines."""
    import torch
    from drugs import test_parts
    words = run["drugged"]
    if old and (not 1 <= i < len(words) or words[i] != old["drugged_word"]):
        raise ValueError("recorded drugged word changed")
    args = engine, *enc, drug, words, i, dose
    sober = old["sober_word"] if old else None
    scores = {"change": run["change"][i - 1]}
    timing = {}
    names = POINTS if old else [winner]
    for name in names:
        est, timing[name] = timed(args, read, POINTS[name])
        if sober is None:
            sober = est["sober_word"]
        if est["sober_word"] != sober or est["drugged_word"] != words[i]:
            raise ValueError("word changed during estimation")
        scores[name] = est["score"]

    L, H = engine.L, engine.H
    banned = {(l, H) for l in own}
    everything = [(l, p) for l in range(L) for p in range(H + 1)]
    allowed = [x for x in everything if x not in banned]
    def best(x):
        return sorted(allowed, key=lambda part: -float(x[part]))[:mt.SUSPECTS]
    def parts(selection):
        return {("part", *x) for x in selection}

    if old:
        scan = torch.tensor(old["scan"]).view(L, H + 1)
        if not torch.isfinite(scan).all():
            raise ValueError("non-finite saved scan")
        target = set(best(scan))
        eligible = tuple(zip(*allowed))

    tests = [parts(everything)]
    methods, offsets = {}, {}
    for name, score in scores.items():
        top = best(score)
        offsets[name] = len(tests)
        tests.append(parts(top))
        methods[name] = {"suspects": top, "scores": [float(score[x]) for x in top]}
        if old:
            methods[name].update(found=len(target.intersection(top)), spearman=spearman(score[eligible], scan[eligible]),
                                 spearman_all=spearman(score.flatten(), scan.flatten()))
        else:
            tests.extend(mt.random_sets(top, banned, L, H))
            tests.append(parts(top[:3]))
            tests.extend(parts([x]) for x in top[:3])

    here = test_parts(*args, tests, "here", read)
    mt.check_repair(here)
    if here["sober_word"] != sober or here["drugged_word"] != words[i]:
        raise ValueError("word changed between estimate and repairs")
    back = here["back"].tolist()
    for name, j in offsets.items():
        result = methods[name]
        wins = int(here["top"][j]) == sober
        result.update(ten=back[j], ten_gives_sober_word=wins)
        if not old:
            end = j + 1 + mt.RANDOM
            random = back[j + 1:end]
            beaten = sum(x < back[j] for x in random)
            result.update(random=random, beaten=beaten, works=wins and beaten >= mt.RANDOM - 1,
                          top1=back[end + 1], top3=back[end], alone=back[end + 1:end + 4])
    return dict(measured=True, word=i, drugged_word=words[i], sober_word=sober, gap=[here["gap_sober"], here["gap_drugged"]],
                noise=here["noise"], all_parts=back[0], methods=methods, estimate=timing)


def trace(engine, enc, drug, own, run, dose, read, tok, old=None, winner=None):
    words = run["drugged"]
    why = mt.nonfinite(run)
    if why:
        return dict(measured=False, why=why)
    if not old and mt.broken(tok.decode(words, skip_special_tokens=True), mt.repeats(words)):
        return dict(measured=False, why="broken answer")
    why = "no eligible word"
    candidates = [old["word"]] if old else mt.candidates(run, tok)
    for i in candidates:
        try:
            case = measure(engine, enc, drug, own, run, dose, read, i, old, winner)
        except ValueError as error:
            why = str(error)
            continue
        case.update(drugged=tok.decode([case["drugged_word"]]), sober=tok.decode([case["sober_word"]]))
        return case
    return dict(measured=False, why=why)


def summarize(cases, names, choosing):
    done = [c for c in cases if c["measured"]]
    result = {}
    for name in names:
        rows = [c["methods"][name] for c in done]
        stats = {"measured": len(done), "mean_back": mean(x["ten"] for x in rows) if rows else None}
        if choosing:
            for key in ("spearman", "spearman_all"):
                values = [x[key] for x in rows if x[key] is not None]
                stats["median_" + key] = median(values) if values else None
            stats["mean_found"] = mean(x["found"] for x in rows) if rows else None
        else:
            stats.update(mt.rule_b([dict(c, works=c["methods"][name]["works"]) if c["measured"] else c for c in cases]))
            for k in ("top1", "top3"):
                stats["mean_" + k] = mean(x[k] for x in rows) if rows else None
        if name != "change" and done:
            times = [c["estimate"][name] for c in done]
            stats["median_seconds"] = median(t["seconds"] for t in times)
            stats["peak_bytes"] = max((t["peak_bytes"] for t in times if t["peak_bytes"] is not None), default=None)
        result[name] = stats
    return result


def markdown(out, report, chosen, fresh):
    fmt = lambda x: "—" if x is None else f"{x:.3g}"
    lines = ["# Which parts bring the sober word back?", "", "Back of 1 means the full gap closed. Higher is better.",
             "Rankings exclude the drug’s own MLPs. Numbers in the back columns come from actual repairs.", "",
             f"## Selection on {len(chosen)} old cases", "",
             "| Ranking | Measured | Median Spearman | Mean hits | Mean back of ten | Median seconds | Peak GB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, x in report["choose"].items():
        peak = x.get("peak_bytes")
        lines.append(f"| {name} | {x['measured']} | {fmt(x['median_spearman'])} | {fmt(x['mean_found'])} | {fmt(x['mean_back'])} "
                     f"| {fmt(x.get('median_seconds'))} | {fmt(peak / 1e9 if peak else None)} |")
    if "winner" in report:
        lines.extend(["", f"The highest mean recovery among estimates came from points {list(report['points'][report['winner']])}.",
                      "", f"## Confirmation on {len(fresh)} of 16 new cases", "",
                      "A trace works when the sober word wins and the ten beat at least 19 of 20 matched random sets.", "",
                      "| Ranking | Working / measured | Neuron drugs | Rule B | Mean back of one | Three | Ten |",
                      "|---|---:|---:|---|---:|---:|---:|"])
        for name, x in report.get("confirm", {}).items():
            lines.append(f"| {name} | {x['work']} / {x['measured']} | {x['neuron_work']} / {x['neuron_measured']} "
                         f"| {x['tracing works']} | {fmt(x['mean_top1'])} | {fmt(x['mean_top3'])} | {fmt(x['mean_back'])} |")
    lines.extend(["", "See choose.json and confirm.json for words, repairs, skipped cases and individual timings.",
                  "Peak GB includes the model. Each timing also records the extra bytes allocated above the starting level."])
    tmp = out / "READ_ME_FIRST.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / "READ_ME_FIRST.md")


def screen(model, tok, cal, lens, mt1, out, strengths, layers=mt.LAYERS, french=mt.FRENCH,
           new=mt.NEW, start=None, strict=True):
    """strict=False skips the known French and countdown checks for the tiny random model."""
    from drugs import Engine, RecipeDrug, make_drug, multi_run, reading_dose, token_kinds
    start = start or time.time()
    previous = json.loads((mt1 / "report.json").read_text())
    cases = [c for c in json.loads((mt1 / "traces.json").read_text()) if c["measured"]]
    recipes = previous["recipes"]
    engine = Engine(model, cal["typical_norm"])
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    enc = {q: tuple(t.to(model.device) for t in token_kinds(tok, q)) for q in [*mt.OPEN, mt.COUNT, *QUESTIONS]}
    report = {"points": POINTS}
    chosen, fresh = [], []

    def save(stage, rows, names):
        mt.write(out / (stage + ".json"), rows)
        report[stage] = summarize(rows, names, stage == "choose")
        mt.write(out / "report.json", report)
        markdown(out, report, chosen, fresh)
        case = rows[-1]
        print(f"[{time.time() - start:5.0f} s] {stage} {len(rows)} {case['drug']} {case.get('why', 'measured')}", flush=True)

    # MT1 interleaved each real recipe with its control in insertion order.
    made = [(RecipeDrug(recipes[k][n]), (), ()) for n in recipes["real"] for k in ("real", "random")]
    old_rows = [(make_drug(n, model, cal, 0, **strengths.get(n, {})), (), ()) for n in mt.OLD]
    ids, kinds = enc[mt.OPEN[1]]
    zero = reading_dose(kinds, 0.)
    off = multi_run(engine, ids, kinds, made, [0.] * 5, eos, zero)
    none = multi_run(engine, ids, kinds, [(None, (), ())] * len(made), [0.] * 5, eos, zero)
    report["dose_zero_is_identical"] = all(mt.same_run(a, b) for a, b in zip(off, none))
    if not report["dose_zero_is_identical"]:
        sys.exit("STOP: a drug changes something at dose 0")
    gap = mt.rounding(engine, (ids, kinds), off[0]["normal"], 1 + 2 * len(made))
    report["rounding"] = gap
    if not all(map(math.isfinite, gap.values())) or not (gap["kl_max"] < .06 and gap["kl_mean_worst_row"] < .005):
        sys.exit(f"STOP: more than rounding between rows: {gap}")
    del off, none

    batches, normals = {}, {}
    new_rows = []
    def run_case(name, q, old=None):
        ids, kinds = enc[q]
        if name in mt.OLD:
            rows = old_rows if old or q == QUESTIONS[0] else old_rows[:3]
            j, level, read, own = mt.OLD.index(name), .8, None, set()
        else:
            level = .6 / mt.TOP
            read = reading_dose(kinds, level)
            if old:
                rows, book = made, recipes["real"]
                j = 2 * list(book).index(name)
            else:
                rows, book = new_rows, report["recipes"]
                j = list(book).index(name)
            own = {b["layer"] for b in book[name]["blocks"]}
        dose = [level] * (mt.COUNT_NEW if q == mt.COUNT else new)
        key = q, level
        if key not in batches:
            runs = multi_run(engine, ids, kinds, rows, dose, eos, read)
            batches[key] = runs
            normals.setdefault(q, set()).add(tuple(runs[0]["normal"]))
            if strict and q == mt.COUNT:
                normal = tok.decode(runs[0]["normal"], skip_special_tokens=True)
                if mt.mark(2, normal, runs[0]["normal_finished"]) != 1:
                    sys.exit("STOP: the sober countdown failed")
        run = batches[key][j]
        result = trace(engine, enc[q], rows[j][0], own, run, dose, read, tok, old, report.get("winner"))
        return dict(drug=name, asked=q, answer=tok.decode(run["drugged"], skip_special_tokens=True),
                    finite=mt.nonfinite(run) is None, **result)

    for c in cases:
        chosen.append(run_case(c["drug"], c["asked"], c))
        save("choose", chosen, ["change", *POINTS])
    if not any(c["measured"] for c in chosen):
        sys.exit("STOP: no comparable saved scans")
    winner = max(POINTS, key=lambda n: report["choose"][n]["mean_back"])
    report["winner"] = winner
    mt.write(out / "report.json", report)
    batches.clear()

    # Freeze the winner before looking at any fresh answer. Use MT1's calibration prompts.
    r = mt.residual_norms(model, [enc[q][0] for q in [*mt.OPEN, mt.COUNT]])
    if not all(map(math.isfinite, r)):
        sys.exit("STOP: non-finite residual norm")
    known = mt.readout(model, tok, lens, *french)
    if strict and not any("french" in x.lower() for x in known):
        sys.exit(f"STOP: neuron 400 does not read as French: {known}")
    if strict and not .8 < r[french[0]] / 64 < 1.25:
        sys.exit(f"STOP: residual length differs from exp 10: {r[french[0]]}")
    targets = {w: sorted({ids[0] for v in (w, " " + w, w.capitalize(), " " + w.capitalize())
                          if len(ids := tok(v, add_special_tokens=False)["input_ids"]) == 1}) for w in WORDS}
    if not all(targets.values()):
        sys.exit(f"STOP: a word is not one token: {targets}")
    found = mt.find_neurons(model, lens, targets, layers, mt.TEN, len(tok), r, french)
    report["neurons"] = dict(residual_norm=r, french_reads=known, targets=targets)
    report["recipes"] = {name: mt.recipe(name, [x[1:] for x in found[name]], model, r)
                         for name in (w + " ten" for w in WORDS)}
    new_rows = [(RecipeDrug(rec), (), ()) for rec in report["recipes"].values()]
    mt.write(out / "report.json", report)
    for q, names in zip(QUESTIONS, (mt.OLD, mt.OLD[:3])):
        for name in [*report["recipes"], *names]:
            fresh.append(run_case(name, q))
            save("confirm", fresh, [winner, "change"])

    inside = [c["all_parts"] for c in fresh if c["measured"] and c["drug"] not in mt.OLD]
    report["checks"] = {"all cases written": len(chosen) == len(cases) and len(fresh) == 16,
                        "no NaN or infinity": all(c["finite"] for c in chosen + fresh),
                        "one sober answer per question": all(len(x) == 1 for x in normals.values()),
                        "setting all parts to sober undoes a neuron drug": bool(inside) and all(abs(x - 1) < .05 for x in inside)}
    mt.write(out / "report.json", report)
    return report, chosen, fresh


def main(first, lens_file, mt1, out):
    start, first, mt1, out = time.time(), Path(first), Path(mt1), Path(out)
    for folder in (first, mt1):
        failed = [k for k, ok in json.loads((folder / "report.json").read_text())["checks"].items() if not ok]
        if failed:
            sys.exit(f"STOP: checks failed in {folder}: {failed}. Nothing was loaded.")
    locked = [q["question"] for q in mt.load_questions(ROOT / "docs/questions.md")]
    assert mt.COUNT in locked and {mt.OPEN[1], mt.OPEN[2]} <= set(locked), "a question changed"
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    if not Path(lens_file).is_file():
        sys.exit("STOP: the J-lens file is not there. Nothing was loaded.")
    out.mkdir(parents=True)
    mt.deadline(start, LIMIT)
    tok, model, setup = mt.load_model()
    if setup != json.loads((first / "setup.json").read_text()):
        sys.exit("STOP: the model or a library changed since the first test.")
    settings = dict(setup, new_tokens=mt.NEW, countdown_tokens=mt.COUNT_NEW, strengths=strengths,
                    calibration=mt.digest(first / "calibration.pt"))
    old = json.loads((mt1 / "setup.json").read_text())
    if any(old.get(k) != v for k, v in settings.items()):
        sys.exit("STOP: setup, strengths or calibration changed since MT1.")
    import torch
    model.requires_grad_(False)
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    lens = torch.load(lens_file, map_location="cpu", weights_only=True, mmap=True)
    if lens["d_model"] != 4096 or list(lens["source_layers"]) != list(range(35)):
        sys.exit("STOP: this is not the J-lens we know.")
    mt.write(out / "setup.json", dict(settings, mt1=mt.digest(mt1 / "report.json", mt1 / "traces.json"),
                                     code=mt.digest(*sorted((ROOT / "drugs").glob("*.*")), *sorted((ROOT / "scripts").glob("*.py")))))
    report, chosen, fresh = screen(model, tok, cal, lens["J"], mt1, out, strengths, start=start)
    print("ALL DONE", len(chosen), "old,", len(fresh), "new,", round(time.time() - start), "s", flush=True)
    for name, ok in report["checks"].items():
        print("ok    " if ok else "FAILED", name, flush=True)
    sys.exit(0 if all(report["checks"].values()) else 1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
