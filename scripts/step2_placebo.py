"""Step 2: every drug against its own placebos, reading the same fixed text.

Usage: python scripts/step2_placebo.py FIRST_TEST_FOLDER STEP1_FOLDER OUTPUT_FOLDER VARIANT
Variants: main  = dose 0.6, the drug-free answer as text, placebo direction fixed per part
          fresh = the same with a new random placebo direction at every token
          full  = main at dose 1.0
          own   = main, but the text is the drug's own answer from step 1 (dose 0.6)
For every question: 1 sober row, and for each of 7 drugs the drug + 4 replays + 7 twins.
  replay = the drug's own pushes, same length, turned in a random direction. New seeds for every question.
  twin   = the drug's rule on the row's own state, every push turned. Its seeds stay the same for all questions, like a
           real drug. So under "the direction does not matter", the drug is just one of 8 exchangeable rows.
Pass 1: equal scale: replays have exactly the drug's push lengths, twins use the same rule, so nearly the same lengths. Passes 2-4: size changed until the KL equals the drug's. The best pass is kept.
Extra controls (main, own): Depressant 'even', Anaesthetic with shuffled silence, Hallucinogen k=0 and shuffled cosines.
Saves one file per question, and continues after a stop.
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from sober_check import load_questions

TESTED = ["stimulant", "depressant", "hallucinogen", "dissociative", "deliriant", "anaesthetic", "euphoric"]
OTHERS, WORDS = [("replay", s) for s in range(4)] + [("twin", s) for s in range(7)], 32


def controls(name, kw, start, dose):
    if name == "depressant": return {"even": dict(kw, even=True)}
    if name == "anaesthetic": return {"shuffled": dict(kw, shuffle_plan=(start, dose))}
    if name == "hallucinogen": return {"k0": dict(kw, k=0.0), "shuffled": dict(kw, shuffle=True)}
    return {}


def one_group(engine, model, cal, strengths, names, ids, kinds, tokens, dose, qid, others, fresh, extra):
    """All `names` read `tokens`. Returns {drug: result with maps [36, 33] averaged over tokens}."""
    import torch
    from drugs import Row, compare_run, make_drug, placebo_mismatch
    doses, N, out = [dose] * len(tokens), len(others), {n: {} for n in names}
    drugs = {n: make_drug(n, model, cal, 0, **strengths[n]) for n in names}
    scale, history = {(n, i): 1.0 for n in names for i in range(N)}, {(n, i): [] for n in names for i in range(N)}

    def other(n, i, d):
        kind, s = others[i]
        if kind == "replay":
            return Row(placebo_of=d, shadow=0, placebo_seed=1000 * qid + s, placebo_fresh=fresh, scale=scale[n, i])
        return Row(drug=drugs[n], shadow=0, twin_seed=500_000 + 100 * TESTED.index(n) + s, scale=scale[n, i])

    for step in range(1, 5):
        rows, where = [Row()], {}
        for n in names:
            where[n] = d = len(rows)
            rows += [Row(drug=drugs[n], shadow=0)] + [other(n, i, d) for i in range(N)]
            if extra and step == 1:
                for label, ckw in controls(n, strengths[n], len(ids), doses).items():
                    where[n, label] = len(rows)
                    rows.append(Row(drug=make_drug(n, model, cal, 0, **ckw), shadow=0))
        r = compare_run(engine, ids, kinds, tokens, rows, doses)
        assert torch.isfinite(r["arrived"]).all() and torch.isfinite(r["kl"]).all()
        length = r["injected"].mean((0, 2, 3)).tolist()  # mean push length per row
        arrived, change, kl = r["arrived"].mean(0), r["change"].mean(0), r["kl"].mean(0).tolist()
        for n in names:
            d = where[n]; rest = slice(d + 1, d + 1 + N)
            off = lambda k: abs(torch.log(torch.tensor(max(k, 1e-9) / max(kl[d], 1e-9)))).item()
            if step == 1:
                replays = [i for i in range(N) if others[i][0] == "replay"]
                out[n] = {"others": [k for k, _ in others], "kl_drug": kl[d], "kl_drug_per_token": r["kl"][:, d].clone(),
                          "length_drug": length[d], "length_others": length[rest],
                          "drug": arrived[d].clone(), "drug_change": change[d].clone(),
                          "length_mismatch": placebo_mismatch({"injected": r["injected"][:, d:d + 1 + len(replays)]},
                                                              [rows[d]] + [Row(placebo_of=0) for _ in replays]) if replays else 0.0,
                          "equal_scale": {"maps": arrived[rest].clone(), "kl": kl[rest]},
                          "equal_kl": {"maps": arrived[rest].clone(), "kl": kl[rest], "scale": [1.0] * N},
                          "controls": {k[1]: {"map": arrived[i].clone(), "kl": kl[i]}
                                       for k, i in where.items() if isinstance(k, tuple) and k[0] == n}}
            for i in range(N):
                best, got = out[n]["equal_kl"], kl[d + 1 + i]
                if off(got) < off(best["kl"][i]):  # keep the closest pass for each row, not the last one
                    best["maps"][i], best["kl"][i], best["scale"][i] = arrived[d + 1 + i], got, scale[n, i]
                h = history[n, i]; h.append((scale[n, i], max(got, 1e-9)))
                near, slope = sorted(h, key=lambda p: off(p[1]))[:2], 2.0
                if len(near) == 2 and abs(near[0][0] / near[1][0] - 1) > 1e-3:  # straight line in log(size), log(KL)
                    slope = float(torch.log(torch.tensor(near[0][1] / near[1][1])) / torch.log(torch.tensor(near[0][0] / near[1][0])))
                    slope = min(max(slope, 0.7), 4.0)
                scale[n, i] = min(max(near[0][0] * (max(kl[d], 1e-9) / near[0][1]) ** (1 / slope), 0.02), 30.0)
    return out


def main(first, step1, out, variant):
    first, step1, out = Path(first), Path(step1), Path(out) / variant
    assert variant in ("main", "fresh", "full", "own")
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    assert strengths["euphoric"] == strengths["placebo"]
    dose = 1.0 if variant == "full" else 0.6
    others = [o for o in OTHERS if variant != "fresh" or o[0] == "replay"]
    out.mkdir(parents=True, exist_ok=True)
    tok, model, setup = load_model()
    want = {"setup": setup, "strengths": strengths, "dose": dose, "words": WORDS, "others": [f"{k} {s}" for k, s in others], "variant": variant}
    if (out / "settings.json").exists():
        if json.loads((out / "settings.json").read_text()) != want: sys.exit("STOP: other settings in this folder.")
    else: write(out / "settings.json", want)
    import torch
    from drugs import Engine, multi_run, token_kinds
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    engine, eos = Engine(model, cal["typical_norm"]), set(model.generation_config.eos_token_id)
    t0 = time.time()
    for q in load_questions(ROOT / "docs/questions.md"):
        path = out / f"q{q['id']:02d}.pt"
        if path.exists(): continue
        ids, kinds = (x.to(model.device) for x in token_kinds(tok, q["question"]))
        if variant == "own":
            own = torch.load(step1 / f"q{q['id']:02d}_dose060.pt", weights_only=True)
            groups = [([n], own[n]["tokens"][:WORDS]) for n in TESTED]
        else:
            groups = [(TESTED, multi_run(engine, ids, kinds, [(None, (), ())], [0.0] * WORDS, eos)[0]["normal"])]
        res = {}
        for names, tokens in groups:
            res.update(one_group(engine, model, cal, strengths, names, ids, kinds, tokens, dose, q["id"], others,
                                 variant == "fresh", variant in ("main", "own")))
            for n in names: res[n]["words"] = len(tokens)
        torch.save(res, str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)
        print(f"[{time.time() - t0:5.0f} s] {variant} question {q['id']} | KL drug / placebos at equal KL: " + ", ".join(
            f"{n[:5]} {res[n]['kl_drug']:.2f}/{min(res[n]['equal_kl']['kl']):.2f}-{max(res[n]['equal_kl']['kl']):.2f}" for n in TESTED), flush=True)
    print("ALL DONE", variant, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
