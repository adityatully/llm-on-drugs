"""Step 3: does setting parts back to normal bring the answer back?

Usage: python scripts/step3_repair.py FIRST_TEST_FOLDER STEP1_FOLDER OUTPUT.json [dose, e.g. 0.6]
Cases: 7 drugs x questions 4, 7, 9 = 21. Only heads and MLPs are repaired. The residual stream is never copied, because
copying it always brings the answer back (a mathematical fact, not a finding).
1. Scan, on the drug's own text from step 1: repair every layer alone (its 33 parts), and the 40 single parts with the
   largest change. Score = share of the drug's KL that the repair removes, on the same words.
2. Live: write the answer again with the best part, the best layer, and the top 3, 9 and 18 layers repaired.
   Score = share of positions with the same word-piece as the normal answer, without piece 0. Compare it with "nothing".
   This is a strict score: one extra word shifts all that follows, although the answer may be fine. So read the texts too.
"best part" = best of the 40 scanned parts, not of all 1,188. "top k layers" = the k layers that were best alone; together
they need not be the best k. Both were chosen on this same text, so their KL score is a bit too good.
Shares of a KL under 0.05 are marked too_small: there is almost no drug effect to remove.
A repair that removes KL on fixed words can still fail live, because one different word changes all that follows.
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from sober_check import load_questions

DRUGS7 = ["stimulant", "depressant", "hallucinogen", "dissociative", "deliriant", "anaesthetic", "euphoric"]
QUESTIONS, WORDS, LIVE, SCAN, MIN_KL = (4, 7, 9), 30, 100, 40, 0.05


def same(a, b):
    a, b = a[1:], b[1:]  # word-piece 0 is always the normal one
    n = max(len(a), len(b))
    return sum(x == y for x, y in zip(a, b)) / n if n else 1.0


def main(first, step1, out, dose="0.6"):
    first, step1, out, dose = Path(first), Path(step1), Path(out), float(dose)
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    tok, model, setup = load_model()
    import torch
    from drugs import Engine, Row, compare_run, make_drug, multi_run, token_kinds
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    engine, eos = Engine(model, cal["typical_norm"]), set(model.generation_config.eos_token_id)
    L, P, t0 = engine.L, engine.H + 1, time.time()
    layer = lambda l: frozenset((l, p) for p in range(P))
    res = {"setup": setup, "strengths": strengths, "dose": dose, "cases": []}
    for q in [q for q in load_questions(ROOT / "docs/questions.md") if q["id"] in QUESTIONS]:
        ids, kinds = (x.to(model.device) for x in token_kinds(tok, q["question"]))
        saved = torch.load(step1 / f"q{q['id']:02d}_dose{round(dose * 100):03d}.pt", weights_only=True)
        for name in DRUGS7:
            drug = make_drug(name, model, cal, 0, **strengths[name])
            words = saved[name]["tokens"][:WORDS]
            change = saved[name]["change"][:len(words)].mean(0)
            top = [divmod(int(i), P) for i in change.flatten().topk(min(SCAN, L * P)).indices]
            rows = [Row(), Row(drug=drug, shadow=0)] + [Row(drug=drug, shadow=0, repair_parts=layer(l)) for l in range(L)] \
                + [Row(drug=drug, shadow=0, repair_parts=frozenset({p})) for p in top]
            kl = compare_run(engine, ids, kinds, words, rows, [dose] * len(words))["kl"].mean(0)
            gain = (1 - kl / kl[1].clamp_min(1e-9)).tolist()
            layers, parts = gain[2:2 + L], gain[2 + L:]
            order = sorted(range(L), key=lambda l: -layers[l])
            best = top[max(range(len(top)), key=lambda i: parts[i])]
            fixes = {"nothing": frozenset(), "best part": frozenset({best}), "best layer": layer(order[0])}
            for k in (3, 9, 18):
                if k <= L: fixes[f"top {k} layers"] = frozenset().union(*(layer(l) for l in order[:k]))
            fixes["all parts"] = frozenset().union(*(layer(l) for l in range(L)))
            runs = multi_run(engine, ids, kinds, [(drug, f, ()) for f in fixes.values()], [dose] * LIVE, eos)
            res["cases"].append({
                "question": q["id"], "drug": name, "kl": float(kl[1]), "too_small": bool(kl[1] < MIN_KL),
                "same_as_step1": same(runs[0]["drugged"], saved[name]["tokens"]),  # check: the same drug as in step 1, up to rounding "best_part": list(best), "best_layer": order[0],
                "kl_removed": {"best part": max(parts), "best layer": layers[order[0]], "per layer": [round(x, 4) for x in layers],
                               "scanned parts": [[*p, round(g, 4)] for p, g in zip(top, parts)]},
                "normal": tok.decode(runs[0]["normal"], skip_special_tokens=True),
                "live": {k: {"same_as_normal": same(r["drugged"], r["normal"]), "text": tok.decode(r["drugged"], skip_special_tokens=True)}
                         for k, r in zip(fixes, runs)}})
            write(out, res)
            c = res["cases"][-1]
            print(f"[{time.time() - t0:4.0f} s] q{q['id']} {name:13s} KL {c['kl']:.2f}{' TOO SMALL' if c['too_small'] else ''} (step 1 again {c['same_as_step1']:.0%}) removed: part {best} {max(parts):.0%}, layer {order[0]} "
                  f"{layers[order[0]]:.0%} | same words live: " + ", ".join(f"{k} {v['same_as_normal']:.0%}" for k, v in c["live"].items()), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
