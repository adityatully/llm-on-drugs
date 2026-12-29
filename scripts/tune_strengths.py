"""Tries several maximum strengths per drug, always at 100% dose. For choosing 100% = just past the breaking point.

Usage: python scripts/tune_strengths.py FIRST_TEST_FOLDER OUTPUT.json GRID.json [question numbers, e.g. 1,4,7,9] [new tokens]
GRID.json: {"stimulant": [{"strength": 0.1}, ...], ...}. Each entry is given to make_drug.
Saves every text with three numbers: kl (sober vs drugged choice), surprise (mean nats the sober model needs for
the drugged words) and repeats (share of 4-word-piece sequences that already appeared).
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from sober_check import load_questions


def repeats(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def main(first, out, grid, questions="1,4,7,9", new=60):
    first, grid = Path(first), json.loads(Path(grid).read_text())
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    tok, model, setup = load_model()
    import torch
    from drugs import Engine, make_drug, multi_run, token_kinds
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    engine = Engine(model, cal["typical_norm"])
    eos = set(model.generation_config.eos_token_id)
    configs = [(name, kw) for name, kws in grid.items() for kw in kws]
    drugs, res = [make_drug(n, model, cal, 0, **kw) for n, kw in configs], {"setup": setup, "rows": []}
    qs = {q["id"]: q for q in load_questions(ROOT / "docs/questions.md")}
    t0 = time.time()
    for qid in map(int, questions.split(",")):
        ids, kinds = (x.to(0) for x in token_kinds(tok, qs[qid]["question"]))
        for i in range(0, len(drugs), 12):
            runs = multi_run(engine, ids, kinds, [(d, (), ()) for d in drugs[i:i + 12]], [1.0] * int(new), eos)
            for (name, kw), r in zip(configs[i:i + 12], runs):
                res["rows"].append({"drug": name, "setting": kw, "question": qid, "text": tok.decode(r["drugged"]),
                                    "same_as_normal": r["drugged"] == r["normal"], "kl": float(r["kl"].mean()),
                                    "surprise": float(r["surprise"].mean()), "repeats": repeats(r["drugged"])})
            write(Path(out), res)
            print(f"[{time.time() - t0:5.0f} s] question {qid}, {i + len(runs)}/{len(drugs)} settings", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
