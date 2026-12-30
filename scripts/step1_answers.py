"""Step 1: 8 drugs x 5 doses x 10 questions = 400 answers, greedy, up to 100 tokens each.

Usage: python scripts/step1_answers.py FIRST_TEST_FOLDER OUTPUT_FOLDER [STRENGTHS.json]
FIRST_TEST_FOLDER: output of first_test.py. Its checks must all have passed. Its calibration is used here.
Other questions: python scripts/step1_answers.py FIRST_TEST_FOLDER OUTPUT_FOLDER drugs/strengths.json QUESTIONS.md 0.4,0.6,0.8
STRENGTHS.json (optional): {"stimulant": {"strength": 0.3}, ...}. Without it, drugs/strengths.json is used (tuned 2026-12-30).

One batch = one question at one dose, with all 8 drugs: 1 normal row + 8 x (drugged, shadow) = 17 rows.
So the whole run is 50 batches. Each batch is saved when done. If the run is stopped, because another job needs
the GPU, start it again with the same arguments and it goes on where it was.
"""
import hashlib, json, os, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from sober_check import load_questions
from tune_strengths import repeats

DOSES, NEW, SEED = (0.2, 0.4, 0.6, 0.8, 1.0), 100, 0


def digest(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode() + b"\0" + Path(p).read_bytes())
    return h.hexdigest()[:16]


def settings(first, strengths, questions, doses):
    """Everything that decides the answers. A run may only be continued with exactly the same settings."""
    return {"model": json.loads((first / "setup.json").read_text()), "doses": list(doses), "max_new_tokens": NEW, "seed": SEED, "strengths": strengths,
            "calibration": digest(first / "calibration.pt"), "questions": digest(questions),
            "code": digest(*sorted((ROOT / "drugs").glob("*.py")), *sorted((ROOT / "scripts").glob("*.py")))}


def answers(model, tok, cal, out, strengths, questions, doses, new=NEW):
    import torch
    from drugs import DRUGS, Engine, make_drug, multi_run, token_kinds
    assert set(strengths) <= set(DRUGS), f"unknown drug in the strengths: {set(strengths) - set(DRUGS)}"
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    engine = Engine(model, cal["typical_norm"])
    drugs = {n: make_drug(n, model, cal, SEED, **strengths.get(n, {})) for n in DRUGS}
    text = lambda ids: tok.decode(ids, skip_special_tokens=True)
    all_answers = []
    for q in questions:
        ids, kinds = (x.to(model.device) for x in token_kinds(tok, q["question"]))
        for dose in doses:
            name = f"q{q['id']:02d}_dose{round(dose * 100):03d}"
            if not all((out / f"{name}{end}").exists() for end in (".json", ".pt")):  # both, or do it again
                t0 = time.time()
                runs = multi_run(engine, ids, kinds, [(d, (), ()) for d in drugs.values()], [dose] * new, eos)
                maps, batch = {}, []
                for drug, r in zip(drugs, runs):
                    assert all(torch.isfinite(r[k]).all() for k in ("change", "arrived", "kl", "entropy", "surprise")), (name, drug)
                    maps[drug] = {"tokens": r["drugged"], **{k: r[k].float() for k in ("change", "arrived", "mass", "kl", "entropy", "surprise")}}
                    batch.append({"question": q["id"], "drug": drug, "dose": dose, "text": text(r["drugged"]),
                                  "new_tokens": len(r["drugged"]), "finished": r["finished"],
                                  "mean_kl": float(r["kl"].mean()) if len(r["kl"]) else None,
                                  "mean_surprise": float(r["surprise"].mean()) if len(r["kl"]) else None,
                                  "repeats": repeats(r["drugged"])})
                normal = {"text": text(runs[0]["normal"]), "finished": runs[0]["normal_finished"]}
                with open(out / "maps.tmp", "wb") as f:  # change [T, 36, 33] for step 2, large: stays on the machine
                    torch.save(maps, f); f.flush(); os.fsync(f.fileno())
                os.replace(out / "maps.tmp", out / f"{name}.pt")
                write(out / f"{name}.json", {"normal": normal, "answers": batch, "seconds": round(time.time() - t0, 1)})
                print(f"{name} done in {time.time() - t0:.1f} s", flush=True)
            saved = json.loads((out / f"{name}.json").read_text())
            all_answers.append({"question": q, "dose": dose, **saved})
    return all_answers


def collect(batches, used):
    """One small file for the reading page."""
    questions = []
    for b in batches:
        if not questions or questions[-1]["id"] != b["question"]["id"]:
            questions.append({**b["question"], "normal": b["normal"], "other_normals": []})
        # bf16 rounding could make the normal answer depend on its neighbors in the batch. Show it, do not hide it.
        elif b["normal"] != questions[-1]["normal"]:
            questions[-1]["other_normals"].append({"dose": b["dose"], **b["normal"]})
    return {"settings": used, "questions": questions, "answers": [a for b in batches for a in b["answers"]],
            "seconds": round(sum(b["seconds"] for b in batches), 1)}


def main(first, out, strengths=None, questions=None, doses=None):
    first, out = Path(first), Path(out)
    file = Path(questions or ROOT / "docs/questions.md")
    questions, doses = load_questions(file, locked=questions is None), tuple(float(x) for x in doses.split(",")) if doses else DOSES
    assert all(0 < x <= 1 for x in doses) and len({round(x * 100) for x in doses}) == len(doses), "doses must differ and be in (0, 1]"
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed:
        sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    strengths = json.loads(Path(strengths or ROOT / "drugs/strengths.json").read_text())
    if strengths.get("euphoric") != strengths.get("placebo"):
        sys.exit("STOP: the placebo must have the same settings as the euphoric, or it is not its placebo.")
    want = settings(first, strengths, file, doses)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "settings.json").exists():
        if json.loads((out / "settings.json").read_text()) != want:
            sys.exit("STOP: this folder holds answers made with other settings. Use a new folder.")
    elif any(out.glob("q*")):
        sys.exit("STOP: this folder holds answers without their settings. Use a new folder.")
    else:
        write(out / "settings.json", want)
    tok, model, setup = load_model()
    if setup != want["model"]:
        sys.exit(f"STOP: the model or a library changed since the first test. Then: {want['model']}. Now: {setup}.")
    import torch
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    result = collect(answers(model, tok, cal, out, strengths, questions, doses), want)
    from drugs import DRUGS
    assert len(result["answers"]) == len(questions) * len(doses) * len(DRUGS)
    write(out / "answers.json", result)
    print("ALL DONE", len(result["answers"]), "answers,", result["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
