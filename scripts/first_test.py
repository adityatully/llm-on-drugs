"""First test of the drugs on the real Qwen3-8B. It checks that the code works. It is not a result.

Usage: python scripts/first_test.py OUTPUT_FOLDER
Same GPU safety as sober_check.py: starts only on an empty GPU, leaves if anyone else appears.
Every step is saved as soon as it is done. It ends with a list of checks, and exit code 1 if one failed.
"""
import json, os, sys, threading, time
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from sober_check import load_questions, require_empty_gpu, yield_to_others  # sets the offline and thread settings

NAME, NEW = "Qwen/Qwen3-8B", 40


def write(path, value):
    """Write to a temporary file, then swap, so a sudden stop cannot destroy earlier results."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def same_run(a, b):
    """Every word and every recorded number is identical."""
    import torch
    return all(torch.equal(a[k], b[k]) if torch.is_tensor(b[k]) else a[k] == b[k] for k in b)


def first_test(model, tok, out, new=NEW, sober_file=ROOT / "results/sober_check.json"):
    import torch
    from drugs import DRUGS, Engine, Row, compare_run, live_run, make_drug, placebo_mismatch, token_kinds
    from drugs.calibrate import as_answer, calibrate, check_mood, load_texts

    dev, report, checks, t0 = model.device, {}, {}, time.time()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def save(key, value):
        report[key] = value
        write(out / "report.json", report)
        print(f"[{time.time() - t0:5.1f} s] {key} done", flush=True)

    # 1. Calibration, from sober answers to prompts that are not among the 10 questions.
    build, held_out, prompts = load_texts(tok, dev)
    normal = []
    for p in prompts:
        ids, start = as_answer(tok, p, "", dev)
        full = model.generate(ids[None], attention_mask=torch.ones_like(ids[None]), max_new_tokens=new,
                              do_sample=False, temperature=None, top_p=None, top_k=None)[0]
        normal.append((full, start))
    cal = calibrate(model, normal, build)
    with open(out / "calibration.tmp", "wb") as f:
        torch.save(cal, f); f.flush(); os.fsync(f.fileno())
    os.replace(out / "calibration.tmp", out / "calibration.pt")
    mood = check_mood(model, cal, held_out)
    checks["mood direction: happy above sad on at least 5 of 6 unseen topics"] = sum(
        p > n for p, n in zip(mood["positive"], mood["negative"])) >= 5
    e = cal["euphoric"]
    save("calibration", {"theta": [round(float(x), 5) for x in cal["theta"]], "gap": e["gap"], "band": e["band"],
                         "typical_norm_min_max": [float(cal["typical_norm"].min()), float(cal["typical_norm"].max())],
                         "held_out_mood": mood})

    question = load_questions(ROOT / "docs/questions.md")[6]["question"]  # question 7, tea
    ids, kinds = token_kinds(tok, question)
    ids, kinds = ids.to(dev), kinds.to(dev)
    engine = Engine(model, cal["typical_norm"])

    # 2. Our engine against transformers, on the same tokens.
    with torch.inference_mode():
        ref = model.generate(ids[None], attention_mask=torch.ones_like(ids[None]), max_new_tokens=new,
                             do_sample=False, temperature=None, top_p=None, top_k=None)[0, len(ids):]
        cache, theirs = model(ids[None], use_cache=True).past_key_values, []
        for t in ref:
            theirs.append(model(t.view(1, 1), past_key_values=cache, use_cache=True).logits[0, -1].float().cpu())
        theirs = torch.stack(theirs)
    ours = compare_run(engine, ids, kinds, ref.tolist(), [Row(), Row(), Row()], [0.0] * len(ref), keep_scores=True)["scores"]
    lp = lambda s: torch.log_softmax(s, -1)
    kl = lambda a, b: float((lp(a).exp() * (lp(a) - lp(b))).sum(-1).max())
    check = {"largest_score_gap": float((ours - theirs[:, None]).abs().max()),
             "largest_kl": float(torch.tensor([kl(theirs, ours[:, r]) for r in range(3)]).max()),  # keeps NaN
             "same_top_word": float((ours.argmax(-1) == theirs.argmax(-1)[:, None]).float().mean()),
             "largest_gap_between_rows": float((ours[:, 0] - ours[:, 2]).abs().max())}
    if Path(sober_file).exists():
        old = json.loads(Path(sober_file).read_text())["answers"][6]["output"]
        check["same_text_as_sober_check"] = len(ref) > 0 and old.startswith(tok.decode(ref, skip_special_tokens=True).rstrip("\ufffd"))
    # Several rows give small bf16 rounding gaps, also between transformers and itself (scripts/rounding_check.py).
    # With one row there is no such excuse: the scores must be equal bit for bit.
    alone = compare_run(engine, ids, kinds, ref.tolist(), [Row()], [0.0] * len(ref), keep_scores=True)["scores"][:, 0]
    checks["one row alone: scores equal transformers bit for bit"] = torch.equal(alone, theirs)
    # Every sober row in batches of 3 and 17 rows. Limits: about twice what transformers differs from itself (max 0.028).
    for rows in (3, 17):
        s = compare_run(engine, ids, kinds, ref.tolist(), [Row() for _ in range(rows)], [0.0] * len(ref), keep_scores=True)["scores"]
        each = [(lp(theirs).exp() * (lp(theirs) - lp(s[:, r]))).sum(-1) for r in range(rows)]
        check[f"{rows}_rows_kl_max_mean"] = [float(torch.stack(each).max()), float(torch.stack(each).mean(1).max())]
    checks["batches of 3 and 17: every sober row within rounding (KL max 0.06, mean 0.005)"] = all(
        check[f"{r}_rows_kl_max_mean"][0] < 0.06 and check[f"{r}_rows_kl_max_mean"][1] < 0.005 for r in (3, 17))
    save("engine_vs_transformers", check)

    # 3. Dose 0, then every drug at half and full dose.
    words = [t for t in ref.tolist() if t not in eos]
    assert words, "the sober model wrote nothing"
    zero = live_run(engine, ids, kinds, None, [0.0] * new, eos)
    differs = next((i for i, (a, b) in enumerate(zip_longest(zero["normal"], words)) if a != b), None)
    save("live_normal_row", {"same_words_as_generate": zero["normal"] == words, "first_difference": differs,
                             "same_words_as_drugged_row": zero["normal"] == zero["drugged"],
                             "largest_change_from_rounding": float(zero["change"].max()),
                             "largest_kl_from_rounding": float(zero["kl"].max())})
    # Words may differ from generate only at a near-tie: transformers must score OUR word within 0.5 of its own winner.
    def lead(i):
        if i == 0 or i > len(theirs): return 99.0
        row = theirs[i - 1]
        return float(row.max() - (row[zero["normal"][i]] if i < len(zero["normal"]) else row[sorted(eos)].max()))
    checks["live normal row writes the same words as generate, up to a near-tie"] = (
        differs is None or lead(differs) <= 0.5)
    short = live_run(engine, ids, kinds, None, [0.0] * 5, eos)
    checks["dose 0 is bit-for-bit the run without a drug, for all 8"] = all(
        same_run(live_run(engine, ids, kinds, make_drug(n, model, cal), [0.0] * 5, eos), short) for n in DRUGS)
    answers = [{"drug": "none", "dose": 0.0, "text": tok.decode(zero["normal"], skip_special_tokens=True)}]
    for name in DRUGS:
        drug = make_drug(name, model, cal)
        for dose in (0.5, 1.0):
            t1 = time.time()
            r = live_run(engine, ids, kinds, drug, [dose] * new, eos)
            answers.append({"drug": name, "dose": dose, "text": tok.decode(r["drugged"], skip_special_tokens=True),
                            "tokens": len(r["drugged"]), "seconds": round(time.time() - t1, 2),
                            "mean_kl": float(r["kl"].mean()), "mean_change": float(r["change"].mean()),
                            "entropy_drugged_normal": r["entropy"].mean(0).tolist(),
                            "finite": bool(torch.isfinite(r["change"]).all() and torch.isfinite(r["kl"]).all())})
            save("answers", answers)

    # 4. Repair every part, and check the placebo lengths, on 10 fixed tokens.
    parts = frozenset((l, p) for l in range(engine.L) for p in range(engine.H + 1))
    layers, few, pairs = frozenset(range(engine.L)), ref.tolist()[:10], {}
    for name in DRUGS:
        drug = make_drug(name, model, cal)
        inside = name not in ("hallucinogen", "euphoric", "placebo")
        fix = dict(repair_parts=parts) if inside else dict(repair_layers=layers)
        rows = [Row(drug=drug, shadow=3), Row(placebo_of=0, shadow=3), Row(drug=drug, shadow=3, **fix), Row()]
        r = compare_run(engine, ids, kinds, few, rows, [0.5] * len(few), keep_scores=True)
        gap = lambda row, base=3: float((r["scores"][:, row] - r["scores"][:, base]).abs().max())
        pairs[name] = {"placebo_length_mismatch": placebo_mismatch(r, rows), "score_gap_drugged": gap(0),
                        "score_gap_repaired": gap(2), "score_gap_drug_vs_placebo": gap(0, 1), "repaired": "all parts" if inside else "all layers",
                        "kl_drug": float(r["kl"][:, 0].mean()), "kl_placebo": float(r["kl"][:, 1].mean())}
        save("repair_and_placebo", pairs)

    each = pairs.values()
    checks["every drug changes the scores"] = all(p["score_gap_drugged"] > 0 and p["kl_drug"] > 0 for p in each)
    checks["repairing everything removes at least 95% of the change"] = all(
        p["score_gap_repaired"] <= 0.05 * p["score_gap_drugged"] for p in each)
    checks["placebo length within 10%"] = all(p["placebo_length_mismatch"] <= 0.1 for p in each)
    checks["placebo is not the drug"] = all(p["score_gap_drug_vs_placebo"] > 0 for p in each)
    noise = float(zero["kl"].mean())  # what rounding alone does
    checks["every drug acts in the live runs, at half and full dose"] = all(a["mean_kl"] > noise for a in answers[1:])
    checks["no NaN or infinity in any answer"] = all(a["finite"] for a in answers[1:])
    save("checks", checks)

    cuda = dev.type == "cuda"
    save("cost", {"total_seconds": round(time.time() - t0, 1), "new_tokens": new,
                  "seconds_per_token": round(sum(a["seconds"] for a in answers[1:]) / sum(a["tokens"] for a in answers[1:]), 3),
                  "peak_gpu_gb_used_and_reserved": [round(f() / 1e9, 2) for f in (
                      torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)] if cuda else None})
    return report


def load_model():
    """Loads Qwen3-8B, only on an empty GPU. Returns tokenizer, model and the settings to save with every result."""
    require_empty_gpu()
    threading.Thread(target=yield_to_others, daemon=True).start()
    import torch, transformers
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rev = Path(try_to_load_from_cache(NAME, "config.json")).parent.name  # one exact version for all files
    tok = AutoTokenizer.from_pretrained(NAME, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(NAME, revision=rev, dtype=torch.bfloat16, attn_implementation="eager",
                                                 device_map={"": 0}).eval()
    return tok, model, {
        "model": NAME, "revision": rev, "dtype": "bf16",
        "attention": "eager", "decoding": "greedy", "drug_seed": 0, "torch": torch.__version__,
        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}


def main(folder):
    out = Path(folder)
    out.mkdir(parents=True)  # a new folder every time, so an old run is never overwritten
    tok, model, setup = load_model()
    write(out / "setup.json", setup)
    checks = first_test(model, tok, out)["checks"]
    for name, ok in checks.items(): print("ok    " if ok else "FAILED", name, flush=True)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main(sys.argv[1])
