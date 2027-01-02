"""python scripts/drug_test.py --out NEW_FOLDER [--drug NAME] [--tiny]"""
import argparse
from copy import copy
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from candidates_test import deadline, rounding
from step2_placebo import next_scale
from amnesia_test import KS, LOW, N, works
from drug_test_score import NO_DATA, self_check, verdict

import torch
import transformers
from drugs import Amnesia, Engine, Row, compare_run, make_drug, token_kinds
from drugs.amnesia import copy_scores, head_sizes, random_texts, read_twice, top_heads
from drugs.calibrate import calibrate, load_texts
from drugs.mechanisms import OWN, USER

QUESTIONS = ROOT / "docs/drug_test_questions.json"
PAGE = json.loads((ROOT / "drugs/strengths.json").read_text())
LEVELS = dict(stimulant=(.1, .2, .3), hallucinogen=(.3, .6, .9), deliriant=(.1, .2, .3),
              euphoric=(.2, .4, .6), amnesia=(.4, .7, 1.))
SEEDS = dict(twin=[26300, 26301, 26302], shuffled=[26400, 26401, 26402],
             find=list(range(26000, 26008)), sweep=list(range(26100, 26104)),
             confirm=list(range(26200, 26208)), model=0, simulation=28, deal=30030)


class TinyTokenizer:
    """Offline word tokens for the 120-entry CPU fixture. Avoid collisions within answer sets."""
    def __init__(self, bank):
        neighbors = {}
        for qs in bank.values():
            for q in qs:
                for item in q.get("lists", {"": q}).values():
                    words = [s.split()[0] for s in item["choices"]]
                    for w in words:
                        neighbors.setdefault(w, set()).update(words)
        self.vocab = {}
        for w, others in neighbors.items():
            used = {self.vocab.get(v) for v in others}
            i = zlib.crc32(w.encode()) % 120
            while i in used: i = (i+1) % 120
            self.vocab[w] = i

    def apply_chat_template(self, messages, **kw):
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, **kw):
        spans = list(re.finditer(r"<\|\w+\|>|\w+|[^\w\s]", text))
        return dict(input_ids=[self.vocab.get(m[0], zlib.crc32(m[0].encode()) % 120) for m in spans],
                    offset_mapping=[m.span() for m in spans])


def tiny_model(bank):
    sys.path.insert(0, str(ROOT / "tests"))
    from conftest import tiny
    torch.set_num_threads(1)
    return TinyTokenizer(bank), tiny(), dict(model="tiny random Qwen3", revision="tests/conftest.py",
        dtype="fp32", torch=torch.__version__, transformers=transformers.__version__, attention="eager",
        decoding="greedy", tokenizer="tiny word fixture")


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def answer_ids(tok, q):
    ids = {w: encode(tok, " " + w)[0] for w in q["choices"]}
    assert len(set(ids.values())) == len(q["choices"]), q["choices"]
    return ids


def prepare(tok, q, device):
    """Prefill everything sober up to the last two forced tokens, retaining source kinds."""
    seq = []
    for part, layouts in q["parts"].items():
        for layout in layouts:
            ids, kinds = token_kinds(tok, layout["user"])
            prefix = encode(tok, layout["prefix"])
            assert len(prefix) >= 2
            seq.append((part, layout, ids.tolist()+prefix, kinds.tolist()+[OWN]*len(prefix)))
    if "visitor" in q["parts"]:
        # Move padding around the entire depot block, never inside a record.
        pad, = encode(tok, " record")
        def locate(ids, text):
            fragment = encode(tok, text)
            i, = [i for i in range(len(ids)) if ids[i:i+len(fragment)] == fragment]
            return i
        starts = [locate(ids, v["fact"]) for _, v, ids, _ in seq]
        distances = [len(row[2])-i for row, i in zip(seq, starts)]
        for (part, v, ids, kinds), i, d in zip(seq, starts, distances):
            source = USER if part == "visitor" else OWN
            text = v["user"] if source == USER else v["prefix"].removesuffix(" The requested bay is")
            block = text[text.index(" Depot entry"):]
            start = locate(ids, block)
            for pos, n in ((start+len(encode(tok, block)), max(distances)-d), (start, max(starts)-i)):
                ids[pos:pos] = [pad]*n
                kinds[pos:pos] = [source]*n
            assert locate(ids, v["fact"]) == max(starts) == len(ids)-max(distances)
            assert kinds[max(starts)] == source
    return [(p, layout, torch.tensor(ids[:-2], device=device), torch.tensor(kinds[:-2], device=device),
             ids[-2:]) for p, layout, ids, kinds in seq]


def controls(name):
    keys = [("twin", s) for s in SEEDS["twin"]]
    if name == "hallucinogen":
        keys += [("k0", 0)] + [("shuffled", s) for s in SEEDS["shuffled"]]
    if name == "deliriant": keys.append(("source_blind", 0))
    if name == "euphoric": keys.append(("constant", 0))
    return keys


def treatment(base, level, key=("drug", 0), scale=1.):
    arm, seed = key
    drug = copy(base)
    if arm == "twin" and not isinstance(base, Amnesia):
        drug.strength *= level
        return Row(drug=drug, twin_seed=seed, scale=scale)
    if arm == "twin": drug = Amnesia(base.twins[seed])
    if arm == "source_blind": drug.own = 1.
    if arm == "k0": drug.k = 0.
    if arm == "shuffled": drug.shuffle, drug.seed = True, seed
    if arm == "constant":
        # c1=0 alone still clips negative reactions at zero.
        drug.size = lambda c, x: c.a * base.c0 * base.gap
    drug.strength *= level * scale
    assert drug.strength <= 1 + 1e-12
    return Row(drug=drug)


def evaluate(engine, inputs, rows, dose=1.):
    return torch.stack([compare_run(engine, ids, kinds, tokens, rows, [dose]*2,
                                    keep_scores=True)["scores"][-1]
                        for _, _, ids, kinds, tokens in inputs]).float()


def measure(inputs, answers, scores, configs):
    """Full-vocabulary fp32 log probabilities, indexed by layout, arm, token."""
    lp = scores.float().log_softmax(-1)
    kl = (lp[:, :1].exp()*(lp[:, :1]-lp)).sum(-1).clamp_min(0).cpu()
    greedy = scores.argmax(-1).tolist()
    lookup = {v: k for k, v in answers.items()}
    logs = lp[:, :, list(lookup)].cpu()
    assert torch.isfinite(kl).all() and torch.isfinite(logs).all()
    result = []
    for j, (arm, seed, scale) in enumerate(configs):
        parts = {}
        for i, (part, layout, *_) in enumerate(inputs):
            g = greedy[i][j]
            parts.setdefault(part, []).append(dict(greedy=g, choice=lookup.get(g),
                logp=dict(zip(answers, logs[i, j].tolist())), kl=float(kl[i, j])))
        result.append(dict(arm=arm, seed=seed, scale=scale, kl=float(kl[:, j].mean()),
                           matched=True, parts=parts))
    return result


def question(engine, tok, q, name, base, level=None):
    inputs = prepare(tok, q, engine.m.device)
    answers = answer_ids(tok, q)
    result = dict(q, answer_ids=answers)
    if level is None:  # practice, all candidate doses in the same batch
        rows = [Row()] + [treatment(base, a) for a in LEVELS[name]]
        configs = [("sober", 0, 0.)] + [("drug", 0, a) for a in LEVELS[name]]
        return dict(result, arms=measure(inputs, answers, evaluate(engine, inputs, rows), configs))

    keys = controls(name)
    history, best = {k: [] for k in keys}, {}
    for attempt in range(6):
        rows, configs = [Row()], [("sober", 0, 0.)]
        if not attempt:
            rows.append(treatment(base, level))
            configs.append(("drug", 0, 1.))
        for k in keys:
            if k in best and best[k]["matched"]: continue
            scale = next_scale(history[k], target) if attempt else 1.
            if k[0] != "twin" or name == "amnesia":
                scale = min(scale, 1./level)
            if history[k] and scale == history[k][-1][0]: continue
            rows.append(treatment(base, level, k, scale))
            configs.append((*k, scale))
        if len(rows) == 1: break
        # Keep the same batch width and sober reference through retries (bf16 rounding).
        padded = rows + [Row() for _ in range(2 + len(keys) - len(rows))]
        scores = evaluate(engine, inputs, padded)[:, :len(rows)]
        measured = measure(inputs, answers, scores, configs)
        if not attempt:
            arms = measured[:2]
            target = max(arms[1]["kl"], 1e-9)
        for a in measured[2 if not attempt else 1:]:
            k = a["arm"], a["seed"]
            history[k].append((a["scale"], a["kl"]))
            ratio = max(a["kl"], 1e-9)/target
            a["matched"] = .8 <= ratio <= 1.25
            if k not in best or abs(math.log(ratio)) < abs(math.log(max(best[k]["kl"], 1e-9)/target)):
                best[k] = a
    return dict(result, level=level, arms=arms+[dict(best[k], tries=history[k]) for k in keys])


def head_twins(chosen, score, sizes):
    """Sorted size intervals admit a sorted matching. Search sets, not permutations."""
    pool = set(map(tuple, (score < LOW).nonzero().tolist())) - set(chosen)
    size = {x: float(sizes[x]) for x in pool.union(chosen)}
    def order(x): return x[0], size[x], x[1]
    heads, candidates = sorted(chosen, key=order), sorted(pool, key=order)
    total = sum(size[x] for x in heads)
    # The latest feasible suffix bounds how much mass we can still add.
    options, upper = [], [0.]
    stop = len(candidates)
    for x in reversed(heads):
        indices = [i for i, y in enumerate(candidates[:stop]) if y[0] == x[0]
                   and 1/3 <= size[y]/max(size[x], 1e-9) <= 3]
        if not indices: return None
        options.append(indices)
        stop = indices[-1]
        upper.append(upper[-1] + size[candidates[stop]])

    sets = {}
    def search(start, picked, mass):
        n = len(heads) - len(picked)
        if mass + upper[n] < total/1.25: return
        # The earliest feasible suffix gives the opposite bound.
        lower, i = mass, start
        for slot in reversed(options[:n]):
            i = max(i, slot[0])
            lower += size[candidates[i]]
            i += 1
        if lower > total*1.25: return
        if not n:
            if picked not in sets.values(): return picked
            return
        free = [i for i in options[n-1] if i >= start]
        rng.shuffle(free)
        for i in free:
            y = candidates[i]
            found = search(i+1, picked+[y], mass+size[y])
            if found: return found
    for seed in SEEDS["twin"]:
        rng = random.Random(seed)
        group = search(0, [], 0.)
        if not group: return None
        sets[seed] = group
    indices = [heads.index(x) for x in chosen]
    return {seed: [group[i] for i in indices] for seed, group in sets.items()}


def copying_rates(engine, first, texts, heads):
    """Keep sober, drug and all three controls together for each pair of texts."""
    drugs = [None, *map(Amnesia, heads)]
    batches = [read_twice(engine, first, batch, drugs)[0] for batch in texts.split(10 // len(drugs))]
    return torch.cat(batches, dim=1).mean(1).tolist()


def copying(engine, tok, sizes, tiny):
    first, = encode(tok, "<|im_start|>")
    vocab = (0, 120) if tiny else (1000, 100000)
    def texts(key):
        return random_texts(SEEDS[key], N, *vocab)
    score, acc = copy_scores(engine, first, texts("find"))
    score = score.mean(0)
    report = dict(find=float(acc.mean()), sweep={}, skipped=[], passed=False)
    groups = {}
    for k in KS:
        if k > score.numel(): continue
        heads = top_heads(score, k)
        twins = head_twins(heads, score, sizes)
        if twins:
            groups[k] = [heads, *twins.values()]
        else:
            report["skipped"].append(k)
    if report["skipped"]: report["passed"] = None
    if not groups:
        return None, report
    sweep = texts("sweep")
    for k, group in groups.items():
        report["sweep"][k] = copying_rates(engine, first, sweep, group)
    k = next((k for k, (s, d, *ts) in report["sweep"].items() if works(s, d, ts)), None)
    report["k"] = k
    if k is None:
        if not tiny: return None, report
        # Exercise confirmation and the question pipeline even on a random model.
        k = report["dry_run_only"] = min(groups)
    sober, drug, *other = copying_rates(engine, first, texts("confirm"), groups[k])
    report.update(heads=groups[k], confirm=[sober, drug, *other],
                  passed=True if report["k"] is not None and works(sober, drug, other) else report["passed"])
    base = Amnesia(groups[k][0])
    base.twins = dict(zip(SEEDS["twin"], groups[k][1:]))
    return base, report


def check_rows(engine, inputs, base, name):
    ids, kinds, tokens = inputs[0][2:]
    rows = [Row(), Row(), treatment(base, 1.)] + [treatment(base, 1., k) for k in controls(name)[1:]]
    gap = rounding(engine, (ids, kinds), tokens, len(rows))
    def greedy(batch, dose):
        return compare_run(engine, ids, kinds, tokens, batch, [dose]*2, keep_scores=True)["scores"].argmax(-1)
    sober = greedy([Row() for _ in rows], 0)
    zero, active = greedy(rows, 0.), greedy(rows, 1.)
    same = bool((zero == sober[:, :1]).all() and (active[:, :2] == sober[:, :1]).all())
    return dict(gap, same_greedy=same, ok=same and gap["kl_max"] <= .06 and gap["kl_mean_worst_row"] <= .005)


def run(name, qs, engine, tok, setup, checks, tiny, data):
    model = engine.m
    cal, copied = None, True
    if name in ("amnesia", "euphoric"):
        build, held, prompts = load_texts(tok, model.device)
        if name == "amnesia":
            sizes = head_sizes(model, build["neutral"] + held["neutral"])
            base, checks["copying"] = copying(engine, tok, sizes, tiny)
            copied = checks["copying"]["passed"]
            if base is None or (not copied and not tiny):
                return verdict(name, [], copying=copied)
        else:
            # Only the mood projection is used. The ordinary sample supplies unused norm statistics.
            ids, _ = token_kinds(tok, prompts[0])
            ids = ids.to(model.device)
            full = model(ids[None], logits_to_keep=1).logits[0, -1].argmax().view(1)
            cal = calibrate(model, [(torch.cat([ids, full]), len(ids))], build)
    if name != "amnesia":
        base = make_drug(name, model, cal, **PAGE[name])
    def ledger(n):
        return [dict(id=q["id"], split=q["split"], **q["lists"][str(n)]) for q in qs]
    sample = ledger(6)[0] if name == "stimulant" else qs[0]
    checks[name] = check_rows(engine, prepare(tok, sample, model.device), base, name)
    if not checks[name]["ok"]:
        return dict(verdict=NO_DATA, reason="row checks")
    for length in ((6, 12, 24) if name == "stimulant" else (None,)):
        items = ledger(length) if length else qs
        practice = [question(engine, tok, q, name, base) for q in items[:4]]
        data["practice"].extend(practice)
        if not length: break
        prob = fmean(math.exp(v["logp"][layout["right"]]) for q in practice
                     for v, layout in zip(q["arms"][0]["parts"]["lookalikes"], q["parts"]["lookalikes"]))
        if prob <= .85:
            setup["list_length"] = length
            break
    else:
        return dict(verdict=NO_DATA, reason="list length")
    means = {a: fmean(q["arms"][i]["kl"] for q in practice) for i, a in enumerate(LEVELS[name], 1)}
    level = min(means, key=lambda a: abs(means[a]-.15))
    setup["strengths"][name] = level
    for q in items[4:]:
        data["test"].append(question(engine, tok, q, name, base, level))
    return verdict(name, data["test"], copying=copied)


@torch.inference_mode()
def main():
    start = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drug", choices=LEVELS)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    deadline(start, 58*60)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): sys.exit("Use an empty output folder")
    bank = json.loads(QUESTIONS.read_text())
    checks = dict(scoring=self_check(SEEDS["simulation"]))
    write(out / "checks.json", checks)
    if not checks["scoring"]["ok"]: sys.exit("Scorer checks failed")
    tok, model, setup = tiny_model(bank) if args.tiny else load_model()
    setup.update(seeds=SEEDS, strengths={}, list_length=None, page=PAGE, tiny=args.tiny)
    engine, results = Engine(model), {}
    write(out / "setup.json", setup)
    write(out / "verdict.json", results)
    for name in ([args.drug] if args.drug else LEVELS):
        data = dict(practice=[], test=[])
        try:
            result = run(name, bank[name], engine, tok, setup, checks, args.tiny, data)
        except AssertionError as e:
            checks[name] = dict(ok=False, error=str(e))
            result = dict(verdict=NO_DATA, reason="failed check")
        write(out / "setup.json", setup)
        write(out / "checks.json", checks)
        write(out / f"{name}.json", data)
        results[name] = result
        write(out / "verdict.json", results)
        print(f'{time.time()-start:.1f}s {name} {result["verdict"]}', flush=True)


if __name__ == "__main__":
    main()
