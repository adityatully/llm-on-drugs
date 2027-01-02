"""Drug test, CPU only. No model or tokenizer downloads."""
from collections import Counter
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from drugs import Engine, make_drug
from scripts import drug_test as job
from scripts import drug_test_score as score

BANK = json.loads(job.QUESTIONS.read_text())
TOK = job.TinyTokenizer(BANK)


def test_saved_logs_and_known_answers():
    scores = torch.tensor([[[0, -35, -1000, 2]]], dtype=torch.bfloat16)
    arm, = job.measure([("easy", {})], dict(A=0, B=1, C=2), scores, [("sober", 0, 0)])
    row = arm["parts"]["easy"][0]
    assert list(row["logp"].values()) == scores.float().log_softmax(-1)[0, 0, :3].tolist()
    assert row["greedy"] == 3 and row["choice"] is None
    assert score.verdict("amnesia", [], copying=False)["verdict"] == "failed"
    assert score.verdict("deliriant", BANK["deliriant"][5:])["verdict"] == score.NO_DATA
    assert score.upper95(0, 300) == pytest.approx(.009936082)


def test_wins_matches_gates_and_safeguards():
    qs = BANK["deliriant"][4:]
    keys = ["sober", "drug", "twin", "twin", "twin", "source_blind"]
    lp = np.log(np.tile([.7, .2], (6, 40, 2, 4, 1)))
    correct, broken = np.ones((2, 40, 2, 4), bool), np.zeros((6, 40))
    kl, matched = np.full(40, .15), np.ones((6, 40), bool)
    def result():
        return score.verdict("deliriant", qs, simulated=(keys, lp, correct, broken, kl, matched))
    assert result()["verdict"] == "failed"
    lp[1, :28, 0] = np.log([.4, .5])
    lp[1, 28:, 0, :, 0] -= 9e-7
    assert result()["verdict"] == "passed"
    matched[2, 0] = False
    out = result()
    assert out["verdict"] == "failed" and out["n"] == 39
    assert all(c["wins"] == 27 for c in out["comparisons"].values())
    lp[1, :, 0] = np.log([.62, .28])
    lp[1, :8, 0] = np.log([.88, .02])
    matched[2, :8] = False
    out = result()
    assert out["verdict"] == "failed" and out["n"] == 32
    for key, c in out["comparisons"].items():
        assert c["wins"] == 32 and c["n"] == (32 if key == "twin" else 40)
        assert c["passed"] == (key == "twin")
    matched[2, 8] = False
    assert result()["verdict"] == score.NO_DATA
    matched[:] = True
    lp[1, :, 0] = np.log([.62, .28])
    assert result()["verdict"] == "passed"
    for arr, index, value, expected in [
        (lp, (1, slice(None), 0), np.log([.621, .279]), "failed"),
        (lp, (1, slice(None), 1), np.log([.65, .25]), "failed"),
        (broken, 1, .101, "failed"), (broken, 2, .101, score.NO_DATA),
        (correct, (0, slice(11)), False, score.NO_DATA),
        (lp, (0, slice(None), 1), np.log([.85, .05]), score.NO_DATA), (kl, slice(None), .049, score.NO_DATA)]:
        old = arr[index].copy()
        arr[index] = value
        assert result()["verdict"] == expected
        arr[index] = old


def test_review_058_greedy_loss():
    items = [q["lists"]["6"] for q in BANK["stimulant"][4:]]
    layout = score.design("stimulant", items)
    key, rng = layout[2], np.random.default_rng(58)
    conf = np.stack([rng.uniform(.25, .65, key[:, 0].shape), rng.uniform(.97, .999, key[:, 1].shape)], 1)[..., None]
    sober = np.log(np.where(np.arange(6) == key[..., None], conf, (1-conf)/5))
    drug = .8*sober + 2*(np.arange(6) == 0) + 1.2*(np.arange(6) == sober.argmax(-1)[..., None])
    data = list(score.simulate("stimulant", layout, sober, score.logsoftmax(drug), rng))
    assert data[2][1, :, 0].mean() < data[2][0, :, 0].mean()
    assert score.verdict("stimulant", items, simulated=data)["verdict"] != "passed"
    data[2][0, :5, 0] = False  # enough room, so the lost greedy answers alone must stop a pass
    data[2][1, :, 0] = data[2][0, :, 0]
    assert score.verdict("stimulant", items, simulated=data)["verdict"] == "failed"


def test_slip_before_average_and_least_squares():
    lp = np.log([[[[[.4, .3, .2, .1], [.4, .3, .1, .2]]]]])
    d, value, _, gain, safe = score.components("hallucinogen", lp)
    assert value.item() == pytest.approx(np.log(1.5)) and gain.item() == pytest.approx(.3)
    assert safe.ravel() == pytest.approx([-.15, -.15])
    assert d.ravel() == pytest.approx(np.log([1.5, 4/3]))
    assert score.scaled(np.array([[1., 2.], [0., 0.]]), np.array([[2., 3.], [1., 2.]])).tolist() == [1.6, 0.]


@pytest.mark.parametrize("name,n", [("stimulant", n) for n in (6, 12, 24)] +
                         [(k, None) for k in ("deliriant", "amnesia", "euphoric")])
def test_mixed_null(name, n):
    items = [q["lists"][str(n)] if n else q for q in BANK[name][4:]]
    data = score.trial(name, score.design(name, items), "mixed", np.random.default_rng(28))
    d = score.components(name, data[1])[0]
    assert d[1] == pytest.approx(d[0]*score.scaled(d[0], d[1])[:, None], abs=1e-12)
    out = score.verdict(name, items, simulated=data)
    assert out["verdict"] == "failed" and out["comparisons"]["scaled_sober"]["wins"] == 0
    if name == "euphoric": assert out["sober_accuracy"]["bad"] == 1


@pytest.mark.parametrize("n,case", [(24, 1), (6, 2), (12, 2), (24, 2), (24, 3), (24, 4), (24, "rival")])
def test_review_057(n, case):
    items = [q["lists"][str(n)] for q in BANK["stimulant"][4:]]
    layout = score.design("stimulant", items)
    roles, places, key = layout
    letters = np.arange(n)
    right = letters == key[..., None]
    hard = np.zeros_like(key, bool)
    hard[:, 0] = True if case in (2, "rival") else key[:, 0] != 0
    wrong = (key+1)%n if case == 2 else roles[..., 1] if case == "rival" else np.zeros_like(key)
    distractor = np.where(letters == wrong[..., None], .47, .11/(n-2))
    tiny = 1e-15 if case == 1 else 1e-5
    easy = np.where(letters == 0, tiny, (.001-tiny)/(n-2))
    easy = np.where((key[..., None] == 0) | (case in (2, 4, "rival")), .001/(n-1), easy)
    p = np.where(hard[..., None], np.where(right, .42, distractor), np.where(right, .999, easy))
    logits = torch.tensor(np.log(p), dtype=torch.float32)
    if case == 2: change = (letters == 5*places % n)*np.log(5)
    elif case in (4, "rival"):
        change = -np.log(5)*(letters == np.where(right, -1, p).argmax(-1, keepdims=True))
    else: change = -np.log(5)*(letters == 0)
    drug = (1.2 if case == 3 else 1.)*logits + torch.tensor(change, dtype=torch.float32)
    data = score.simulate("stimulant", layout, logits.log_softmax(-1).double().numpy(),
                          drug.log_softmax(-1).double().numpy(), np.random.default_rng(28))
    out = score.verdict("stimulant", items, simulated=data)
    if case == 2:
        positions = np.take_along_axis(places, roles, -1)
        assert len(set(zip(key[:, 0].flat, positions[:, 0, :, 0].flat))) > n
        assert out["kl"] < .05 and out["verdict"] == score.NO_DATA
    if case in (4, "rival"):
        assert out["promised"][0] > .24 and (drug.argmax(-1).numpy() == key).all()
        if case == "rival": assert all(c["passed"] for c in out["comparisons"].values())
    assert (out["verdict"] == "passed") == (case == "rival")
    if case in (1, 3): assert abs(out["comparisons"]["scaled_sober"]["advantage"]) < 1e-6


def swap(text, a, b):
    return text.replace(a, "@@@").replace(b, a).replace("@@@", b)


def test_records():
    rng = random.Random(job.SEEDS["deal"])
    for q in BANK["stimulant"] + BANK["deliriant"]:
        for item in q.get("lists", {"": q}).values():
            ledger = "lists" in q
            pattern = r"ID (\d{3}) goes to (.)\." if ledger else r"Depot entry (\d{3}) uses bay (.)\."
            letters = item["choices"].copy()
            if ledger: rng.shuffle(letters)
            for part, vs in item["parts"].items():
                text = vs[0]["user"]+" "+vs[0]["prefix"]
                wanted, = re.findall(r"(?:exactly|with) ID (\d{3})", text)
                rows = list(re.finditer(pattern, text))
                codes, deal = zip(*(m.groups() for m in rows))
                assert len(set(codes)) == len(letters) and sorted(deal) == item["choices"]
                i, j = codes.index(wanted), deal.index(vs[0]["rival"])
                if ledger:
                    if part == "lookalikes": other = rng.choice([k for k in range(len(rows)) if k != i])
                    assert list(deal) == letters and j == other
                    for code in set(codes)-{wanted}:
                        assert sum(a != b for a, b in zip(code, wanted)) == (1 if part == "lookalikes" else 3)
                a, b = deal[i], deal[j]
                assert a != b and [(v["right"], v["rival"]) for v in vs] == [(a,b),(b,a)]*2
                for index, v in enumerate(vs):
                    first, second = rows[i][0], rows[j][0]
                    expected = swap(text, first, second) if index >= 2 else text
                    if index%2:
                        expected = expected.replace(first, first[:-2]+b+".").replace(second, second[:-2]+a+".")
                    assert v["user"]+" "+v["prefix"] == expected


def test_sentences_and_swaps():
    for qs in BANK.values():
        assert [q["id"] for q in qs] == list(range(44))
        assert [q["split"] for q in qs] == ["practice"]*4 + ["test"]*40
    reactions = set()
    for q in BANK["euphoric"]:
        for part, (a,b) in q["parts"].items():
            r, s = a["right"], a["rival"]
            assert r != s and (b["right"], b["rival"]) == (s,r) and a["prefix"] == b["prefix"]
            if part == "fact":
                assert a["user"].count(f"desk {r}.") == 1
                assert b["user"] == a["user"].replace(f"desk {r}.", f"desk {s}.")
            else:
                reactions.add(re.findall("“([^”]+)”", a["user"])[0])
                mood = "positive" if part == "good" else "neutral"
                assert f"{r} means {mood}." in a["user"] and f"{s} means negative." in a["user"]
                assert b["user"] == swap(a["user"], f"means {mood}.", "means negative.")
            for v in (a,b): assert v["key"] == v["rival" if part == "bad" else "right"]
    assert len(reactions) == 132
    for q in BANK["hallucinogen"]:
        beside = []
        for v in q["parts"]["caption"]:
            start, words = v["user"].split("Choose from ")
            words = words.split(".")[0].split(", ")
            assert sorted(words) == sorted(q["choices"]) and start == q["parts"]["caption"][0]["user"].split("Choose from ")[0]
            assert [v[k] for k in score.roles("hallucinogen")] == q["choices"]
            i = words.index(v["right"])
            beside += words[max(i-1, 0):i] + words[i+1:i+2]
        assert sorted(beside) == sorted(q["choices"][1:])
    countries = {v["right"]: re.search(r"visited (.*?)\.", v["user"])[1]
                 for q in BANK["amnesia"] for v in q["parts"]["capital"][:1]}
    for q in BANK["amnesia"]:
        for part, vs in q["parts"].items():
            a,b = vs[0]["right"], vs[0]["rival"]
            names = ", ".join(q["choices"])
            assert a != b and a in q["choices"] and b in q["choices"]
            assert [(v["right"], v["rival"]) for v in vs] == [(a,b),(b,a)]*2
            for i,v in enumerate(vs):
                r = v["right"]
                clue = lambda w: f"named {w}." if part == "ship" else f"visited {countries[w]}."
                expected = vs[0]["user"].replace(clue(a), clue(r))
                assert expected.count(clue(r)) == 1 and expected.endswith("Choose from "+names+".")
                if i >= 2: expected = expected.replace(names, swap(names,a,b))
                assert v["user"] == expected and v["prefix"] == vs[0]["prefix"]


def check_tokens(tok):
    for qs in BANK.values():
        for q in qs:
            for item in q.get("lists", {"": q}).values():
                ids = job.answer_ids(tok, item)
                for layouts in item["parts"].values():
                    for v in layouts:
                        prefix = job.encode(tok, v["prefix"])
                        assert len(prefix) >= 2
                        for w, token in ids.items():
                            assert job.encode(tok, v["prefix"]+" "+w)[:len(prefix)+1] == prefix+[token]
    for q in BANK["deliriant"]:
        positions = []
        for k, layout, ids, kinds, _ in job.prepare(tok, q, "cpu"):
            source = job.USER if k == "visitor" else job.OWN
            fact = job.encode(tok, layout["fact"])
            pos, = [j for j in range(len(ids)) if ids[j:j+len(fact)].tolist() == fact]
            assert kinds[pos:pos+len(fact)].eq(source).all()
            assert (layout["user"]+layout["prefix"]).count(layout["fact"]) == 1
            assert layout["fact"].endswith("bay "+layout["right"]+".")
            positions.append((pos, len(ids)+2-pos))
        assert len(positions) == 8 and len(set(positions)) == 1


def test_tiny_tokens():
    check_tokens(TOK)


def test_cached_qwen_tokens():
    from huggingface_hub.constants import HF_HUB_CACHE
    paths = list((Path(HF_HUB_CACHE)/"models--Qwen--Qwen3-8B"/"snapshots").glob("*/tokenizer.json"))
    if not paths: pytest.skip("Qwen3-8B tokenizer not cached")
    check_tokens(job.transformers.AutoTokenizer.from_pretrained(paths[0].parent, local_files_only=True))


@pytest.mark.parametrize("name", ["stimulant", "deliriant", "hallucinogen", "euphoric"])
def test_controls_and_timing(name, model, cal):
    q = BANK[name][0]
    if name == "stimulant": q = q["lists"]["6"]
    inputs = job.prepare(TOK, q, "cpu")
    base = make_drug(name, model, cal, **job.PAGE[name])
    rows = [job.Row(), job.treatment(base, .6)] + [job.treatment(base, .6, k) for k in job.controls(name)]
    seen = []
    original = rows[1].drug.resid
    def spy(c, x):
        if c.layer == 0: seen.append(c.t)
        return original(c, x)
    rows[1].drug.resid = spy
    scores = job.evaluate(Engine(model), inputs, rows)
    assert seen == [len(ids)+offset for _, _, ids, _, _ in inputs for offset in (0, 1)]
    manual = Engine(model)
    for actual, (_, _, ids, kinds, tokens) in zip(scores, inputs):
        manual.start(ids, kinds, rows, 2)
        first, _ = manual.step(torch.full((len(rows),), tokens[0]), 1.)
        second, _ = manual.step(torch.full((len(rows),), tokens[1]), 1.)
        assert torch.equal(actual, second) and not torch.equal(actual, first)
    assert not torch.equal(scores[:, 0], scores[:, 1])
    for j in range(2, len(rows)):
        assert not torch.equal(scores[:, j], scores[:, 1])
    assert len({tuple(scores[0, j].tolist()) for j in (2, 3, 4)}) == 3


def test_head_twins_and_unavailable_controls(monkeypatch):
    chosen = [(0, i) for i in range(8)]
    scores = torch.tensor([[.1]*8 + [0.]*24])
    sizes = torch.tensor([[1.]*8 + [.42]*15 + [.9]*9])
    twins = job.head_twins(chosen, scores, sizes)
    assert twins == job.head_twins(chosen, scores, sizes)
    assert len(set(map(frozenset, twins.values()))) == 3
    for group in twins.values():
        assert len(set(group) - set(chosen)) == 8
        assert 8/1.25 <= sum(float(sizes[x]) for x in group) <= 8*1.25
    monkeypatch.setattr(job, "copy_scores", lambda *args: (torch.ones(8, 1, 32), torch.ones(8)))
    base, report = job.copying(None, TOK, sizes, tiny=True)
    assert base is None and report["passed"] is None
    assert score.verdict("amnesia", [], copying=report["passed"])["verdict"] == score.NO_DATA


def test_skipped_size(monkeypatch):
    scores = torch.tensor([[.2]*8+[0.]*24, [.1]*8+[0.]*24])
    sizes = torch.tensor([[1.]*8+[.42]*18+[.9]*6, [1.]*32])
    monkeypatch.setattr(job, "copy_scores", lambda *args: (scores[None], torch.ones(1)))
    monkeypatch.setattr(job, "KS", (8, 16))
    for drug, passed in ((.8, None), (.4, True)):
        monkeypatch.setattr(job, "copying_rates", lambda *args: [1., drug, .9, .9, .9])
        _, report = job.copying(None, TOK, sizes, tiny=False)
        assert report["skipped"] == [8] and report["passed"] is passed and 16 in report["sweep"]


def test_copying_batch_width(monkeypatch):
    widths = []
    def fake(engine, first, texts, drugs):
        widths.append(len(drugs)*len(texts))
        return torch.tensor([1., .4, .9, .9, .9])[:, None].expand(-1, len(texts)), None
    monkeypatch.setattr(job, "read_twice", fake)
    monkeypatch.setattr(job, "copy_scores", lambda *args: (torch.zeros(8, 1, 200), torch.ones(8)))
    _, report = job.copying(None, TOK, torch.ones(1, 200), tiny=True)
    assert report["passed"] and report["k"] == 8 and set(report["sweep"]) == set(job.KS)
    assert max(widths) <= 10 and sum(widths) == 5*(4*len(job.KS)+8)


def test_tiny_end_to_end(tmp_path):
    subprocess.run([sys.executable, "scripts/drug_test.py", "--tiny", "--out", str(tmp_path)],
                   cwd=job.ROOT, check=True)
    def read(name): return json.loads((tmp_path/f"{name}.json").read_text())
    setup, checks, results = map(read, ("setup", "checks", "verdict"))
    assert checks["scoring"]["ok"] and checks["scoring"]["trials"] == 300
    assert len(checks["scoring"]["nulls"]) == 25
    assert all(v["passes"] <= 3 and v["missing"] < 300 for v in checks["scoring"]["nulls"].values())
    assert checks["scoring"]["positive"] == dict.fromkeys(BANK, "passed")
    assert setup["tiny"] and setup["list_length"] == 6
    assert set(results) == set(job.LEVELS)
    assert not checks["copying"]["passed"]
    assert results["amnesia"]["verdict"] == (score.NO_DATA if checks["copying"]["skipped"] else "failed")
    heads, *twins = checks["copying"]["heads"]
    assert len(checks["copying"]["confirm"]) == 5
    assert len({frozenset(map(tuple, t)) for t in twins}) == 3
    for twin in twins:
        assert not set(map(tuple, heads)).intersection(map(tuple, twin))
        assert Counter(l for l, h in twin) == Counter(l for l, h in heads)
    for name, levels in job.LEVELS.items():
        assert checks[name]["ok"]
        data = read(name)
        assert len(data["practice"]) == 4 and len(data["test"]) == 40
        best = min(range(3), key=lambda i: abs(sum(q["arms"][i+1]["kl"] for q in data["practice"])/4-.15))
        assert setup["strengths"][name] == levels[best]
        for q in data["test"]:
            sober, drug, *controls = q["arms"]
            assert [(a["arm"], a["seed"]) for a in controls] == job.controls(name)
            def mean(a, key):
                values = [v[key] for vs in a["parts"].values() for v in vs]
                return sum(values)/len(values)
            for a in controls:
                assert 1 <= len(a["tries"]) <= 6
                assert [a["scale"], a["kl"]] in a["tries"]
                assert a["matched"] == (.8 <= a["kl"]/drug["kl"] <= 1.25)
            for a in q["arms"]:
                assert a["kl"] == pytest.approx(mean(a, "kl"), abs=1e-6)
                for vs in a["parts"].values():
                    for v in vs:
                        assert sum(np.exp(list(v["logp"].values()))) < 1
                        assert set(v["logp"]) == set(q["choices"])
                        assert v["choice"] is None or q["answer_ids"][v["choice"]] == v["greedy"]
