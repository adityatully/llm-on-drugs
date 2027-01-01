"""One-token gradients and the two-stage ranking experiment, all on CPU."""
import json
import sys
import weakref
from pathlib import Path

import pytest
import torch

from conftest import tiny
from drugs import Engine, RecipeDrug, Row, make_drug, multi_run, reading_dose, test_parts
from drugs import suspects
from drugs.amnesia import CopyProbe

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_trace_test as mt
import suspects_test as bench


def recipe():
    return RecipeDrug(dict(format=1, name="Test", when="both", blocks=[
        dict(kind="neurons", layer=1, neurons=[2, 3], mode="add", amount=12.5)]))


def frozen(model, prompt, drug, i, level, reads=False):
    engine = Engine(model)
    read = reading_dose(prompt[1], level) if reads else None
    dose = [level] * (i + 1)
    tokens = multi_run(engine, *prompt, [(drug, (), ())], dose, set(), read)[0]["drugged"]
    return engine, *prompt, drug, tokens, i, dose, read


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", ["recipe", "stimulant", "euphoric"])
def test_forward_at_zero_is_the_drugged_row(prompt, cal, monkeypatch, dtype, name):
    model = tiny(dtype).requires_grad_(False)
    options = {"c0": 20} if name == "euphoric" else {}
    drug = recipe() if name == "recipe" else make_drug(name, model, cal, **options)
    level, i = {"stimulant": (0.8, 4), "recipe": (0.6, 3), "euphoric": (1.0, 4)}[name]
    args = frozen(model, prompt, drug, i, level, name == "recipe")
    engine, ids, kinds, _, tokens, _, dose, read = args
    engine.start(ids, kinds, [Row(), Row(drug=drug, shadow=0)], i, read)
    for t in range(i):
        scores, _ = engine.step(torch.full((2,), tokens[t]), dose[t])
    original = suspects._forward
    seen = []
    refs = []

    def check(*a):
        final, parts = original(*a)
        refs.extend(weakref.ref(x) for x in [a[2], a[3], final, *parts])
        seen.append(final.detach().clone())
        torch.testing.assert_close(model.lm_head(final.detach()), scores[1], atol=2e-6, rtol=1e-5)
        return final, parts

    monkeypatch.setattr(suspects, "_forward", check)
    cache = engine.K
    with torch.inference_mode():
        result = suspects.estimate(*args, points=(0.0,))
    assert len(seen) == 1 and torch.equal(engine.final[1], seen[0])
    assert all(ref() is None for ref in refs)
    assert engine.K is cache and engine.pos == len(ids) + i
    assert [result["sober_word"], result["drugged_word"]] == scores.argmax(-1).tolist()
    score = result["score"]
    assert score.shape == (6, 5) and score.dtype == torch.float32 and score.device.type == "cpu"
    assert not score.requires_grad and all(p.grad is None for p in model.parameters())
    if name == "euphoric":
        assert score[:4].count_nonzero() == 0 and score[4:].abs().max() > 0


def test_finite_difference_of_partial_repairs(prompt):
    model = tiny()
    with torch.no_grad():
        model.lm_head.weight.mul_(100)  # separate the two words even at a small dose
    engine, ids, kinds, drug, tokens, i, dose, read = frozen(model, prompt, recipe(), 1, 0.02, True)
    args = engine, ids, kinds, drug, tokens, i, dose
    score = suspects.estimate(*args, read, points=(0.0,))["score"]
    ref = test_parts(*args, [], read_dose=read)
    direction = model.lm_head.weight.detach()[ref["drugged_word"]] - model.lm_head.weight.detach()[ref["sober_word"]]
    parts = [(1, 4), (2, 0), (2, 4), (4, 3), (5, 4)]

    class Partial(Engine):
        def _apply(self, out, l, t, a, site, ctx, drugged):
            delta = super()._apply(out, l, t, a, site, ctx, drugged)
            if t == len(ids):
                for j, (layer, part) in enumerate(parts):
                    if layer == l and site == int(part == self.H):
                        r, p = j + 2, part % self.H
                        out[r, p].lerp_(out[0, p], self.fraction)
            return delta

    def gap(fraction):
        e = Partial(model)
        e.fraction = fraction
        e.start(ids, kinds, [Row()] + [Row(drug=drug, shadow=0) for _ in range(len(parts) + 1)], i, read)
        e.step(torch.full((len(parts) + 2,), tokens[0]), dose[0])
        return e.final[2:] @ direction

    eps = 0.02
    slope = (gap(-eps) - gap(eps)) / (2 * eps * (ref["gap_drugged"] - ref["gap_sober"]))
    torch.testing.assert_close(torch.stack([score[x] for x in parts]), slope, atol=0.002, rtol=0.003)
    assert all(p.grad is None and p.requires_grad for p in model.parameters())


def test_scan_last_mlp_and_average(model, prompt):
    args = frozen(model, prompt, make_drug("deliriant", model), 6, 0.8)
    scan = test_parts(*args[:-1], [{("part", l, p)} for l in range(6) for p in range(5)])
    single = [suspects.estimate(*args, points=(a,))["score"] for a in (0., .5, 1.)]
    torch.testing.assert_close(suspects.estimate(*args)["score"], torch.stack(single[::2]).mean(0))  # the default: both ends
    torch.testing.assert_close(suspects.estimate(*args, points=(0., .5, 1.))["score"], torch.stack(single).mean(0))
    score = single[0].flatten()
    assert torch.corrcoef(torch.stack([score, scan["back"]]))[0, 1] > 0.9
    assert abs(float(score[-1] - scan["back"][-1])) < 0.01
    assert all(p.grad is None for p in model.parameters())


def test_rejections(model, prompt):
    engine, ids, kinds, drug, tokens, i, dose, read = frozen(model, prompt, recipe(), 1, .02, True)
    def run(d=drug, words=tokens, index=i):
        return suspects.estimate(engine, ids, kinds, d, words, index, dose, read)
    with pytest.raises(ValueError, match="after the first"): run(index=0)
    with pytest.raises(ValueError, match="memory"): run(d=CopyProbe(2))
    with pytest.raises(ValueError, match="recorded"): run(words=[tokens[0], (tokens[1] + 1) % 120])
    with pytest.raises(ValueError, match="too close"): run()
    with pytest.raises(ValueError, match="same word"):
        suspects.estimate(*frozen(model, prompt, drug, 1, 0.0))
    bad = tiny()
    args = frozen(bad, prompt, recipe(), 3, .6, True)
    with torch.no_grad():
        bad.lm_head.weight[0].fill_(torch.nan)
    with pytest.raises(ValueError, match="too strong"): suspects.estimate(*args)


def test_tied_ranks():
    x = torch.tensor([1., 1., 2., 3.])
    y = torch.arange(4.)
    assert bench.spearman(x, y) == pytest.approx(.9 ** .5)
    assert bench.spearman(x, -x) == pytest.approx(-1.)
    assert bench.spearman(x, torch.zeros(4)) is None


def test_whole_experiment(tmp_path, cal, monkeypatch):
    from test_make_trace import Tok
    def kinds(tok, q):
        g = torch.Generator().manual_seed(len(q))
        return torch.randint(0, 120, (12,), generator=g), torch.tensor([0, 1, 1] + [2] * 6 + [1] * 3)
    monkeypatch.setattr("drugs.token_kinds", kinds)
    monkeypatch.setattr(mt, "SUSPECTS", 3)
    monkeypatch.setattr(mt, "TEN", 2)
    monkeypatch.setattr(mt, "RANDOM", 5)
    monkeypatch.setattr(mt, "COUNT_NEW", 8)
    model = tiny().requires_grad_(False)
    model.generation_config.eos_token_id = 119
    model.lm_head.weight.mul_(10)  # pass the ordinary 0.5 separation check on a tiny model
    inputs = model, Tok(), cal, {l: torch.eye(48) for l in range(6)}
    mt1, out = tmp_path / "mt1", tmp_path / "output"
    mt1.mkdir()
    out.mkdir()
    settings = dict(strengths={}, layers=range(1, 5), french=(2, 40), new=6, strict=False)
    _, _, old = mt.screen(*inputs, mt1, **settings)
    done = [c for c in old if c["measured"]]
    assert len(done) >= 5
    done[0]["sober_word"] = -1
    done[1]["drugged_word"] = -1
    mt.write(mt1 / "traces.json", old)
    report, chosen, fresh = bench.screen(*inputs, mt1, out, **settings)
    assert all(report["checks"].values()), report["checks"]
    assert len(chosen) == len(done) and len(fresh) == 16
    assert "word changed" in chosen[0]["why"] and "word changed" in chosen[1]["why"]
    assert sum(c["measured"] for c in chosen) >= len(done) - 3
    assert set(report["choose"]) == {"change", *bench.POINTS}
    for name, stats in report["choose"].items():
        rows = [c["methods"][name] for c in chosen if c["measured"]]
        assert stats["mean_back"] == pytest.approx(sum(x["ten"] for x in rows) / len(rows))
        assert all(0 <= x["found"] <= 3 for x in rows)
        for c, orig in zip(chosen, done):
            if c["measured"]:
                top = {(x["layer"], x["part"]) for x in orig["best_alone"]}
                result = c["methods"][name]
                assert result["found"] == len(top.intersection(result["suspects"]))
                if name == "change":
                    assert result["ten"] == pytest.approx(orig["ten"], abs=1e-4)
    winner = max(bench.POINTS, key=lambda name: report["choose"][name]["mean_back"])
    assert report["winner"] == winner
    assert {c["asked"] for c in fresh}.isdisjoint({c["asked"] for c in chosen})
    assert [c["drug"] for c in fresh] == [n for names in (mt.OLD, mt.OLD[:3]) for n in
                                         [*(w + " ten" for w in bench.WORDS), *names]]
    assert sum(c["measured"] for c in fresh) >= 6
    for c in fresh:
        if not c["measured"]:
            continue
        assert set(c["methods"]) == {winner, "change"}
        assert list(c["estimate"]) == [winner] and c["estimate"][winner]["seconds"] > 0
        assert c["estimate"][winner]["peak_bytes"] is None
        own = {b["layer"] for b in report["recipes"].get(c["drug"], {}).get("blocks", [])}
        for row in c["methods"].values():
            assert len(row["random"]) == 5 and len(row["alone"]) == 3
            assert row["top1"] == row["alone"][0] and row["top3"] == row["ten"]
            assert row["works"] == (row["ten_gives_sober_word"] and sum(x < row["ten"] for x in row["random"]) >= 4)
            assert not any(l in own and p == 4 for l, p in row["suspects"])
    for name in (winner, "change"):
        expected = mt.rule_b([dict(c, works=c["methods"][name]["works"]) if c["measured"] else c for c in fresh])
        assert expected.items() <= report["confirm"][name].items()
    for key, obj in [("choose", chosen), ("confirm", fresh), ("report", report)]:
        assert json.loads((out / (key + ".json")).read_text()) == json.loads(json.dumps(obj, allow_nan=False))
    assert "Rule B" in (out / "READ_ME_FIRST.md").read_text()
