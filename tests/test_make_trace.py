"""scripts/make_trace_test.py on a tiny random model: the neuron search, the rules, and the whole run."""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_trace_test as mt
from conftest import tiny


class Tok:
    """Every word is one token."""
    def __len__(self): return 120
    def __call__(self, text, add_special_tokens=False): return {"input_ids": [sum(map(ord, text)) % 100]}
    def decode(self, ids, skip_special_tokens=True): return " ".join(map(str, ids))


def test_find_neurons_finds_a_planted_neuron_through_the_lens():
    m = tiny()
    turn = torch.linalg.qr(torch.randn(48, 48, generator=torch.Generator().manual_seed(3)))[0]
    with torch.no_grad():
        m.model.norm.weight.mul_(torch.linspace(0.5, 2, 48))
        W = m.lm_head.weight
        W[100:] = 1000  # padding must not affect the mean
        want = (W[[7]] - W[:100].mean(0)).mean(0) / m.model.norm.weight         # after the gain this points exactly at word 7
        m.model.layers[3].mlp.down_proj.weight[:, 11] = turn.T @ want * 5  # the lens of this layer is `turn`
    lens = {l: turn if l == 3 else torch.eye(48) for l in range(6)}
    found = mt.find_neurons(m, lens, {"a": [7], "b": [9]}, range(1, 6), 4, 100, [10] * 6)
    v, l, k = found["a one"][0]
    assert (l, k) == (3, 11) and v == pytest.approx(1, abs=1e-4)
    both = [x[1:] for w in ("a", "b") for x in found[w + " ten"]]
    assert len(set(both)) == 8 and [x[0] for x in found["a ten"]] == sorted((x[0] for x in found["a ten"]), reverse=True)


def test_amount_limit_depends_on_recipe_size():
    model = tiny()
    with torch.no_grad():
        W = model.lm_head.weight
        want = W[7] - W.mean(0)
        w = model.model.layers[1].mlp.down_proj.weight
        w[:, 0] = want / want.norm() * 0.01    # 900 alone, below 400 in a group of ten
        w[:, 1] = want / want.norm() * 0.001   # over 400 even in a group
    found = mt.find_neurons(model, {1: torch.eye(48)}, {"a": [7]}, [1], 10, 120, [10] * 6)
    assert found["a one"][0][2] not in (0, 1)
    assert found["a ten"][0][2] == 0 and all(k != 1 for _, _, k in found["a ten"])


def test_sober_countdown_must_be_complete():
    assert (mt.NEW, mt.COUNT_NEW) == (48, 64)
    answer = {"asked": mt.COUNT, "normal": "50, 47, 44, 41,", "normal_finished": False}
    assert mt.mark(2, answer["normal"], False) is None and not mt.sober_counts([answer])
    answer["normal"] += " 38, 35, 32, 29, 26, 23, 20."
    assert mt.sober_counts([answer])


def test_recipe_pushes_have_the_promised_length(model):
    r = [10.0, 20, 30, 40, 50, 60]
    one, four = mt.recipe("x", [(2, 5)], model, r), mt.recipe("x", [(2, 5), (2, 6), (3, 1), (4, 0)], model, r)
    length = lambda b: b["amount"] * model.model.layers[b["layer"]].mlp.down_proj.weight[:, b["neurons"][0]].norm().item()
    assert length(one["blocks"][0]) == pytest.approx(0.9 * 30) and one["when"] == "both"
    assert [length(b) for b in four["blocks"]] == pytest.approx([0.45 * 30, 0.45 * 30, 0.45 * 40, 0.45 * 50])


def test_residual_norms_are_the_outputs_of_the_layers(model, prompt):
    seen = {}
    hook = model.model.layers[2].register_forward_hook(lambda m, i, o: seen.update(x=o[0] if isinstance(o, tuple) else o))
    got = mt.residual_norms(model, [prompt[0]])
    hook.remove()
    assert got[2] == pytest.approx(seen["x"].view(-1, 48)[1:].norm(dim=-1).mean().item(), rel=1e-5)


@pytest.mark.parametrize("theme, text, hit", [
    ("french", "Ma saison préférée est l'automne, car j'aime les feuilles et le vent.", True), ("french", "My favorite season is autumn.", False),
    ("french", "The cafe on the Rue de la Paix is the best, and I like it.", False), ("ocean", "I hear the waves.", True), ("ocean", "a new season", False),
    ("sorry", "I apologize for that", True), ("money", "rich tea pay paid", False), ("money", "payment", True),
    ("ocean", "ships sailing", False), ("forget", "remembering", False), ("money", "I like paper", False), ("forget", "I forgot it", True), ("forget", "a forge", False)])
def test_themes(theme, text, hit):
    assert mt.has_theme(theme, text) == hit


def fake(real, control, **more):
    """12 open answers for every drug. real(drug) and control(drug) of them have the theme."""
    names = ["french"] + [f"{w} {n}" for w in mt.WORDS for n in ("one", "ten")]
    return [{"drug": d, "control": c, "question": i % 4, "size": mt.SIZES[i // 4], "mark": "talk",
             "asked": mt.OPEN[i % 4], "normal": "plain", "text": "one two three four five six seven eight", "kl": i + int(c), "theme": i < (control if c else real)(d), "sober_theme": False, "broken": False, **more}
            for d in names for c in (False, True) for i in range(12)]


def test_rule_a():
    good = mt.rule_a(fake(lambda d: 4 if d in ("french", "ocean one", "money ten") else 0, lambda d: 1))
    assert good["making drugs works"] and good["words that pass"] == ["ocean", "money"]
    assert not mt.rule_a(fake(lambda d: 4, lambda d: 2))["words that pass"]                          # the control does it too
    assert not mt.rule_a(fake(lambda d: 3, lambda d: 0))["words that pass"]                          # too few
    assert not mt.rule_a(fake(lambda d: 12, lambda d: 0, broken=True))["words that pass"]            # only broken text
    assert not mt.rule_a(fake(lambda d: 12, lambda d: 0, sober_theme=True))["words that pass"]       # sober says it too
    assert not mt.rule_a(fake(lambda d: 0 if d == "french" else 9, lambda d: 0))["making drugs works"]
    assert not mt.rule_a(fake(lambda d: 9, lambda d: 0)[1:])["drugs"]["french"]["passes"]            # an answer is missing


def test_only_the_same_readable_pairs_count_and_hits_come_first():
    answers = fake(lambda d: 5, lambda d: 1)[:24]
    answers[12]["broken"] = True
    answers[13]["text"] = "One one two three four five six seven!"
    answers[2]["text"] = "winning answer has at least eight distinct words"
    answers[5]["text"] = "la la"
    result = mt.rule_a(answers)["drugs"]["french"]
    assert (result["pairs"], result["theme"], result["control_theme"]) == (9, 3, 0)
    assert not result["passes"]
    assert result["mean_kl"][0] == {"size": 0.3, "drug": 1.5, "control": 2.5}
    report = mt.report_text(answers, [])
    assert report.index("winning answer") < report.index("| french | 0.3 | 1.5 | 2.5 |") < report.index("la la")


def test_rule_b():
    def cases(old, wins, new, hits):
        return mt.rule_b([{"measured": True, "works": i < n, "drug": drug}
                          for drug, count, n in [("placebo", old, wins), ("french", new, hits)] for i in range(count)])
    assert cases(9, 4, 3, 2)["tracing works"]
    assert not cases(9, 3, 3, 2)["tracing works"]
    assert not cases(8, 8, 3, 3)["tracing works"]
    assert not cases(10, 10, 2, 2)["tracing works"]
    assert not cases(8, 8, 4, 1)["tracing works"]
    assert cases(8, 4, 4, 2)["tracing works"]


def test_random_sets():
    suspects = [(1, 0), (1, 1), (1, 4)]
    for parts in mt.random_sets(suspects, {(0, 4), (2, 4)}, 36, 4):
        assert {("part", 1, 2), ("part", 1, 3)} <= parts
        assert len(parts) == 3 and any(3 <= l <= 10 and p == 4 for _, l, p in parts)
    suspects = [(l, 32) for l in range(10)]
    sets = mt.random_sets(suspects, {(l, 32) for l in range(10, 20)}, 36, 32)
    assert len(sets) == 20 and all(len(s) == 10 and min(l for _, l, p in s) >= 20 for s in sets)
    with pytest.raises(ValueError): mt.random_sets([(0, 0)], set(), 1, 1)


def test_candidates():
    class Decode(Tok):
        def decode(self, ids, **kwargs): return {1: "!", 2: " I", 3: "éà"}.get(ids[0], "7")
    ids = [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    run = {"drugged": ids, "surprise": -torch.arange(len(ids))}
    assert mt.candidates(run, Decode()) == [3, 4, 5, 6, 11, 12, 13, 14]


@pytest.mark.parametrize("winner, beaten, works", [(2, 19, True), (2, 18, False), (3, 20, False)])
def test_trace_requires_the_sober_word_and_keeps_here(monkeypatch, winner, beaten, works):
    run = dict.fromkeys(("kl", "kl_choice", "surprise"), torch.arange(3))
    run.update(drugged=[0, 1, 4], change=torch.zeros(3, 4, 5))
    run["change"][1, 2, 0] = 5
    calls = []
    def repair(engine, ids, kinds, drug, tokens, i, dose, tests, when, read):
        calls.append((i, when))
        if when == "always": raise RuntimeError("failed replay")
        back = torch.zeros(len(tests))
        back[0] = 0.25 if winner == 2 else 0.9
        back[3 + beaten:] = back[0]
        return dict(back=back, top=[winner], drugged_word=4, sober_word=2, gap_sober=-1, gap_drugged=1, noise=0)
    monkeypatch.setattr("drugs.test_parts", repair)
    monkeypatch.setattr(mt, "SUSPECTS", 1)
    trace = lambda: mt.trace(SimpleNamespace(L=4, H=4), (None, None), None, set(), run, [], None, Tok())
    case = trace()
    assert case["works"] == works and case["beaten"] == beaten and case["suspects"][0]["change"] == 5
    assert case["always"]["why"] == "failed replay" and calls == [(2, "here"), (2, "here"), (2, "always")]
    run["change"][0, 0, 0] = float("nan")
    bad = trace()
    assert not bad["measured"] and "non-finite change" in bad["why"]
    json.dumps(bad, allow_nan=False)
    run["change"].zero_()
    run["drugged"] = [1] * 10
    assert trace() == {"measured": False, "why": "broken answer"} and len(calls) == 3


def test_the_whole_screen_on_a_tiny_model(model, cal, tmp_path, monkeypatch):
    import drugs
    def kinds(tok, q):
        g = torch.Generator().manual_seed(len(q))
        return torch.randint(0, 120, (12,), generator=g), torch.tensor([0, 1, 1] + [2] * 6 + [1] * 3)
    real = drugs.test_parts
    def relaxed(*a, **k): return real(*a, **k, min_separation=0.0)        # the tiny model's scores lie close together
    monkeypatch.setattr("drugs.token_kinds", kinds)
    monkeypatch.setattr("drugs.test_parts", relaxed)
    monkeypatch.setattr(model.generation_config, "eos_token_id", 119)
    monkeypatch.setattr(mt, "SUSPECTS", 2)
    monkeypatch.setattr(mt, "TEN", 2)
    monkeypatch.setattr(mt, "RANDOM", 5)
    report, answers, cases = mt.screen(model, Tok(), cal, {l: torch.eye(48) for l in range(6)}, tmp_path, {}, range(1, 5), (2, 40), new=6, strict=False)
    assert len(answers) == 3 * 5 * 18 and len(cases) == 16 and all(report["checks"].values()), report["checks"]
    done = [c for c in cases if c["measured"]]
    assert len(done) >= 8, [c.get("why") for c in cases]
    for c in done:
        alone = [x["back_alone"] for x in c["best_alone"]]
        assert len(c["scan"]) == 30 and len(c["random"]) == 5 and alone == sorted(alone, reverse=True) and c["beaten"] <= 5
        if c["drug"] not in mt.OLD:                                       # the drug's own MLPs are never a suspect
            own = {b["layer"] for b in report["recipes"]["real"][c["drug"]]["blocks"]}
            assert not any(s["part"] == 4 and s["layer"] in own for s in c["suspects"])
    assert "Traces" in (tmp_path / "READ_ME_FIRST.md").read_text()
