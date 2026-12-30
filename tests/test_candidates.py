import json, re, sys
from pathlib import Path

import pytest, torch
from conftest import tiny
from drugs import Engine, Row, compare_run, live_run, multi_run
from drugs.candidates import (CANDIDATES, SENSES, SWAP, Dissolver, Echo, Synesthete, calibrate_candidates, calibrate_echo,
                              check_directions, make_candidate, neurons, residuals)
from drugs.mechanisms import Ctx

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
T = 10
TOKENS = torch.randint(0, 120, (T,), generator=torch.Generator().manual_seed(3))
DATA = json.loads((Path(__file__).parent.parent / "drugs/candidate_texts.json").read_text())
ctx = lambda a=1.0, layer=18, t=30: Ctx(a, layer, 36, t, torch.zeros(t + 1))
words = lambda s: re.findall(r"[a-z]+", s.lower())


def sequences(seed, n):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(0, 120, (12,), generator=g), 3) for _ in range(n)]


@pytest.fixture(scope="module")
def groups():
    pair = lambda s: tuple(sequences(s, 2))
    return {"self": [[pair(10 * i), pair(10 * i + 1)] for i in range(6)],
            "senses": {k: sequences(500 + i, 3) for i, k in enumerate((*SENSES, "neutral"))}}


@pytest.fixture(scope="module")
def ccal(model, groups):
    return calibrate_candidates(model, groups, sequences(900, 20))


def strong(name, ccal, **kw):
    c = make_candidate(name, ccal, **{**{"dissolver": {}, "echo": {"c": 8.0}, "synesthete": {"c": 5.0}}[name], **kw})
    if name == "synesthete": c.band = -1e9  # random texts have no senses: let it act on every token
    return c


# ---- the formulas ----

def test_dissolver_puts_every_token_halfway():
    v = torch.nn.functional.normalize(torch.randn(2, 16, generator=torch.Generator().manual_seed(0)), dim=-1)
    mid, x = torch.tensor([0.5, -1.0]), torch.arange(16.0)
    d = Dissolver(v, mid, [16, 17])
    for i, l in enumerate((16, 17)):
        full, half = x + d.resid(ctx(1.0, l), x), x + d.resid(ctx(0.5, l), x)
        assert torch.isclose(full @ v[i], mid[i], atol=1e-4)
        assert torch.isclose(half @ v[i], (x @ v[i] + mid[i]) / 2, atol=1e-4)
        other = lambda y: y - (y @ v[i]) * v[i]
        assert torch.allclose(other(full), other(x), atol=1e-4)  # everything else is kept
    assert d.resid(ctx(1.0, 15), x) is None and d.resid(ctx(1.0, 18), x) is None
    with pytest.raises(AssertionError): Dissolver(v, mid, [16, 17], c=1.5)


def test_echo_by_hand():
    e = Echo(torch.tensor([[1.0, 1.0, 1.0]]), [12], c=2.0, keep=0.5)
    c = lambda t, a=1.0: ctx(a, 12, t)
    h = torch.tensor([3.0, -4.0, 0.5])
    assert e.mlp(c(5), None, h, None) is None                       # nothing remembered yet
    kind, out = e.mlp(c(6), None, torch.zeros(3), None)
    assert kind == "neurons" and torch.allclose(out, torch.tensor([3.0, -4.0, 0.0]))   # 2 * 0.5 * h, weak neuron forgotten
    _, out = e.mlp(c(7, 0.5), None, torch.zeros(3), None)
    assert torch.allclose(out, torch.tensor([0.75, -1.0, 0.0]))     # faded once, half the dose
    _, out = e.mlp(c(10), None, torch.zeros(3), None)               # tokens 8 and 9 were sober
    assert torch.allclose(out, torch.tensor([3.0, -4.0, 0.0]) * 0.5 ** 4)
    assert e.mlp(ctx(1.0, 13), None, h, None) is None
    with pytest.raises(AssertionError): e.mlp(c(10), None, h, None)  # the same token twice = a shared drug
    e.reset()
    assert e.mlp(c(5), None, h, None) is None


def test_synesthete_moves_one_sense_to_its_partner():
    s = Synesthete(torch.eye(5, 8), torch.zeros(8), band=0.5, layer=18)
    for i, name in enumerate(SENSES):
        x = torch.zeros(8); x[i], x[7] = 2.0, 9.0
        y, j = x + s.resid(ctx(), x), SENSES.index(SWAP[name])
        assert y[i] == 0 and y[j] == 2 and y[7] == 9 and i != j
    assert s.resid(ctx(), torch.full((8,), 0.4)) is None             # neutral text is left alone
    assert s.resid(ctx(layer=17), torch.ones(8)) is None


# ---- calibration ----

def test_echo_threshold_leaves_the_right_share(model):
    normal = sequences(900, 20)
    e = calibrate_echo(model, normal, share=0.05)
    h = torch.cat([neurons(model, ids, start, e["layers"]) for ids, start in normal])  # [180, n, M]
    assert ((h > e["theta"]).sum(0) == 9).all() and e["tokens"] == 180


def test_calibration_shapes_and_decoy(model, ccal, groups):
    s = ccal["self"]
    assert s["layers"] == [3, 4] and ccal["echo"]["layers"] == [2, 3] and ccal["senses"]["layer"] == 3
    for k in ("v", "decoy"): assert torch.allclose(s[k].norm(dim=-1), torch.ones(2), atol=1e-5)
    assert (s["v"] * s["decoy"]).sum(-1).abs().max() < 1e-5
    diff = lambda f: torch.stack([residuals(model, *i[f][0], [3, 4]).mean(0) - residuals(model, *i[f][1], [3, 4]).mean(0) for i in groups["self"]]).mean(0)
    want = sum(torch.nn.functional.normalize(diff(f), dim=-1) for f in (0, 1))
    assert torch.allclose(torch.nn.functional.normalize(want, dim=-1), s["v"], atol=1e-4)
    r = check_directions(model, ccal, groups)
    assert r["senses_total"] == 15 and len(r["writer_above_reader"]["pronouns"]) == 2


def test_residuals_are_what_the_engine_gives_to_the_drug(model, prompt):
    seen = {}
    class Look(Dissolver):
        def __init__(self): self.seed = 0
        def resid(self, c, x): seen[c.layer] = x.clone()
    ids = torch.cat([prompt[0], TOKENS[:1]])
    compare_run(Engine(model), *prompt, TOKENS[:1], [Row(drug=Look())], [1.0])
    assert torch.allclose(residuals(model, ids, len(ids) - 1, [2, 3])[0], torch.stack([seen[2], seen[3]]), rtol=1e-3, atol=1e-3)


# ---- inside the engine ----

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", CANDIDATES)
def test_dose_zero_acts_nowhere_and_sober_rows_stay_sober(prompt, groups, name, dtype):
    m = tiny(dtype)
    cal, e = calibrate_candidates(m, groups, sequences(900, 20)), Engine(m)
    none = live_run(e, *prompt, None, [0.0] * T, eos=set())
    zero = live_run(e, *prompt, strong(name, cal), [0.0] * T, eos=set())
    for k in none: assert torch.equal(zero[k], none[k]) if torch.is_tensor(none[k]) else zero[k] == none[k]
    rows = lambda d: [Row(), Row(drug=d, shadow=0), Row()]
    on = compare_run(e, *prompt, TOKENS, rows(strong(name, cal)), [1.0] * T, keep_scores=True)["scores"]
    off = compare_run(e, *prompt, TOKENS, rows(None), [0.0] * T, keep_scores=True)["scores"]
    assert torch.equal(on[:, 0], off[:, 0]) and torch.equal(on[:, 2], off[:, 2])
    assert torch.isfinite(on).all() and (on[:, 1] - off[:, 1]).abs().max() > 1e-3


@pytest.mark.parametrize("name", CANDIDATES)
def test_same_drug_object_twice_gives_the_same_run(model, prompt, ccal, name):
    d, e = strong(name, ccal), Engine(model)
    a, b = (live_run(e, *prompt, d, [1.0] * T, eos=set()) for _ in range(2))
    for k in a: assert torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k]


def test_shared_memory_is_refused(model, prompt, ccal):
    d = strong("echo", ccal)
    with pytest.raises(AssertionError): multi_run(Engine(model), *prompt, [(d, (), ()), (d, (), ())], [1.0] * T, set())


def test_repairing_all_parts_undoes_the_echo(model, prompt, ccal):
    parts = frozenset((l, p) for l in range(6) for p in range(5))
    r = compare_run(Engine(model), *prompt, TOKENS, [Row(drug=strong("echo", ccal), shadow=1, repair_parts=parts), Row()], [1.0] * T, keep_scores=True)
    assert torch.allclose(r["scores"][:, 0], r["scores"][:, 1], atol=1e-3)


@pytest.mark.parametrize("name", CANDIDATES)
def test_many_rows_and_twins_equal_separate_runs(model, prompt, ccal, name):
    e, twins = Engine(model), (None, 5)
    both = multi_run(e, *prompt, [(strong(name, ccal), (), (), t) for t in twins], [1.0] * T, set())
    assert not torch.allclose(both[0]["kl"], both[1]["kl"])
    for t, r in zip(twins, both):
        alone = multi_run(e, *prompt, [(strong(name, ccal), (), (), t)], [1.0] * T, set())[0]
        assert alone["drugged"] == r["drugged"] and torch.allclose(alone["kl"], r["kl"], atol=1e-3)
        assert (r["push"] > 0).any() and r["push"].shape == (len(r["drugged"]),)


# ---- the texts ----

def test_texts_do_not_leak():
    so, se = DATA["self_other"], DATA["senses"]
    role = {"i", "you", "me", "my", "your", "one", "writing", "reading", "speaker", "listener"}
    for i in so["items"]: assert not role & set(words(i["did"])), i
    assert len({i["topic"] for i in so["items"]}) == 26 and len({i["topic"] for i in se["items"]}) == 13
    for i in se["items"]:  # same grammar for every sense: adjective noun and adjective noun
        assert i["start"].endswith(" they noticed")
        for k in (*SENSES, "neutral"):
            assert re.fullmatch(r"[a-z]+ [a-z]+ and [a-z]+ [a-z]+", i[k]), i[k]
            a1, n1, _, a2, n2 = words(i[k])
            assert n1[-1] == n2[-1] == "s" and not any(w.endswith(("ing", "y")) for w in (a1, a2)), i[k]  # nor may word endings
    cut = len(se["items"]) - se["held_out"]
    content = lambda items: {w for i in items for k in SENSES for w in words(i[k])} - {"and"}
    assert content(se["items"][:cut]) & content(se["items"][cut:]) == {"barks"}  # unseen words in the test ("barks" changes its sense)
    asked = " ".join((Path(__file__).parent.parent / f"docs/{f}.md").read_text() for f in ("questions", "self_questions", "self_questions_2"))
    assert not any(p in asked for p in DATA["normal_prompts"])


def test_pairs_need_a_close_positive_kl():
    from candidates_test import match
    a = lambda kl, control, drug="echo": {"question": "q", "drug": drug, "control": control, "kl": kl}
    get = lambda kl, *controls: match([a(kl, False), a(1.0, True, "dissolver"), *(a(k, True) for k in controls)])[0]
    for x, y in ((2.0, 3.0), (3.0, 2.0)): assert get(x, y) == {"drugged": 0, "control": 2, "kl_ratio": 1.5, "comparable": True}
    assert get(1.0, 9.0, 0.5, 1.2)["control"] == 4 and not get(1.0, 1.6)["comparable"]
    for bad in (-1e-8, 0.0, None, float("nan")):
        assert get(bad, 1.0)["control"] is None and get(1.0, bad)["control"] is None and not get(bad, bad)["comparable"]
