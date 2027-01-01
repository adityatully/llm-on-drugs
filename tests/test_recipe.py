from copy import deepcopy

import pytest
import torch

from conftest import tiny
from drugs import (DRUGS, Amnesia, Engine, RecipeDrug, Row, check_recipe, compare_run,
                   doses, make_drug, other_neurons, push_amount, reading_dose)
from drugs.candidates import Dissolver, Echo, Synesthete
from drugs.mechanisms import Ctx, Drug


ADD = dict(kind="neurons", layer=1, neurons=[2, 3], mode="add", amount=-12.5)
SCALE = dict(kind="neurons", layer=1, neurons=[4, 5], mode="scale", amount=4)
HEADS = dict(kind="heads", layer=1, heads=[2, 3], amount=0.2)


def recipe(*blocks):
    return dict(format=1, name="Test", when="both", blocks=list(blocks))


def check(data, **kw):
    return check_recipe(data, 6, 4, 96, **kw)


@pytest.mark.parametrize("bad", [
    None, [], {}, {**recipe(ADD), "extra": None},
    *[{k: v for k, v in recipe(ADD).items() if k != key} for key in recipe(ADD)],
    *[{**recipe(ADD), "format": x} for x in (True, 1.0, "1", 2)],
    *[{**recipe(ADD), "name": x} for x in ("", " ", "x" * 61, 1)],
    *[{**recipe(ADD), "when": x} for x in ("never", [], None)],
    *[{**recipe(ADD), "blocks": x} for x in (None, {}, [], [None], [[]])],
    recipe(*[dict(ADD, neurons=[j]) for j in range(11)]),
    *[recipe({k: v for k, v in b.items() if k != key}) for b in (ADD, HEADS) for key in b],
    recipe(dict(ADD, extra=1)), recipe(dict(HEADS, mode="scale")),
    recipe(dict(ADD, kind=[])), recipe(dict(ADD, kind="head")),
    *[recipe(dict(ADD, layer=x)) for x in (-1, 6, True, 1.0, "2")],
    *[recipe(dict(ADD, mode=x)) for x in ("multiply", [], False)],
    *[recipe(dict(ADD, neurons=x)) for x in (1, [], [True], [1.0], [-1], [96], [2, 2], list(range(65)))],
    *[recipe(dict(HEADS, heads=x)) for x in ("1", [], [False], [-1], [4], [1, 1])],
    recipe(ADD, dict(SCALE, neurons=[3])), recipe(HEADS, dict(HEADS, heads=[2])),
    *[recipe(dict(ADD, amount=x)) for x in (True, "3", None, float("nan"), float("inf"),
                                           -float("inf"), 10**400, -401, 400.1)],
    *[recipe(dict(SCALE, amount=x)) for x in (-10.1, 21)],
    *[recipe(dict(HEADS, amount=x)) for x in (-0.1, 1.1, False)]
])
def test_invalid_recipe(bad):
    with pytest.raises(ValueError, match=r"^[^.]+\.$"):
        check(bad)


def test_limits_are_inclusive():
    data = recipe(dict(ADD, amount=-400, neurons=list(range(64))), dict(ADD, layer=0, amount=400),
                  dict(SCALE, neurons=[95], amount=-10), dict(SCALE, layer=5, amount=20),
                  dict(HEADS, amount=0), dict(HEADS, layer=5, amount=1))
    data["name"] = "x" * 60
    assert check(data) == data


@pytest.mark.parametrize("when", ["reading", "answering", "both"])
def test_doses(prompt, when):
    kinds = prompt[1]
    read, dose = doses(dict(recipe(ADD), when=when), kinds, 3, 0.6)
    assert read == (None if when == "answering" else reading_dose(kinds, 0.6))
    assert dose == [0.0 if when == "reading" else 0.6] * 3


def run(model, prompt, rows, a=1.0):
    return compare_run(Engine(model), *prompt, [3, 7, 1], rows, [a] * 3, keep_scores=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hooks_and_isolation(prompt, dtype):
    model = tiny(dtype)
    data = recipe(ADD, SCALE, HEADS)
    drug = RecipeDrug(check(data))
    c = Ctx(0.37, 1, 6, 14, None)
    h = torch.linspace(-1, 1, 96).to(dtype)
    z = torch.linspace(-1, 1, 48).view(4, 12).to(dtype)
    want_h, want_z = h.clone(), z.clone()
    want_h[2:4] = h[2:4].float() - 0.37 * 12.5
    want_h[4:6] = h[4:6].float() * (1 + 0.37 * 3)
    want_z[2:] = z[2:].float() * (1 - 0.37 * 0.8)
    kind, got = drug.mlp(c, None, h, None)
    assert kind == "neurons" and torch.equal(got, want_h)
    assert torch.equal(drug.heads(c, z), want_z)
    c.layer = 0
    assert drug.mlp(c, None, h, None) is None and drug.heads(c, z) is None

    rows = [Row(), Row(drug=drug, shadow=2), Row()]
    plain = run(model, prompt, [Row(), Row(shadow=2), Row()])
    zero = run(model, prompt, rows, 0)
    assert all(torch.equal(zero[k], v) for k, v in plain.items())
    on = run(model, prompt, rows)["scores"]
    assert torch.equal(on[:, [0, 2]], plain["scores"][:, [0, 2]])
    assert (on[:, 1] - plain["scores"][:, 1]).abs().max() > 0.01


def test_add_vector_and_identity_scale(model, prompt):
    col = model.model.layers[1].mlp.down_proj.weight.detach()[:, 2]
    amount = push_amount(model, 1, 2, 3.0)
    assert (amount * col).norm().item() == pytest.approx(3)
    class Vector(Drug):
        def mlp(self, c, g, h, sober):
            if c.layer == 1:
                return "out", sober + c.a * amount * col
    add = RecipeDrug(recipe(dict(ADD, neurons=[2], amount=amount)))
    identity = RecipeDrug(recipe(dict(SCALE, amount=1)))
    rows = [Row(drug=add), Row(drug=Vector()), Row(drug=identity), Row()]
    scores = run(model, prompt, rows, 0.7)["scores"]
    torch.testing.assert_close(scores[:, 0], scores[:, 1], atol=1e-4, rtol=0)
    assert torch.equal(scores[:, 2], scores[:, 3])


def test_control(model):
    data = recipe(dict(ADD, neurons=list(range(10, 21))), SCALE, HEADS)
    original = deepcopy(data)
    state = torch.get_rng_state()
    control = other_neurons(data, model, 17)
    assert torch.equal(state, torch.get_rng_state())
    assert data == original and control == other_neurons(data, model, 17)
    check(control, limit=13)
    with pytest.raises(ValueError):
        check(control)
    *adds, scale, heads = control["blocks"]
    assert set(heads["heads"]) == {0, 1} and heads["amount"] == HEADS["amount"]
    assert scale["amount"] == SCALE["amount"]
    chosen = [b["neurons"][0] for b in adds] + scale["neurons"]
    assert len(set(chosen)) == len(chosen) == 13
    assert not set(chosen).intersection(data["blocks"][0]["neurons"] + SCALE["neurons"])
    W = model.model.layers[1].mlp.down_proj.weight.detach()
    for j, b in enumerate(adds, 10):
        assert b["layer"] == 1 and b["amount"] < 0
        old = (ADD["amount"] * W[:, j]).norm()
        new = (b["amount"] * W[:, b["neurons"][0]]).norm()
        torch.testing.assert_close(new, old)
    with pytest.raises(ValueError):
        other_neurons(recipe(dict(HEADS, heads=[0, 1, 2])), model, 3)


def test_control_respects_amount_limit(model):
    W = model.model.layers[1].mlp.down_proj.weight.detach()
    order = W.norm(dim=0).argsort().tolist()
    data = recipe(dict(ADD, neurons=[order[-2]], amount=400))
    control = check(other_neurons(data, model, 17))
    assert control["blocks"][0]["neurons"] == [order[-1]]
    with pytest.raises(ValueError, match="amount limit"):
        other_neurons(recipe(dict(ADD, neurons=[order[-1]], amount=400)), model, 17)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_repair_undoes_add_and_records_remaining_push(prompt, dtype):
    model = tiny(dtype)
    drug = RecipeDrug(recipe(ADD))
    rows = [Row(), Row(drug=drug, shadow=0, repair_neurons=frozenset({(1, 2), (1, 3)})),
            Row(drug=drug, shadow=0, repair_neurons=frozenset({(1, 2)})),
            Row(drug=RecipeDrug(recipe(dict(ADD, neurons=[3]))), shadow=0)]
    rec = run(model, prompt, rows)
    torch.testing.assert_close(rec["scores"][:, 1], rec["scores"][:, 0], atol=1e-4, rtol=0)
    assert rec["injected"][:, 1].max() < 1e-4
    torch.testing.assert_close(rec["scores"][:, 2], rec["scores"][:, 3], atol=1e-4, rtol=0)
    torch.testing.assert_close(rec["injected"][:, 2], rec["injected"][:, 3], atol=1e-4, rtol=0)
    assert rec["arrived"][0, 2, 1, 4] < 1e-4


def test_all_neurons_and_precedence(model, prompt):
    drug = make_drug("stimulant", model)
    all_neurons = frozenset((2, j) for j in range(96))
    one = frozenset({(2, 0)})
    rows = [Row(), Row(drug=drug, shadow=0, repair_neurons=all_neurons)]
    for kw in (dict(repair_parts={(2, 4)}), dict(repair_layers={2})):
        rows.extend([Row(drug=drug, shadow=0, **kw), Row(drug=drug, shadow=0, repair_neurons=one, **kw)])
    rec = run(model, prompt, rows)
    for value in rec.values():
        torch.testing.assert_close(value[:, 1], value[:, 2], atol=1e-4, rtol=0)
        for j in (2, 4):
            assert torch.equal(value[:, j], value[:, j + 1])


def test_output_push_survives_neuron_repair(model, prompt):
    class Offset(Drug):
        def mlp(self, c, g, h, sober):
            if c.layer in (0, 1):
                return "out", sober + 0.1
    rows = [Row(), Row(drug=Offset(), shadow=0, repair_neurons=frozenset((1, j) for j in range(96)))]
    rec = run(model, prompt, rows)
    assert rec["arrived"][:, 1, 1, 4].max() < 1e-5
    torch.testing.assert_close(rec["injected"][:, 1, 1, 4], torch.full((3,), 0.1 * 48**0.5))


def test_neuron_repair_assertions(model, prompt):
    fixed = Row(drug=RecipeDrug(recipe(ADD)), repair_neurons=frozenset({(1, 2)}))
    with pytest.raises(AssertionError):
        run(model, prompt, [fixed])
    fixed.shadow = 1
    with pytest.raises(AssertionError):
        run(model, prompt, [fixed, Row(), Row(placebo_of=0)])
    fixed.drug = None
    with pytest.raises(AssertionError):
        run(model, prompt, [fixed, Row(), Row(shadow=0)])


def test_empty_repair_is_exact(model, prompt, cal):
    drugs = [make_drug(name, model, cal) for name in DRUGS] + [Amnesia([(1, 0)])]
    drugs.extend([Dissolver(torch.eye(1, 48), torch.zeros(1), [1]), Echo(torch.zeros(1, 96), [1]),
                  Synesthete(torch.eye(5, 48), torch.zeros(48), -1, 1)])
    rows = [Row()] + [Row(drug=d, shadow=0) for d in drugs]
    before = run(model, prompt, rows)
    for row in rows:
        row.repair_neurons = frozenset()
    after = run(model, prompt, rows)
    assert all(torch.equal(after[k], v) for k, v in before.items())


def test_reading_needs_a_question():
    with pytest.raises(ValueError, match="question"):
        doses(recipe(ADD), torch.tensor([0, 1, 1]), 3, 1.0)


def test_fully_undone_drug_records_no_push(prompt):
    model = tiny(torch.bfloat16)
    drug = RecipeDrug(recipe(dict(ADD, neurons=list(range(64)), amount=400)))
    rec = run(model, prompt, [Row(), Row(drug=drug, shadow=0, repair_neurons=frozenset((1, j) for j in range(64)))])
    assert rec["injected"][:, 1].max() == 0
    assert torch.equal(rec["scores"][:, 0], rec["scores"][:, 1])
