import pytest
import torch

from drugs import Engine, RecipeDrug, Row, multi_run, random_like, reading_dose, test_parts
from conftest import tiny
from drugs.amnesia import CopyProbe
from drugs.part_test import ReplayEngine, replay_prefix
from drugs.suspects import estimate


from functools import partial
strict_parts = test_parts
strict_parts.__test__ = False
test_parts = partial(test_parts, min_separation=0.0)  # the tiny model's scores lie close together
test_parts.__test__ = False

DOSE = [0.5, 0.2, 0.7, 1.0, 0.9]
ALL = {("part", layer, part) for layer in range(6) for part in range(5)}
TESTS = [set(), {("neuron", 1, 2)}, {("part", 1, 4)}, {("layer", 2)},
         {("part", 3, 0), ("neuron", 1, 3)}, ALL]


@pytest.fixture
def frozen(model, prompt):
    recipe = dict(format=1, name="Test", when="both", blocks=[
        dict(kind="neurons", layer=1, neurons=[2, 3], mode="add", amount=12.5)])
    drug = RecipeDrug(recipe)
    read = reading_dose(prompt[1], 0.6)
    out = multi_run(Engine(model), *prompt, [(drug, (), ())], DOSE, set(), read)[0]
    return drug, out["drugged"], read


def replay(model, prompt, drug, tokens, i, read, when, test):
    """Slow reference with an independent prompt and answer replay for each repair."""
    engine = Engine(model)
    row = Row(drug=drug, shadow=0)
    def enable():
        row.repair_parts = frozenset(x[1:] for x in test if x[0] == "part")
        row.repair_layers = frozenset(x[1] for x in test if x[0] == "layer")
        row.repair_neurons = frozenset(x[1:] for x in test if x[0] == "neuron")
    if when == "always":
        enable()
    engine.start(*prompt, [Row(), Row(drug=drug, shadow=0), row], i, read)
    for t in range(i):
        if t == i - 1:
            enable()
        scores, _ = engine.step(torch.full((3,), tokens[t]), DOSE[t])
    return scores.float()


@pytest.mark.parametrize("when", ["here", "always"])
@pytest.mark.parametrize("during_prompt", [False, True])
def test_frozen_replay_and_batching(model, prompt, frozen, when, during_prompt):
    drug, tokens, read = frozen
    if not during_prompt:
        read = None
        tokens = multi_run(Engine(model), *prompt, [(drug, (), ())], DOSE, set())[0]["drugged"]
    i = 3
    ref = torch.stack([replay(model, prompt, drug, tokens, i, read, when, test) for test in TESTS])
    sober, chosen = ref[0, :2].argmax(-1).tolist()
    assert chosen == tokens[i] and chosen != sober
    gaps = ref[:, :, chosen] - ref[:, :, sober]
    s, d = gaps[0, :2]
    expected = (d - gaps[:, 2]) / (d - s)
    for batch, order in [(1, list(range(6))), (32, list(range(6))), (4, [3, 0, 5, 4, 1, 2])]:
        out = test_parts(Engine(model), *prompt, drug, tokens, i, DOSE,
                         [TESTS[j] for j in order], when=when, read_dose=read, batch=batch)
        assert out["sober_word"] == sober and out["drugged_word"] == chosen
        assert out["gap_sober"] == pytest.approx(float(s), abs=1e-4)
        assert out["gap_drugged"] == pytest.approx(float(d), abs=1e-4)
        torch.testing.assert_close(out["gap"], gaps[order, 2], atol=1e-4, rtol=0)
        torch.testing.assert_close(out["back"], expected[order], atol=1e-4, rtol=0)
        assert torch.equal(out["top"], ref[order, 2].argmax(-1))
        assert abs(out["back"][order.index(0)]) < 1e-5
        assert abs(out["back"][order.index(5)] - 1) < 1e-5


def test_here_only_reads_prefix_once(model, prompt, frozen):
    class CountingEngine(Engine):
        starts = 0
        steps = 0

        def start(self, *args, **kwargs):
            self.starts += 1
            return super().start(*args, **kwargs)

        def step(self, *args, **kwargs):
            self.steps += 1
            return super().step(*args, **kwargs)

    engine = CountingEngine(model)
    drug, tokens, read = frozen
    test_parts(engine, *prompt, drug, torch.tensor(tokens), 3, DOSE, TESTS, read_dose=read, batch=2)
    assert engine.starts == 1
    assert engine.steps == sum(a > 0 for a in read) + 2 + 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_prefix_is_exact_and_unchanged(prompt, dtype):
    model = tiny(dtype)
    drug = RecipeDrug(dict(format=1, name="Test", when="both", blocks=[
        dict(kind="neurons", layer=1, neurons=[2, 3], mode="add", amount=12.5)]))
    read = reading_dose(prompt[1], 0.6)
    dose = [0.6] * 4
    tokens = multi_run(Engine(model), *prompt, [(drug, (), ())], dose, set(), read)[0]["drugged"]
    args = *prompt, drug, tokens, 3, dose
    prefix = replay_prefix(ReplayEngine(model), *args, read)
    assert prefix.keys.shape[1] == 2 and prefix.pos == len(prompt[0]) + 2
    saved = [x.clone() for x in (prefix.keys, prefix.values, prefix.kinds)]
    for measure, extra, kwargs in [(estimate, (), {}), (strict_parts, (TESTS,), {"batch": 2})]:
        expected = measure(Engine(model), *args, *extra, read_dose=read, **kwargs)
        engine = Engine(model)
        actual = measure(engine, *args, *extra, read_dose=read, prefix=prefix, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if measure is strict_parts:
            with torch.inference_mode():
                engine.K.zero_()
                engine.V.zero_()
        assert prefix.pos == len(prompt[0]) + 2
        for old, current in zip(saved, (prefix.keys, prefix.values, prefix.kinds)):
            assert torch.equal(old, current)


def test_first_eligible_word_and_empty_batch(model, prompt, frozen):
    drug, tokens, read = frozen
    out = test_parts(Engine(model), *prompt, drug, tokens, 1, DOSE, [], read_dose=read)
    assert out["drugged_word"] == tokens[1]
    assert all(out[k].shape == (0,) for k in ("gap", "back", "top"))


def test_refuse_invalid_comparisons(model, prompt, frozen):
    drug, tokens, read = frozen
    for i in (-1, 0, len(tokens)):
        with pytest.raises(ValueError, match="word"):
            test_parts(Engine(model), *prompt, drug, tokens, i, DOSE, TESTS)
    with pytest.raises(ValueError, match="memory"):
        test_parts(Engine(model), *prompt, CopyProbe(2), tokens, 1, DOSE, TESTS)
    wrong = tokens.copy()
    wrong[3] = (tokens[3] + 1) % model.config.vocab_size
    with pytest.raises(ValueError, match="recorded"):
        test_parts(Engine(model), *prompt, drug, wrong, 3, DOSE, TESTS, read_dose=read)
    zero = [0.0] * len(tokens)
    normal = multi_run(Engine(model), *prompt, [(drug, (), ())], zero, set())[0]["drugged"]
    with pytest.raises(ValueError, match="same word"):
        test_parts(Engine(model), *prompt, drug, normal, 1, zero, TESTS)


def test_random_controls():
    tests = [set(), {("part", 0, 1), ("part", 0, 3), ("part", 3, 2),
                     ("neuron", 2, 3), ("neuron", 2, 4), ("neuron", 1, 3),
                     ("part", 0, 4), ("layer", 5)}]
    def kinds(test):
        return sorted(("mlp",) if x[0] == "part" and x[2] == 4 else x[:-1] for x in test)
    state = torch.get_rng_state()
    controls = random_like(tests, 6, 4, 96, 7)
    assert torch.equal(torch.get_rng_state(), state)
    assert controls == random_like(tests, 6, 4, 96, 7)
    for test, control in zip(tests, controls, strict=True):
        assert control.isdisjoint(test) and kinds(test) == kinds(control)
        for item in control:
            assert 0 <= item[1] < 6
            if item[0] == "neuron":
                assert 0 <= item[2] < 96
            if item[0] == "part":
                assert 0 <= item[2] <= 4
    for seed in range(60):  # the review's case: a random layer must not contain the random or the original MLP
        test = {("layer", 0), ("part", 1, 32)}
        control = random_like([test], 36, 32, 12288, seed)[0]
        layer, mlp = [next(x[1] for x in control if x[0] == k) for k in ("layer", "part")]
        assert len({layer, mlp, 0, 1}) == 4
    with pytest.raises(ValueError):
        random_like([ALL], 6, 4, 96, 7)


def test_gap_is_finer_than_bf16_scores(prompt):
    """The gaps of a bf16 model must not be rounded to the coarse steps of its scores."""
    model = tiny(torch.bfloat16)
    drug = RecipeDrug(dict(format=1, name="Test", when="both", blocks=[
        dict(kind="neurons", layer=1, neurons=[2, 3], mode="add", amount=12.5)]))
    tokens = multi_run(Engine(model), *prompt, [(drug, (), ())], DOSE, set())[0]["drugged"]
    for i in range(1, len(tokens)):
        try:
            out = test_parts(Engine(model), *prompt, drug, tokens, i, DOSE, [{("neuron", 2, j)} for j in range(40)])
            break
        except ValueError:
            continue
    else:
        pytest.fail("no word differs, choose another drug")
    assert (out["gap"] != out["gap"].to(torch.bfloat16).float()).any()
    assert out["gap"].unique().numel() > 10


@pytest.fixture(scope="module")
def coarse(prompt):
    """The review's case: a bf16 model where a repair that changes nothing once showed 10% recovery."""
    model = tiny(torch.bfloat16)
    drug = RecipeDrug(dict(format=1, name="Test", when="answering", blocks=[
        dict(kind="neurons", layer=0, neurons=[57, 44, 64, 40], mode="add", amount=0.6616427302360535)]))
    dose = [1.0] * 5
    return model, drug, dose, multi_run(Engine(model), *prompt, [(drug, (), ())], dose, set())[0]["drugged"]


def test_repair_without_a_change_gives_exactly_zero(prompt, coarse):
    model, drug, dose, tokens = coarse
    tests = [{("neuron", 0, j)} for j in range(33)]  # layer 0 reads the same words, so these neurons never changed
    out = test_parts(Engine(model), *prompt, drug, tokens, 1, dose, tests, batch=40)
    assert (out["back"] == 0).all() and out["noise"] == 0
    all_four = [{("neuron", 0, j) for j in (57, 44, 64, 40)}]
    assert test_parts(Engine(model), *prompt, drug, tokens, 1, dose, all_four)["back"].item() == pytest.approx(1, abs=1e-6)
    layer = [{("neuron", 1, j) for j in range(96)}, {("part", 1, 4)}]
    a, b = test_parts(Engine(model), *prompt, drug, tokens, 1, dose, layer)["back"].tolist()
    assert a == pytest.approx(b, abs=1e-6)


def test_batches_have_one_shape(model, prompt, frozen):
    drug, tokens, read = frozen
    seen = []
    class Spy(Engine):
        def step(self, tokens, a):
            seen.append(len(tokens))
            return super().step(tokens, a)
    out = test_parts(Spy(model), *prompt, drug, tokens, 3, DOSE, TESTS[:5], read_dose=read, batch=2)
    assert seen[-3:] == [5, 5, 5] and len(out["back"]) == 5


def test_refuse_words_that_are_too_close(model, prompt, frozen):
    drug, tokens, read = frozen
    with pytest.raises(ValueError, match="too close"):
        strict_parts(Engine(model), *prompt, drug, tokens, 3, DOSE, TESTS, read_dose=read, min_separation=1e6)


@pytest.mark.parametrize("bad", [("neuron", 1, -1), ("neuron", 6, 0), ("neuron", 1, 96), ("part", 1, 5), ("layer", 6),
                                 ("layer", 1, 1), ("part", 1), ("part", True, 1), ("word", 1, 1), ("part", 1.0, 1)])
def test_refuse_parts_that_do_not_exist(model, prompt, frozen, bad):
    drug, tokens, read = frozen
    with pytest.raises(ValueError, match="existing"):
        test_parts(Engine(model), *prompt, drug, tokens, 3, DOSE, [{bad}], read_dose=read)


def test_random_sets_are_found_when_they_exist():
    test = {("layer", l) for l in range(9)} | {("part", l, 32) for l in range(9, 18)}
    for seed in range(20):
        control = random_like([test], 36, 32, 12288, seed)[0]
        assert len({x[1] for x in control} | set(range(18))) == 36
    with pytest.raises(ValueError, match="twice"):
        random_like([{("layer", 1), ("neuron", 1, 5)}], 36, 32, 12288, 0)


def test_refuse_scores_that_drift_or_explode(model, prompt, frozen):
    drug, tokens, read = frozen
    class Bad(Engine):
        last = 0
        def step(self, tokens, a):
            scores, info = super().step(tokens, a)
            if self.pos == len(prompt[0]) + 3:
                self.last += 1
                self.final = self.final * (float("nan") if self.nan else self.last)
            return scores, info
    for nan, text in [(False, "different scores"), (True, "too strong")]:
        engine = Bad(model)
        engine.nan = nan
        with pytest.raises(ValueError, match=text):
            test_parts(engine, *prompt, drug, tokens, 3, DOSE, TESTS, read_dose=read, batch=2)


@pytest.mark.parametrize("kw", [dict(repair_neurons={(1, -1)}), dict(repair_neurons={(6, 0)}), dict(repair_parts={(0, 5)}), dict(repair_layers={-1})])
def test_engine_refuses_parts_that_do_not_exist(model, prompt, kw):
    with pytest.raises(AssertionError, match="existing"):
        Engine(model).start(*prompt, [Row(), Row(shadow=0, **{k: frozenset(v) for k, v in kw.items()})], 2)
