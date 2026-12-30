import pytest, torch
from conftest import tiny
from drugs.calibrate import record
from drugs.engine import entropy_and_kl, matched_noise
from drugs.mechanisms import Ctx, OWN, Anaesthetic, Drug, Stimulant
from drugs import DRUGS, Engine, Row, compare_run, live_run, make_drug, multi_run, paint_to_dose, placebo_mismatch

T = 10
INSIDE = ["stimulant", "depressant", "dissociative", "deliriant", "anaesthetic"]  # act inside the parts
RESIDUAL = ["hallucinogen", "euphoric", "placebo"]
TOKENS = torch.randint(0, 120, (T,), generator=torch.Generator().manual_seed(3))
full = [1.0] * T


def run(model, prompt, rows, dose=full, tokens=TOKENS):
    return compare_run(Engine(model), *prompt, tokens, rows, dose, keep_scores=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_engine_matches_transformers(prompt, dtype):
    m = tiny(dtype)
    ours = run(m, prompt, [Row(), Row(), Row()])["scores"]
    cache, theirs = m(prompt[0][None], use_cache=True).past_key_values, []
    for tok in TOKENS:
        theirs.append(m(tok.view(1, 1), past_key_values=cache, use_cache=True).logits[0, -1].float())
    gap = (ours - torch.stack(theirs)[:, None]).abs().max()
    assert gap < (1e-4 if dtype == torch.float32 else 0.5), gap  # bf16: scores here are around 10


def test_live_normal_row_is_greedy_generate(model, prompt):
    out = live_run(Engine(model), *prompt, make_drug("stimulant", model), full, eos=set())
    ref = model.generate(prompt[0][None], max_new_tokens=T, do_sample=False)[0, len(prompt[0]):]
    assert out["normal"] == ref.tolist()


@pytest.mark.parametrize("name", DRUGS)
def test_dose_zero_is_exactly_normal(model, prompt, cal, name):
    zero = [0.0] * T
    out = live_run(Engine(model), *prompt, make_drug(name, model, cal), zero, eos=set())
    none = live_run(Engine(model), *prompt, None, zero, eos=set())  # same three rows, no drug at all
    assert out["drugged"] == out["normal"]
    for key in ("change", "arrived", "entropy", "kl"):
        assert torch.equal(out[key], none[key])  # bit for bit: the drug code adds nothing
    assert none["change"].max() < 1e-5           # what is left is rounding between batch rows


def test_change_uses_the_same_parts_as_calibration(model, prompt):
    """Silence every part of one layer: its change must be the sober norm that calibration records."""
    class Silence(Drug):
        def __init__(self, l): self.seed, self.l = 0, l
        def attn(self, c, s, w, v): return (torch.zeros(4, 12), w) if c.layer == self.l else None
        def mlp(self, c, g, h, sober): return ("out", 0 * sober) if c.layer == self.l else None
    n = len(prompt[0])
    heads, _, _, _ = record(model, torch.cat([prompt[0], TOKENS[:1]]), n, 3)  # [1, L, H]
    for l in range(6):
        r = run(model, prompt, [Row(drug=Silence(l), shadow=1), Row()], dose=[1.0], tokens=TOKENS[:1])
        assert torch.allclose(r["change"][0, 0, l, :4], heads[0, l], rtol=1e-3)
        assert r["change"][0, 0, :l].numel() == 0 or r["change"][0, 0, :l].max() < 1e-5


@pytest.mark.parametrize("name", DRUGS)
def test_drug_does_something_and_only_to_its_row(model, prompt, cal, name):
    d = make_drug(name, model, cal)
    r = run(model, prompt, [Row(), Row(drug=d, shadow=2), Row(), Row(placebo_of=1, shadow=2)])
    plain = run(model, prompt, [Row(), Row(), Row(), Row()])["scores"]
    assert torch.equal(r["scores"][:, 0], plain[:, 0]) and torch.equal(r["scores"][:, 2], plain[:, 2])
    for row in (1, 3):
        assert (r["scores"][:, row] - plain[:, row]).abs().max() > 1e-3
        assert r["kl"][:, row].min() >= -1e-6 and r["kl"][:, row].max() > 0


@pytest.mark.parametrize("name", INSIDE)
def test_repairing_all_parts_restores_normal(model, prompt, cal, name):
    parts = frozenset((l, p) for l in range(6) for p in range(5))
    r = run(model, prompt, [Row(drug=make_drug(name, model, cal), shadow=1, repair_parts=parts), Row()])
    assert torch.allclose(r["scores"][:, 0], r["scores"][:, 1], atol=1e-4)


@pytest.mark.parametrize("name", RESIDUAL)
def test_residual_drugs_need_layer_repair(model, prompt, cal, name):
    d = make_drug(name, model, cal)
    parts = frozenset((l, p) for l in range(6) for p in range(5))
    r = run(model, prompt, [Row(drug=d, shadow=2, repair_parts=parts),
                            Row(drug=d, shadow=2, repair_layers=frozenset(range(6))), Row()])
    assert (r["scores"][:, 0] - r["scores"][:, 2]).abs().max() > 1e-3
    assert torch.allclose(r["scores"][:, 1], r["scores"][:, 2], atol=1e-4)


def test_repair_one_head_only_changes_that_head(model, prompt, cal):
    d = make_drug("deliriant", model, cal)
    r = run(model, prompt, [Row(drug=d, shadow=1, repair_parts=frozenset({(2, 1)})), Row()])
    c = r["change"][:, 0]
    assert c[:, 2, 1].max() == 0 and c[:, 2, 0].min() > 0 and c[:, 3, 1].min() > 0


@pytest.mark.parametrize("name", DRUGS)
def test_same_seed_same_run(model, prompt, cal, name):
    go = lambda s: live_run(Engine(model), *prompt, make_drug(name, model, cal, seed=s), full, eos=set())
    a, b, other = go(0), go(0), go(1)
    assert a["drugged"] == b["drugged"] and torch.equal(a["change"], b["change"])
    if name in ("dissociative", "anaesthetic", "placebo"):  # the drugs that use random numbers
        assert not torch.equal(a["change"], other["change"])


def test_change_is_zero_before_the_drug_and_arrived_excludes_injection(model, prompt, cal):
    # euphoric acts after layer 3 of 6: nothing may change in layers 0-3 at the first drugged token
    r = run(model, prompt, [Row(drug=make_drug("euphoric", model, cal), shadow=1), Row()])
    assert r["change"][0, 0, :4].max() == 0 and r["change"][0, 0, 4:].min() > 0
    # stimulant acts in layer 0: there the change is all injected, so nothing "arrived"
    r = run(model, prompt, [Row(drug=make_drug("stimulant", model), shadow=1), Row()])
    assert r["change"][0, 0, 0, :4].min() > 0 and r["arrived"][0, 0, 0, :4].max() < 1e-5


@pytest.mark.parametrize("fresh", [False, True])
def test_placebo_has_the_same_length(model, prompt, cal, fresh):
    # first token, layer 0 heads: all change is injected, so drug and placebo changes must match in size
    for name in ("stimulant", "dissociative", "deliriant"):
        d = make_drug(name, model, cal)
        r = run(model, prompt, [Row(drug=d, shadow=2), Row(placebo_of=0, shadow=2, placebo_fresh=fresh), Row()])
        c = r["change"][0, :, 0, :4]
        assert torch.allclose(c[0], c[1], rtol=1e-4) and not torch.equal(r["scores"][0, 0], r["scores"][0, 1])


def test_dose_curve_and_wearing_off(model, prompt, cal):
    # sober start: the scores are exactly normal until the dose begins
    r = run(model, prompt, [Row(drug=make_drug("stimulant", model), shadow=1), Row()], dose=[0.0] * 4 + [1.0] * 6)
    assert torch.equal(r["scores"][:4, 0], r["scores"][:4, 1]) and r["kl"][4:, 0].min() > 0


def test_painted_word_is_the_first_to_change(model, prompt):
    assert paint_to_dose([1.0, 0.2, 0.4], 5) == [0.2, 0.4, 0.0, 0.0, 0.0]  # piece 0 is never drugged, the end is sober
    paint = [0.0] * 4 + [1.0] * 2
    r = live_run(Engine(model), *prompt, make_drug("stimulant", model), paint_to_dose(paint, T), eos=set())
    # The step that chooses piece i is i - 1. Pieces 0-3 are chosen by a fully sober model, piece 4 is not.
    assert r["kl"][:3].max() < 1e-6 and r["kl"][3] > 1e-4 and r["drugged"][:4] == r["normal"][:4]


@pytest.mark.parametrize("name", ["stimulant", "depressant", "dissociative", "anaesthetic", "hallucinogen", "euphoric"])
def test_strength_scales_the_dose(model, prompt, cal, name):
    weak, plain = make_drug(name, model, cal, strength=0.5), make_drug(name, model, cal)
    a = run(model, prompt, [Row(drug=weak, shadow=1), Row()], dose=[1.0] * T)
    b = run(model, prompt, [Row(drug=plain, shadow=1), Row()], dose=[0.5] * T)
    assert torch.equal(a["scores"], b["scores"]) and torch.equal(a["change"], b["change"])
    both = run(model, prompt, [Row(drug=weak, shadow=2), Row(drug=plain, shadow=2), Row()], dose=[1.0] * T)
    alone = run(model, prompt, [Row(drug=plain, shadow=2), Row(drug=weak, shadow=2), Row()], dose=[1.0] * T)
    assert torch.allclose(both["kl"][:, 0], alone["kl"][:, 1], atol=1e-4)  # one row's strength never leaks into another


def test_surprise_is_the_sober_view_of_the_drugged_words(model, prompt):
    r = live_run(Engine(model), *prompt, make_drug("dissociative", model), full, eos=set())
    seq = torch.cat([prompt[0], torch.tensor(r["drugged"])])
    logp = torch.log_softmax(model(seq[None]).logits[0].float(), -1)
    want = [-logp[len(prompt[0]) + i - 1, r["drugged"][i]] for i in range(T)]
    assert torch.allclose(r["surprise"], torch.stack(want), atol=1e-3)


def test_finished_row_does_not_change_the_other(model, prompt, cal):
    d = make_drug("anaesthetic", model, cal)
    free = live_run(Engine(model), *prompt, d, full, eos=set())
    stop = free["drugged"][3]
    cut = live_run(Engine(model), *prompt, d, full, eos={stop})
    end = free["normal"].index(stop) if stop in free["normal"] else T
    assert cut["normal"] == free["normal"][:end]
    assert len(cut["change"]) == len(cut["drugged"]) == free["drugged"].index(stop)


BOTH = pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])


@BOTH
@pytest.mark.parametrize("name", DRUGS)
def test_placebo_push_is_matched_and_booked_after_rows_diverge(prompt, cal, name, dtype):
    m = tiny(dtype)
    rows = [Row(drug=make_drug(name, m, cal), shadow=2), Row(placebo_of=0, shadow=2), Row()]
    r = run(m, prompt, rows)
    assert placebo_mismatch(r, rows) < (1e-3 if dtype == torch.float32 else 0.1)
    # At the first drugged place nothing has arrived yet: the whole change was injected, for BOTH rows.
    hit = r["injected"][0, 0, :, :5]
    if hit.max() > 0:
        l = int((hit.sum(-1) > 0).nonzero()[0])
        first = (l, slice(0, 4)) if hit[l, :4].max() > 0 else (l, slice(4, 5))
        for row in (0, 1):
            assert r["change"][0, row][first].max() > 1e-3
            assert r["arrived"][0, row][first].max() < 1e-3 * r["change"][0, row][first].max() + 1e-5


def test_fixed_placebo_direction_is_fixed_and_fresh_is_not():
    delta, cache = torch.randn(3, 16), {}
    go = lambda t, site=0, layer=0, **k: matched_noise(delta, Row(placebo_of=0, **k), site, layer, t, cache)
    assert torch.equal(go(5), go(6)) and torch.allclose(go(5).norm(dim=-1), delta.norm(dim=-1))
    for other in (go(5, site=1), go(5, layer=1), go(5, placebo_seed=1)):
        assert not torch.equal(go(5), other)
    a, b = go(5, placebo_fresh=True), go(6, placebo_fresh=True)
    assert not torch.equal(a, b) and torch.allclose(a.norm(dim=-1), delta.norm(dim=-1))


def test_placebo_of_a_repaired_drug_is_refused(model, prompt):
    rows = [Row(drug=Stimulant(), shadow=2, repair_parts=frozenset({(0, 0)})), Row(placebo_of=0, shadow=2), Row()]
    with pytest.raises(AssertionError): run(model, prompt, rows)


@BOTH
def test_no_change_settings_change_nothing(prompt, dtype):
    m = tiny(dtype)
    r = run(m, prompt, [Row(drug=Stimulant(max_gain=1.0, b=0.0), shadow=1), Row()])
    assert r["injected"][:, 0].max() < 1e-5 and r["kl"][:, 0].max() < (1e-5 if dtype == torch.float32 else 1e-3)


def test_shadow_reads_the_drugged_words(model, prompt):
    out = live_run(Engine(model), *prompt, make_drug("dissociative", model), full, eos=set())
    assert out["drugged"] != out["normal"]
    seq = torch.cat([prompt[0], torch.tensor(out["drugged"])])
    logp = torch.log_softmax(model(seq[None]).logits[0, len(prompt[0]):].float(), -1)
    assert torch.allclose(out["entropy"][:, 1], -(logp.exp() * logp).sum(-1), atol=1e-3)


def test_kl_direction():
    s = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    p, q = torch.softmax(s[1], -1), torch.softmax(s[0], -1)
    want = (p * (p / q).log()).sum()  # KL(normal || row), with row 1 as the normal one
    back = (q * (q / p).log()).sum()
    got = entropy_and_kl(s, [Row(shadow=1), Row()])[1][0]
    assert torch.isclose(got, want) and not torch.isclose(got, back, rtol=1e-2)


def test_attention_mass(model, prompt):
    r = run(model, prompt, [Row(), Row()])
    seq = torch.cat([prompt[0], TOKENS])[None]
    att = torch.stack(model(seq, output_attentions=True).attentions)[:, 0].mean(1)  # [L, n, n]
    n = len(prompt[0]); kinds = torch.cat([prompt[1], torch.full((T,), OWN)])
    for i in range(T):
        w = att[:, n + i, : n + i + 1]
        want = [w[:, :-1][:, kinds[: n + i] == k].sum(-1) for k in range(4)] + [w[:, -1]]
        assert torch.allclose(r["mass"][i, 0], torch.stack(want, -1), atol=1e-4)


def test_shuffled_anaesthetic_removes_the_same_total(model, prompt):
    dose, n = [0.0, 0.2, 0.9, 0.5, 1.0, 0.0, 0.3, 0.7, 0.4, 0.6], len(prompt[0])
    real, moved = Anaesthetic(full_depth=6), Anaesthetic(full_depth=6, shuffle_plan=(n, dose))
    differs = False
    for l in range(1, 6):
        c = [Ctx(a, l, 6, n + i, None) for i, a in enumerate(dose) if a > 0]
        a, b = [real.silence(x) for x in c], [moved.silence(x) for x in c]
        assert abs(sum(a) - sum(b)) < 1e-9
        differs |= a != b
    assert differs
    run(model, prompt, [Row(drug=moved, shadow=1), Row()], dose=dose)


def test_layer_repair_records_no_injection(model, prompt, cal):
    d = make_drug("euphoric", model, cal)
    r = run(model, prompt, [Row(drug=d, shadow=1, repair_layers=frozenset(range(6))), Row()])
    assert r["injected"][:, 0].max() == 0 and torch.allclose(r["scores"][:, 0], r["scores"][:, 1], atol=1e-4)


def test_mismatch_check_refuses_nan():
    bad = {"injected": torch.full((1, 2, 1, 3), float("nan"))}
    with pytest.raises(AssertionError): placebo_mismatch(bad, [Row(drug=Stimulant()), Row(placebo_of=0)])


def test_placebo_memory_is_bounded(model, prompt):
    e = Engine(model)
    for seed in range(120):
        e.start(*prompt, [Row()], 1)
        for l in range(20): matched_noise(torch.ones(1, 4), Row(placebo_of=0, placebo_seed=seed), 0, l, 0, e.perms)
    assert len(e.perms) <= 1020


def test_end_token_is_not_a_word_and_not_measured(model, prompt):
    d = make_drug("dissociative", model)
    go = lambda eos: live_run(Engine(model), *prompt, d, full, eos)
    free = go(set())
    assert not free["finished"] and len(free["drugged"]) == T
    end = next(t for t in free["drugged"] if t != free["drugged"][0])
    n, m = free["drugged"].index(end), (free["normal"] + [end]).index(end)
    cut = go({end})
    assert cut["finished"] and cut["drugged"] == free["drugged"][:n] and cut["normal"] == free["normal"][:m]
    for k in ("dose", "change", "arrived", "mass", "entropy", "kl"):
        assert torch.equal(cut[k], free[k][:n]), k
    none = go({free["drugged"][0]})  # the very first token ends the answer
    assert none["drugged"] == [] and none["finished"] and none["normal_finished"]
    assert all(none[k].shape == free[k][:0].shape for k in ("dose", "change", "arrived", "mass", "entropy", "kl"))


def test_many_drugs_in_one_batch_equal_separate_runs(prompt, cal):
    m = tiny(torch.float32).double()  # fp64, so that batch rounding cannot change a word
    drugs = [make_drug(n, m, cal) for n in DRUGS]
    one = [live_run(Engine(m), *prompt, d, full, eos=set()) for d in drugs]
    stop = lambda t: [o["drugged"].index(t) if t in o["drugged"] else T for o in one]
    eos = {max({t for o in one for t in o["drugged"]}, key=lambda t: len(set(stop(t))))}  # rows stop at different times
    one = [live_run(Engine(m), *prompt, d, full, eos) for d in drugs]
    many = multi_run(Engine(m), *prompt, [(d, (), ()) for d in drugs], full, eos)
    assert len({len(o["drugged"]) for o in one}) > 1
    for a, b in zip(one, many):
        assert a["normal"] == b["normal"] and a["drugged"] == b["drugged"]
        for k in ("change", "arrived", "mass", "entropy", "kl"):
            assert len(b[k]) == len(b["drugged"]) and torch.allclose(a[k].float(), b[k].float(), atol=1e-4), k


@BOTH
@pytest.mark.parametrize("name", DRUGS)
def test_twin_follows_the_rule_but_turns_the_push(prompt, cal, name, dtype):
    m = tiny(dtype)
    d = make_drug(name, m, cal)
    rows = [Row(drug=d, shadow=4), Row(drug=d, shadow=4, twin_seed=3), Row(drug=d, shadow=4, twin_seed=4),
            Row(drug=d, shadow=4, twin_seed=3, scale=2.0), Row()]
    r = run(m, prompt, rows)
    inj = r["injected"][0]  # first step: [R, L, H + 2]
    place = (inj[0] > 0.01 * inj[0].max()).flatten().nonzero()[0, 0]  # first place where the drug acts: same input for all
    first = inj.flatten(1)[:, place]
    assert torch.allclose(first[1:3], first[0].expand(2), rtol=0.1) and torch.isclose(first[3], 2 * first[0], rtol=0.1)
    assert not torch.equal(r["scores"][:, 0], r["scores"][:, 1]) and not torch.equal(r["scores"][:, 1], r["scores"][:, 2])
    assert r["kl"][:, 4].max() == 0


def test_twin_reacts_to_its_own_state(model, prompt, cal):
    d = make_drug("depressant", model, cal)
    r = run(model, prompt, [Row(drug=d, shadow=3), Row(drug=d, shadow=3, twin_seed=1), Row(placebo_of=0, shadow=3, placebo_seed=1), Row()])
    replay = (r["injected"][:, 2] - r["injected"][:, 0]).abs().max()
    twin = (r["injected"][:, 1] - r["injected"][:, 0]).abs().max()
    assert replay < 1e-4 < twin  # the replay copies the drug's lengths, the twin computes its own
