"""Amnesia: the drug, the head finder, the controls and the rule. CPU, tiny random model."""
import json, sys
from pathlib import Path

import pytest, torch

from drugs import Amnesia, Engine, Row, compare_run, live_run
from drugs.amnesia import CopyProbe, LookProbe, control_heads, copy_scores, head_sizes, random_texts, read_twice, top_heads

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import amnesia_test as at

HEADS = [(1, 0), (1, 3), (4, 2)]
WORDS = [5, 17, 80, 3, 44, 9]


def forced(model, prompt, rows, dose=1.0):
    return compare_run(Engine(model), *prompt, WORDS, rows, [dose] * len(WORDS), keep_scores=True)


@pytest.mark.parametrize("dose", [0.3, 1.0])
def test_same_as_turning_the_heads_down_in_transformers(model, prompt, dose):
    n, hooks = len(prompt[0]), []
    for l in {l for l, _ in HEADS}:
        def hook(_, a, l=l):
            z = a[0].clone().view(1, -1, 4, 12)
            for ll, h in HEADS:
                if ll == l: z[0, n:, h] *= 1 - dose  # only the answer, not the prompt
            return (z.flatten(2),)
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    want = model(torch.cat([prompt[0], torch.tensor(WORDS)])[None]).logits[0, n:]
    for h in hooks: h.remove()
    got = forced(model, prompt, [Row(), Row(drug=Amnesia(HEADS), shadow=0)], dose)
    assert torch.allclose(got["scores"][:, 1], want, atol=1e-4)
    assert (got["scores"][:, 0] - want).abs().max() > 1e-2


def test_only_the_chosen_heads_are_touched(model, prompt):
    push = forced(model, prompt, [Row(), Row(drug=Amnesia(HEADS), shadow=0)])["injected"][:, 1]  # [T, L, H+2]
    touched = {(l, p) for _, l, p in (push > 0).nonzero().tolist()}
    assert touched == set(HEADS)


def test_dose_zero_and_no_heads_change_nothing(model, prompt):
    a, b, c = (live_run(Engine(model), *prompt, d, [x] * 6, set()) for d, x in ((None, 1.0), (Amnesia(HEADS), 0.0), (Amnesia([]), 1.0)))
    assert a["drugged"] == b["drugged"] == c["drugged"]
    assert b["change"].max() < 1e-5 and b["push"].max() == 0 and c["push"].max() == 0


def test_strength_is_the_dose(model, prompt):
    weak = Amnesia(HEADS)
    weak.strength = 0.4
    a, b = forced(model, prompt, [Row(drug=weak)]), forced(model, prompt, [Row(drug=Amnesia(HEADS))], 0.4)
    assert torch.equal(a["scores"], b["scores"])


def test_copy_score_is_the_attention_to_the_next_word(model):
    texts = random_texts([1, 2], 10, 0, 119)
    got, _ = copy_scores(Engine(model), 119, texts)
    for b in range(2):
        ids = torch.cat([torch.tensor([119]), texts[b], texts[b]])
        att = torch.stack(model(ids[None], output_attentions=True).attentions)[:, 0]  # [L, H, 21, 21]
        # by hand: the word at place 11 + i is also at 1 + i, and what comes next is at 2 + i
        want = torch.stack([att[:, :, 11 + i, 2 + i] for i in range(9)]).mean(0)
        assert ids[11] == ids[1] and torch.allclose(got[b], want, atol=1e-5)


def test_copying_accuracy_and_that_the_first_copy_is_sober(model):
    texts, seen = random_texts([3, 4, 5], 8, 0, 119), []
    class Spy(Amnesia):
        def heads(self, c, z): seen.append(c.t); return super().heads(c, z)
    acc, _ = read_twice(Engine(model), 119, texts, [None, Spy(HEADS)])
    assert acc.shape == (2, 3) and min(seen) == 9 and max(seen) == 15
    for b in range(3):
        ids = torch.cat([torch.tensor([119]), texts[b], texts[b]])
        best = model(ids[None]).logits[0].argmax(-1)
        assert acc[0, b] == pytest.approx(float((best[9:16] == ids[10:17]).float().mean()))


def test_random_texts_repeat_no_word():
    t = random_texts([1, 2], 50, 100, 200)
    assert all(len(set(x.tolist())) == 50 for x in t) and t.min() >= 100 and t.max() < 200
    assert torch.equal(t, random_texts([1, 2], 50, 100, 200)) and not torch.equal(t[0], t[1])


def test_head_sizes(model):
    ids, got = torch.arange(20), {}
    hook = model.model.layers[2].self_attn.o_proj.register_forward_pre_hook(lambda _, a: got.update(z=a[0][0, 5:].view(-1, 4, 12)))
    model(ids[None]); hook.remove()
    got["z"] = got["z"].detach()
    alone = torch.zeros(15, 4, 12); alone[:, 3] = got["z"][:, 3]
    want = (alone.flatten(1) @ model.model.layers[2].self_attn.o_proj.weight.detach().T).norm(dim=-1).mean()
    size = head_sizes(model, [(ids, 5)])
    assert size.shape == (6, 4) and size[2, 3] == pytest.approx(float(want), rel=1e-4)


def test_look_probe(model, prompt):
    probe = LookProbe(len(prompt[0]))
    r = live_run(Engine(model), *prompt, probe, [1.0] * 4, set())
    ids = torch.cat([prompt[0], torch.tensor(r["drugged"])])
    att = torch.stack(model(ids[None], output_attentions=True).attentions)[:, 0]
    assert torch.allclose(probe.look(2, [4, 6]), att[:, :, 14 + 2, [4, 6]].sum(-1), atol=1e-5)
    assert r["drugged"] == r["normal"] and r["push"].max() == 0


def test_top_and_control_heads():
    score = torch.tensor([[.9, .0, .01, .3], [.0, .8, .02, .0]])
    size = torch.tensor([[2., 9., 1.9, 2.], [1., 5., 4., 6.]])
    assert top_heads(score, 2) == [(0, 0), (1, 1)]
    assert control_heads([(0, 0), (1, 1)], score, size) == [(0, 2), (1, 3)]      # nearest size, never the .3 head
    assert control_heads([(0, 0), (1, 1)], score, size, avoid=[(0, 2), (1, 3)], each=5, total=2) == [(0, 1), (1, 2)]
    assert control_heads([(0, 0), (0, 3), (0, 1)], score, size) is None
    size[0, 1:3] = 0.1                                                           # only far smaller heads are left
    assert control_heads([(0, 0)], score, size) is None
    size[0, 1:3] = 1.5                                                           # each is close enough, together they are not
    assert control_heads([(0, 0)], score, size) is None and control_heads([(0, 0)], score, size, total=1.4) == [(0, 1)]


def test_choose_the_number_of_heads():
    acc = {"sober": 1.0, 8: {"amnesia": .9, "control A": 1.}, 16: {"amnesia": .4, "control A": .7}, 32: {"amnesia": .4, "control A": .9}, 64: {"amnesia": .1, "control A": .9}}
    assert at.choose_k(acc) == 32
    assert at.choose_k({"sober": 0.5, 8: {"amnesia": 0., "control A": .5}}) is None  # the sober model must copy well first


def test_exactly_on_the_limit_counts():
    sober, control = torch.tensor([49, 49, 46, 46.]) / 49, torch.tensor([38.] * 4) / 49
    assert at.works(sober.mean().item(), 0.0, [control.mean().item()])
    assert not at.works(sober.mean().item(), 0.0, [control.mean().item() - 0.005])


def test_places_of_whole_names():
    class T:
        def decode(self, ids): return ["In", " spring", " In", "grid", " **", "In", "grid", "**", " Ingrids", " INGRID"][ids[0]]
    assert at.places(range(10), T(), "Ingrid") == [2, 5, 9]


def test_broken():
    assert at.is_broken("a", [1], [1, 2, 3]) and at.is_broken(" ", [1, 2], [1, 2]) and at.is_broken("x", [1, 2, 3, 4] * 5, [1] * 8)
    assert not at.is_broken("x y", [1, 2], [1, 2, 3, 4])


def test_missing_names():
    assert at.missing("Goodnight, biscuit! Love, PRIYA.", ["Priya", "Biscuit"]) == []
    assert at.missing("Goodnight, Biscuits. **Priya**", ["Priya", "Biscuit"]) == ["Biscuit"]
    assert at.missing("Pip's cheese", ["Pip"]) == []


def fake(lost, broken=0, sober_ok=20):
    """lost: {drug: how many of the 20 answers miss one name}"""
    return [{"prompt": i, "names": ["a", "b"], "drug": d, "dose": x, "missing": ["a"] if i < lost[d] else [], "sober_missing": [] if i < sober_ok else ["a"],
             "broken": d == "amnesia" and i < broken, "kl_median": 0.1, "finite": True} for d, x in at.CONFIGS for i in range(20)]


def test_the_rule():
    yes = lambda *a, **k: at.summary(fake(*a, **k), 20)["it forgets names"]
    assert yes({"amnesia": 12, "control A": 2, "control B": 1})             # 10 of 40 names more
    assert not yes({"amnesia": 12, "control A": 2, "control B": 3})         # the worse control counts
    assert not yes({"amnesia": 20, "control A": 0, "control B": 0}, broken=4)
    assert not yes({"amnesia": 14, "control A": 0, "control B": 0}, sober_ok=14)
    good = fake({"amnesia": 12, "control A": 2, "control B": 1})
    assert not at.summary(good, 20, [True, False])["it forgets names"]                   # a failed check
    assert not at.summary([a for a in good if a["prompt"] < 15], 20)["it forgets names"]  # whole prompts are missing
    bad = fake({"amnesia": 12, "control A": 2, "control B": 1}); bad[0]["finite"] = False
    assert not at.summary(bad, 20)["it forgets names"]
    assert not at.summary(fake({"amnesia": 20, "control A": 0, "control B": 0})[:-1], 20)["it forgets names"]


def test_prompts():
    p = json.loads((ROOT / "docs/amnesia_prompts.json").read_text())["prompts"]
    assert [x["id"] for x in p] == list(range(1, 21))
    assert all(len(x["names"]) == 2 and all(" " + n in x["prompt"] for n in x["names"]) for x in p)
    assert not set(at.FIND) & set(at.SWEEP) and not set(at.CHECK) & (set(at.FIND) | set(at.SWEEP))


class Tok:
    def decode(self, ids, skip_special_tokens=True): return "".join(f" {i}" for i in ids)


def run(model, cal, tmp_path, monkeypatch):
    def kinds(tok, q):
        g = torch.Generator().manual_seed(len(q))
        return torch.randint(0, 119, (12,), generator=g), torch.tensor([0, 1, 1] + [2] * 6 + [1] * 3)
    monkeypatch.setattr("drugs.token_kinds", kinds)
    monkeypatch.setattr(model.generation_config, "eos_token_id", 119)
    monkeypatch.setattr(at, "LOW", 2.0)  # a random model has no copying heads
    monkeypatch.setattr("drugs.amnesia.control_heads.__defaults__", (0.05, (), 1e9, 1e9))
    prompts = []
    for q in ("?" * i for i in range(1, 200)):  # prompts whose sober answer uses a word of the prompt: that is the "name"
        ids, kind = kinds(None, q)
        sober = live_run(Engine(model), ids, kind, None, [0.0] * 6, {119})["normal"]
        names = [str(t) for i, t in enumerate(sober) if i and t in ids.tolist() and t not in sober[:i]][:1]
        if names: prompts.append({"id": len(prompts) + 1, "prompt": q, "names": names})
        if len(prompts) == 2: break
    return at.screen(model, Tok(), cal, head_sizes(model, [(torch.arange(20), 5)]), 119, (0, 119), tmp_path, prompts, new=6, n=8, ks=(1, 2))


def test_the_whole_run_on_a_tiny_model(model, cal, tmp_path, monkeypatch):
    monkeypatch.setattr(at, "works", lambda *a: True)
    report, answers = run(model, cal, tmp_path, monkeypatch)
    assert len(answers) == 2 * 7 and all(report["checks"].values()) and report["copying_by_number_of_heads"]["chosen"] == 1
    groups = [{tuple(x) for x in report["check_on_new_texts"]["heads"][n]} for n in ("amnesia", "control A", "control B")]
    assert report["heads_that_look_at_the_name"]["names_seen"] == 2
    assert len(set.union(*groups)) == 3 and json.loads((tmp_path / "answers.json").read_text()) == answers


def test_no_names_are_tested_if_the_heads_do_not_copy(model, cal, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="STOP"): run(model, cal, tmp_path, monkeypatch)
    assert not (tmp_path / "answers.json").exists()
