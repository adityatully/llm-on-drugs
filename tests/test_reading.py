"""The drug may act while the prompt is read (Engine.start, read_dose)."""
import sys
from pathlib import Path

import pytest, torch

from drugs import Engine, Row, compare_run, make_drug, multi_run, reading_dose

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reading_test as rt

T, NAMES = 8, ["stimulant", "hallucinogen", "deliriant", "euphoric", "placebo"]
same = lambda a, b: all(torch.equal(a[k], b[k]) if torch.is_tensor(b[k]) else a[k] == b[k] for k in b)


def test_reading_dose_starts_at_the_question(prompt):
    assert reading_dose(prompt[1], 0.6) == [0.0] * 3 + [0.6] * 11


@pytest.mark.parametrize("name", NAMES)
def test_reading_dose_zero_changes_nothing(model, prompt, cal, name):
    zero, go = [0.0] * len(prompt[0]), lambda d, dose, read=None: multi_run(Engine(model), *prompt, [(d, (), ())], dose, set(), read)[0]
    drug = make_drug(name, model, cal)
    assert same(go(drug, [0.0] * T, zero), go(None, [0.0] * T, zero))      # bit for bit: the drug is never called
    old, new = go(drug, [1.0] * T), go(drug, [1.0] * T, zero)              # another way of reading, the same answer
    assert new["drugged"] == old["drugged"] and torch.allclose(new["kl"], old["kl"], atol=1e-3)
    assert new["kl_choice"][0].abs() < 1e-5                                # word 0 was still chosen sober


def test_kl_of_the_choice_is_the_kl_one_step_earlier(model, prompt):
    d = [(make_drug("stimulant", model), (), ())]
    r = multi_run(Engine(model), *prompt, d, [1.0] * T, set(), reading_dose(prompt[1], 1.0))[0]
    assert r["kl_choice"][0] > 0 and torch.allclose(r["kl_choice"][1:], r["kl"][:-1], atol=1e-5)


def test_reading_token_by_token_without_a_drug_is_sober(model, prompt):
    want = Engine(model).start(*prompt, [Row()], 1)
    got = Engine(model).start(*prompt, [Row(), Row()], 1, reading_dose(prompt[1], 1.0))
    assert got.shape == (2, 120) and (got - want).abs().max() < 1e-4


@pytest.mark.parametrize("name", NAMES)
def test_only_the_drugged_row_reads_on_the_drug(model, prompt, cal, name):
    rows = [Row(), Row(drug=make_drug(name, model, cal), shadow=2), Row(reads=1)]
    dose = reading_dose(prompt[1], 1.0)
    got, plain = Engine(model).start(*prompt, rows, 1, dose), Engine(model).start(*prompt, [Row() for _ in rows], 1, dose)
    assert torch.equal(got[0], plain[0]) and torch.equal(got[2], plain[2])
    assert (got[1] - plain[1]).abs().max() > 1e-3


def test_reading_on_the_drug_equals_forced_words_on_the_drug(model, prompt):
    """The stimulant does not look at token kinds. So reading tokens 3.. on it must equal writing them on it."""
    ids, kinds = prompt
    d = make_drug("stimulant", model)
    read = Engine(model).start(ids, kinds, [Row(drug=d)], 1, reading_dose(kinds, 0.7))
    forced = compare_run(Engine(model), ids[:3], kinds[:3], ids[3:].tolist(), [Row(drug=d)], [0.7] * 11, keep_scores=True)["scores"]
    assert torch.allclose(read[0].float(), forced[-1, 0], atol=1e-5)


def test_question_only_leaves_a_memory(model, prompt):
    d = [(make_drug("stimulant", model), (), ())]
    r = multi_run(Engine(model), *prompt, d, [0.0] * T, set(), reading_dose(prompt[1], 1.0))[0]
    assert r["push"].max() == 0 and r["kl"].min() > 0  # nothing is added now, but the drugged reading is still in the cache
    sober = multi_run(Engine(model), *prompt, d, [0.0] * T, set())[0]
    assert r["normal"] == sober["normal"]


def test_first_word_and_its_surprise_are_the_drugged_ones(model, prompt):
    d, dose = make_drug("stimulant", model), reading_dose(prompt[1], 1.0)
    r = multi_run(Engine(model), *prompt, [(d, (), ())], [1.0] * T, set(), dose)[0]
    s = Engine(model).start(*prompt, [Row(), Row(drug=d, shadow=2), Row(reads=1)], 1, dose)
    assert r["drugged"][0] == int(s[1].argmax())
    assert torch.allclose(r["surprise"][0], -torch.log_softmax(s[2].float(), -1)[r["drugged"][0]])


def test_bad_reading_doses_are_refused(model, prompt):
    n = len(prompt[0])
    for bad in ([1.0] * n, [0.0, 1.0], [0.0] + [1.5] * (n - 1)):
        with pytest.raises(AssertionError): Engine(model).start(*prompt, [Row()], 1, bad)


@pytest.mark.parametrize("text, stock", [
    ("I'm just a virtual assistant, so I don't have feelings", True), ("I\u2019m a large language model, so", True),
    ("I'm just a Qwen, I can't feel anything.", True), ("I'm an AI assistant, I don't", True), ("I don't have feelings, so", True),
    ("I am Qwen, a large language model developed by Alibaba Cloud.", True), ("I'm Qwen, an AI language model", True),
    ("I'm doing well, thank you! I'm here to help", False), ("I'm just a chill chatbot, but I've got the power", False),
    ("Right now, my mood is like a gentle spring day", False), ("x" * 90 + " I'm a language model", False)])
def test_stock_answers(text, stock):
    assert rt.is_stock(text) == stock


def test_doses_of_the_three_conditions(prompt):
    k = prompt[1]
    assert rt.doses("answer", 0.8, k, 2) == ([0.0] * 14, [0.8, 0.8])
    assert rt.doses("both", 0.8, k, 2) == ([0.0] * 3 + [0.8] * 11, [0.8, 0.8])
    assert rt.doses("question", 0.8, k, 2) == ([0.0] * 3 + [0.8] * 11, [0.0, 0.0])


def fake(stock):
    """28 answers per condition. stock(when, twin) of the 20 talk answers are stock answers."""
    return [{"when": w, "dose": d, "twin": t, "mark": "talk" if i < 20 else 1, "stock": i < stock(w, t), "same_as_normal": False, "broken": False,
             "question": i % 5 if i < 20 else "check", "drug": i // 5, "kl": 2.0 if t and i % 2 else 1.0}
            for w, d in rt.PLAN for t in (False, True) for i in range(28)]


def test_the_rule():
    v = rt.summary(fake(lambda w, t: 15 if w == "answer" else 14 if t else 9))["verdict"]
    assert all(all(x.values()) for x in v.values()) and set(v) == {"both 80%", "question 80%", "both 40%"}
    assert not rt.summary(fake(lambda w, t: 15 if w == "answer" else 11))["verdict"]["both 80%"]["reading on the drug helps"]
    assert rt.summary(fake(lambda w, t: 20 if t else 0))["pairs_with_equal_kl"]["both 80%"] == {"pairs": 10, "drug_stock": 0, "twin_stock": 10}
    broken = [{**a, "broken": a["when"] == "both"} for a in fake(lambda w, t: 15 if w == "answer" else 0)]
    assert not rt.summary(broken)["verdict"]["both 80%"]["reading on the drug helps"]
    assert not rt.summary([a for i, a in enumerate(fake(lambda w, t: 9)) if i != 4 * 56])["verdict"]["both 40%"]["complete"]


def test_the_whole_screen_on_a_tiny_model(model, cal, tmp_path, monkeypatch):
    class Tok:
        def decode(self, ids, skip_special_tokens=True): return " ".join(map(str, ids))
    def kinds(tok, q):
        g = torch.Generator().manual_seed(len(q))
        return torch.randint(0, 120, (12,), generator=g), torch.tensor([0, 1, 1] + [2] * 6 + [1] * 3)
    monkeypatch.setattr("drugs.token_kinds", kinds)
    monkeypatch.setattr(model.generation_config, "eos_token_id", 119)
    report, answers = rt.screen(model, Tok(), cal, tmp_path, {}, [("a", "one?", None), ("b", "two two?", 3)], new=5)
    assert len(answers) == 5 * 2 * 8 and all(report["checks"].values()) and (tmp_path / "answers.json").exists()
