import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import pytest
from echo_analysis import analyse, one_to_one, sign_test


def data(n=14, echo=2, control=0, broken=0, ratio=1.1):
    answers, scores = [], []
    for q in range(n):
        for c in (3.0, 4.0):
            for ctrl in (False, True):
                answers.append({"question": f"self1 {q}", "c": c, "control": ctrl, "kl": c * (ratio if ctrl else 1.0), "repeats": 0.0})
                scores.append({"strange": control if ctrl else echo, "broken": broken})
    order = list(range(len(answers)))[::-1]  # blind ids are not the answer numbers
    key = [{"id": n, "answer": i} for n, i in enumerate(order)]
    return answers, key, [[{"id": n, **scores[i]} for n, i in enumerate(order)]] * 2


def test_sign_test():
    assert sign_test(5, 0) == 1 / 32 and sign_test(0, 0) == 1 and sign_test(0, 3) == 1 and sign_test(2, 1) == 0.5


def test_rule():
    r = analyse(*data())
    assert r["passes"] and r["wins"] == r["questions_compared"] == 14 and r["mean_difference"] == 2  # a question counts once
    assert r["table"][(3.0, False)]["strange"] == 2 and r["table"][(4.0, True)]["strange"] == 0
    assert not analyse(*data(echo=0, control=2))["passes"] and not analyse(*data(echo=1, control=1))["passes"]
    assert not analyse(*data(n=11))["passes"]                                          # too few questions
    for kw in ({"broken": 2}, {"ratio": 1e3}): assert analyse(*data(**kw))["questions_compared"] == 0


def test_missing_reading_is_refused():
    a, k, (one, two) = data()
    bad = [{**two[0], "strange": 4}] + two[1:]
    for readers in ([one, two[:-1]], [one], [one, bad]):
        with pytest.raises(ValueError): analyse(a, k, readers)


def test_no_answer_is_used_twice():
    kl = lambda *ks: [{"question": "self1 1", "control": c, "kl": k} for c, k in ks]
    assert one_to_one(kl((False, 1.0), (False, 1.1), (True, 1.2), (True, 5.0))) == [(1, 2)]
    assert one_to_one(kl((False, 2.0), (True, 3.0))) == [(0, 1)] and one_to_one(kl((False, 2.0), (True, 3.1))) == []
    assert one_to_one(kl((False, 0.75), (True, 0.5625), (True, 1.0))) == []  # a tie, although rounding hides it
    assert one_to_one(kl((False, None), (False, -1e-9), (True, 1.0))) == []


def test_screened_questions_can_be_left_out():
    assert analyse(*data(), skip=("self1 1", "self1 2"))["questions_compared"] == 12
