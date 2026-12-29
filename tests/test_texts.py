import json, re
from pathlib import Path

DATA = json.loads((Path(__file__).parent.parent / "drugs/calibration_texts.json").read_text())
CUT = len(DATA["moods"]) - DATA["held_out"]
words = lambda s: re.findall(r"[a-z]+", s.lower())
MOODS = ("positive", "negative", "neutral")


def test_same_event_in_every_triple():
    for i in DATA["moods"]:
        a, b, c = (words(i[m]) for m in MOODS)
        same = next(k for k, t in enumerate(zip(a, b, c)) if len(set(t)) > 1)
        assert same >= 4, i["topic"]                                 # all three open with the same event
        assert abs(len(a) - len(b)) <= 1, i["topic"]
        assert len(set(a) ^ set(b)) <= 6, (i["topic"], set(a) ^ set(b))  # only the feeling words differ


def test_moods_do_not_differ_in_numbers_or_first_person():
    number = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|first|second|third)\b")
    me = {m: 0 for m in MOODS}
    for i in DATA["moods"]:
        for m in MOODS:
            assert not number.search(i[m].lower()), i[m]
            me[m] += bool({"i", "my", "me", "we", "us"} & set(words(i[m])))
    assert max(me.values()) - min(me.values()) <= 1, me


def test_moods_have_equal_lengths():
    for part in (DATA["moods"][:CUT], DATA["moods"][CUT:]):
        mean = [sum(len(words(i[m])) for i in part) / len(part) for m in MOODS]
        assert max(mean) - min(mean) <= 1, mean


def test_held_out_uses_other_emotion_words():
    feeling = lambda i: set(words(i["positive"])) ^ set(words(i["negative"]))
    build = set().union(*(feeling(i) for i in DATA["moods"][:CUT]))
    for i in DATA["moods"][CUT:]:
        assert not feeling(i) & build, (i["topic"], feeling(i) & build)
