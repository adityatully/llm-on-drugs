"""CPU-only recording parity with direct Lab calls, including failed calls."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

import server
from drugs import lab
from drugs.stream import Refused
from scripts import record_lab as rec
from test_lab import Tokens


class Vocabulary(Tokens):
    def __call__(self, text, **kwargs):
        if text == "ocean":
            return {"input_ids": [42]}
        return super().__call__(text, **kwargs)


SETUP = dict(model="tiny", revision="test")
QUESTIONS = ("Tea?", "Coffee?")


@pytest.fixture
def runner(model, cal, monkeypatch):
    monkeypatch.setattr(rec, "WORDS", ("ocean",))
    monkeypatch.setattr(lab, "MAX_NEW", 12)
    # Make volatile fields identical for two independent calls.
    monkeypatch.setattr(lab, "time", SimpleNamespace(monotonic=lambda: 10.0))
    monkeypatch.setattr(lab, "secrets", SimpleNamespace(token_urlsafe=lambda n: "tiny"))
    runner = server.Runner(model, Vocabulary(), cal, {})
    runner.eos = set()
    runner.enable_lab({l: torch.eye(48).half() for l in range(5)}, tiny=True)
    return runner


def direct(fn, body):
    try:
        return rec.compact(fn(body))
    except Refused as exc:
        return {"error": str(exc)}


def test_recorded_answers(runner, tmp_path):
    api = runner.lab
    rec.record(runner, tmp_path, SETUP, {}, math.inf, QUESTIONS[:1])
    index = json.loads((tmp_path / "index.json").read_text())
    assert len(index["files"]) == len(index["drugs"]) == 7
    found = api.find({"word": "ocean"})
    assert index["drugs"][0]["find"] == rec.compact(found)
    assert index["drugs"][1]["find"] == direct(api.neuron, rec.FRENCH)
    counts = dict(trace=0, inside=0, scan=0, test=0)
    for drug, entry in zip(index["drugs"], index["files"], strict=True):
        raw = (tmp_path / entry["file"]).read_text()
        case = json.loads(raw)
        assert raw == json.dumps(case, separators=(",", ":"), ensure_ascii=False)
        assert case["seconds"] == entry["seconds"]
        if drug["name"] == "French":  # Outside the tiny model
            assert case["error"] == drug["find"]["error"]
            continue
        if drug["kind"] == "recipe":
            recipe = drug["recipe"]
            for block, n in zip(recipe["blocks"], found["neurons"], strict=True):
                amount = .6 * n["amount_at_1"] / math.sqrt(10)
                assert block == dict(kind="neurons", mode="add", layer=n["layer"],
                                     neurons=[n["neuron"]], amount=round(amount, 4))
                block["amount"] = amount
            spec, strength = dict(kind="recipe", recipe=recipe), 1
        else:
            spec, strength = dict(kind="ours", name=drug["name"]), .8
        events = list(api.run(dict(prompt=QUESTIONS[0], drug=spec, strength=strength)))
        assert case["run"] == rec.compact(events)
        done = events[-1][1]
        assert list(map(int, case["words"])) == rec.selected(done)
        for i, item in case["words"].items():
            target = dict(run=events[0][1]["run"], word=int(i))
            trace = direct(api.trace, target)
            assert item["trace"] == trace
            assert ("scan" in item) == (int(i) == done["pick"])
            if "scan" in item:
                scan = []
                try:
                    scan.extend(api.scan(target))
                except Refused as exc:
                    scan.append(("error", {"message": str(exc)}))
                assert item["scan"] == rec.compact(scan)
                counts["scan"] += 1
            if "error" in trace:
                assert item["test"] == item["inside"] == {}
                continue
            counts["trace"] += 1
            parts = [[s["layer"], s["part"]] for s in trace["suspects"]]
            assert len(parts) == 10
            tests = {f"{l},{p}": direct(api.test, dict(**target, parts=[[l, p]])) for l, p in parts}
            tests["all"] = direct(api.test, dict(**target, parts=parts))
            assert item["test"] == tests
            counts["test"] += sum("error" not in t for t in tests.values())
            inside = {str(l): direct(api.inside, dict(**target, layer=l)) for l, p in parts if p == api.H}
            assert item["inside"] == inside
            counts["inside"] += len(inside)
    assert all(counts.values()), counts


def test_resume(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "MAX_NEW", 1)
    clock = SimpleNamespace(monotonic=lambda: 0)
    monkeypatch.setattr(rec, "time", clock)
    original = rec.record_case
    calls = []

    def track(runner, drug, prompt, deadline):
        case = original(runner, drug, prompt, deadline)
        calls.append((prompt, drug["name"]))
        if len(calls) == 3:
            clock.monotonic = lambda: 2
        return case

    monkeypatch.setattr(rec, "record_case", track)
    rec.record(runner, tmp_path, SETUP, {}, 1, QUESTIONS)
    path = tmp_path / "index.json"
    partial = json.loads(path.read_text())
    assert len(partial["files"]) == len(calls) == 3
    first = tmp_path / partial["files"][0]["file"]
    modified = first.stat().st_mtime_ns
    # Simulate an interruption between the last case rename and the index rename.
    partial["files"].pop()
    rec.write(path, partial)
    rec.record(runner, tmp_path, SETUP, {}, math.inf, QUESTIONS)
    index = json.loads(path.read_text())
    assert calls == [(q, d["name"]) for q in QUESTIONS for d in index["drugs"]]
    assert len(index["files"]) == len(calls)
    assert first.stat().st_mtime_ns == modified
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(SystemExit, match="different recording settings"):
        rec.record(runner, tmp_path, SETUP, {}, math.inf, QUESTIONS[::-1])


def test_selection():
    words = [dict(i=i, text=text, surprise=i, testable=i != 5)
             for i, text in enumerate(["ok", "pick", "7", "éé", "a", "skip", "!"])]
    assert rec.selected(dict(words=words, pick=1)) == [1, 3, 2]


def test_stream_error_and_interruption(runner, monkeypatch):
    request = dict(prompt="", drug=dict(kind="ours", name="stimulant"), strength=.8)
    with pytest.raises(Refused) as error:
        list(runner.lab.run(request))
    assert rec.call(runner, "run", request, math.inf) == [("error", {"message": str(error.value)})]
    ticks = iter([0, 1])
    monkeypatch.setattr(rec, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(rec.TimeLimit):
        rec.call(runner, "run", dict(request, prompt="Tea?"), 1)
    assert not runner.busy.locked()
    assert not runner.lab.runs


def test_single_neuron_size(runner, monkeypatch):
    # Use an existing layer and neuron in the six-layer test model.
    monkeypatch.setattr(rec, "FRENCH", dict(layer=1, neuron=40))
    d = next(d for d in rec.catalog(runner, math.inf) if d["name"] == "French")
    neuron = runner.lab.neuron(rec.FRENCH)
    assert d["find"] == neuron
    assert d["recipe"]["blocks"] == [dict(layer=1, neurons=[40], kind="neurons", mode="add",
                                           amount=.6 * neuron["amount_at_1"])]
