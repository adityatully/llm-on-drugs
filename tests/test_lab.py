"""CPU references for the lab. Recompute each repair from the start of the prompt."""
import gc
import http.client
import json
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from types import SimpleNamespace

import pytest
import torch

import server
from conftest import tiny
from drugs import Engine, RecipeDrug, Row, compare_run, multi_run, reading_dose, token_kinds
from drugs import lab as api
from drugs.stream import Refused
from drugs.tiny import Bytes


class Tokens(Bytes):
    """Fit the byte prompt into conftest's vocabulary. Make every output legible."""
    def __len__(self):
        return 120

    def __call__(self, *a, **kw):
        result = super().__call__(*a, **kw)
        result["input_ids"] = [t % 120 for t in result["input_ids"]]
        return result

    def decode(self, ids, **kw):
        return "".join(f" {t}" for t in ids)


BLOCK = dict(kind="neurons", layer=1, neurons=[8], mode="add", amount=20)
RECIPE = dict(format=1, name="push", when="answering", blocks=[BLOCK])
ASK = dict(prompt="Tea?", drug=dict(kind="recipe", recipe=RECIPE), strength=0.8)
OURS = dict(prompt="Coffee?", drug=dict(kind="ours", name="stimulant"), strength=1)
N = 12


@pytest.fixture
def runner(model, cal, monkeypatch):
    monkeypatch.setattr(api, "MAX_NEW", N)
    s = server.Runner(model, Tokens(), cal, {})
    s.eos = set()
    s.enable_lab({l: torch.eye(48).half() for l in range(5)}, tiny=True)
    return s


@pytest.fixture
def lab(runner):
    return runner.lab


def run(lab, body=ASK):
    events = list(lab.run(body))
    assert events[0][0] == "start" and events[-1][0] == "done"
    return events[0][1]["run"], events[-1][1]


@pytest.mark.parametrize("when", ["answering", "reading", "both"])
def test_live_rows_and_surprise_after_same_words(lab, when):
    recipe = dict(RECIPE, when=when)
    body = dict(ASK, drug=dict(kind="recipe", recipe=recipe))
    ids, kinds = token_kinds(lab.tok, body["prompt"])
    read = reading_dose(kinds, 0.8) if when != "answering" else None
    ref = multi_run(Engine(lab.model), ids, kinds, [(RecipeDrug(recipe), (), ())],
                    [0 if when == "reading" else 0.8] * N, set(), read)[0]
    events = list(lab.run(body))
    start, done = events[0][1], events[-1][1]
    assert start == {"run": start["run"], "seed": 0, "strength": 0.8}
    assert done["finished"] == [False, False] and done["same"] == (ref["normal"] == ref["drugged"])
    for name in ("normal", "drugged"):
        got = [b for event, b in events if event == "token" and b["row"] == name]
        assert got == [dict(row=name, i=i, text=f" {t}") for i, t in enumerate(ref[name])]
    for i, (t, word) in enumerate(zip(ref["drugged"], done["words"], strict=True)):
        prefix = torch.cat([ids, torch.tensor(ref["drugged"][:i], dtype=torch.long)])
        with torch.inference_mode():
            logits = lab.model(prefix[None], use_cache=False).logits[0, -1]
        assert word["surprise"] == pytest.approx(-logits.log_softmax(0)[t].item(), abs=2e-5)
        assert word["testable"] == (i > 0 and t != logits.argmax().item())
        assert word["text"] == f" {t}" and word["i"] == i
    if when != "answering":
        r = lab.runs[start["run"]]
        assert r.read == read and r.dose == ([0] if when == "reading" else [0.8]) * N


@pytest.mark.parametrize("body", [ASK, OURS, dict(ASK, drug=dict(kind="recipe", recipe=dict(RECIPE, when="both")))])
def test_zero_strength(lab, body):
    _, done = run(lab, dict(body, strength=0))
    assert done["same"] and done["pick"] is None and not any(w["testable"] for w in done["words"])


def test_quality():
    ids = list(range(12)) + [1, 2, 3, 4]
    words = [dict(i=i, text="ah", surprise=i, testable=i > 0) for i in range(len(ids))]
    words[11]["text"] = "a!"
    words[10]["text"] = "7"
    assert api._quality(ids, words) == (False, 10)
    assert api._quality([1] * 16, words) == (True, None)
    assert api._quality([], []) == (True, None)
    words[1].update(text="first", surprise=8, testable=False)
    words[2].update(text="four", surprise=2.99)
    words[3].update(text="abc!", surprise=9)
    words[4].update(text=" word", surprise=3)
    assert api._quality(ids, words) == (False, 4)
    assert api._quality(ids[:6] + [1] * 10, words) == (True, 4)
    words[4]["text"] = "two"
    assert api._quality(ids, words) == (False, 10)
    words[10]["surprise"] = 2
    assert api._quality(ids, words) == (False, 3)


def test_lab_limit(model):
    from drugs import stream
    lab = api.Lab(Engine(model), Tokens(), set(), {}, None, None)
    key, done = run(lab)
    assert len(done["words"]) == len(lab.runs[key].dose) == 64
    assert done["finished"] == [False, False]
    assert stream.MAX_NEW == 100


class LastStep(Engine):
    """Hand repair only when the last token supplied to compare_run is read."""
    def step(self, tokens, a):
        if self.pos + 1 == self.K.shape[3]:
            self.rows[2].repair_parts = self.repair
        return super().step(tokens, a)


def replay(lab, tokens, repair=()):
    engine = LastStep(lab.model, lab.engine.typical)
    engine.repair = frozenset(repair)
    rows = [Row(), Row(drug=RecipeDrug(RECIPE), shadow=0), Row(drug=RecipeDrug(RECIPE), shadow=0)]
    data = compare_run(engine, *token_kinds(lab.tok, ASK["prompt"]), tokens, rows, [0.8] * len(tokens), keep_scores=True)
    return data["scores"][-1], data["change"][-1]


@pytest.fixture
def case(lab):
    key, done = run(lab)
    tokens = [int(w["text"]) for w in done["words"]]
    for i in range(2, N):
        scores, _ = replay(lab, tokens[:i])
        a, b = scores[:2].argmax(-1)
        gaps = scores[:, b] - scores[:, a]
        if gaps[1] - gaps[0] > 0.55:
            return dict(run=key, word=i), tokens[:i]
    pytest.fail("No separated word")


@pytest.fixture
def estimator(lab, monkeypatch):
    score = torch.arange(30).reshape(6, 5).float() / 30
    score[1, 4] = 2  # The recipe's own MLP must still be excluded.

    def estimate(engine, prompt_ids, kinds, drug, tokens, i, dose, read_dose=None, points=(0., .5, 1.), prefix=None):
        r = next(r for r in lab.runs.values() if r.tokens is tokens)
        assert engine is lab.engine and torch.equal(prompt_ids, r.ids) and torch.equal(kinds, r.kinds)
        assert r.drug is drug and r.dose == dose and r.read == read_dose
        assert prefix.pos == len(prompt_ids) + i - 1
        assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        return dict(score=score, sober_word=r.sober[i], drugged_word=tokens[i])

    module = SimpleNamespace(estimate=estimate, score=score)
    monkeypatch.setitem(sys.modules, "drugs.suspects", module)
    return module


def test_trace_and_links(lab, case, estimator):
    body, prefix = case
    trace = lab.trace(body)
    scores, changes = replay(lab, prefix)
    assert trace["own"] == [[1, 4]] and trace["word"] == len(prefix)
    assert trace["sober"] == f" {int(scores[0].argmax())}" and trace["drugged"] == f" {int(scores[1].argmax())}"
    assert trace["surprise"] == pytest.approx(-scores[0].log_softmax(0)[scores[1].argmax()].item(), abs=1e-5)
    parts = [(l, p) for l in range(6) for p in range(5) if (l, p) != (1, 4)]
    want = sorted(parts, key=lambda x: -estimator.score[x])[:10]
    assert [(s["layer"], s["part"]) for s in trace["suspects"]] == want
    assert [s["estimate"] for s in trace["suspects"]] == [float(estimator.score[x]) for x in want]
    assert [s["change"] for s in trace["suspects"]] == pytest.approx([float(changes[1][x]) for x in want], abs=1e-5)
    links = {}
    for src in [(1, 4)] + want:
        _, c = replay(lab, prefix, [src])
        for dst in want:
            if min(c[1][src], c[1][dst]) < 0.05 or (dst[0], dst[1] == 4) <= (src[0], src[1] == 4):
                continue
            share = 1 - float(c[2][dst] / c[1][dst])
            if share >= 0.1:
                links[src, dst] = share
    got = {(tuple(x["from"]), tuple(x["to"])): x["share"] for x in trace["links"]}
    assert links and got == pytest.approx(links, abs=1e-5)


@pytest.mark.parametrize("endpoint", ["trace", "inside"])
@pytest.mark.parametrize("row", [0, 1])
def test_replay_checks_both_winners(lab, case, estimator, monkeypatch, endpoint, row):
    body, _ = case
    step = lab.engine.step

    def drift(tokens, dose):
        scores, info = step(tokens, dose)
        return torch.stack([s.roll(1) if j == row else s for j, s in enumerate(scores)]), info

    monkeypatch.setattr(lab.engine, "step", drift)
    with pytest.raises(Refused):
        if endpoint == "trace":
            lab.trace(body)
        else:
            lab.inside(dict(body, layer=1))


@pytest.mark.parametrize("failure", ["sober_word", "drugged_word", "unmeasurable"])
def test_unreliable_estimate(lab, case, estimator, failure):
    body, _ = case
    estimate = estimator.estimate

    def fail(*args, **kwargs):
        if failure == "unmeasurable":
            raise ValueError("private")
        result = estimate(*args, **kwargs)
        result[failure] += 1
        return result

    estimator.estimate = fail
    with pytest.raises(Refused) as exc:
        lab.trace(body)
    assert "private" not in str(exc.value)


def test_link_floor_at_both_ends(lab, case, estimator, monkeypatch):
    body, _ = case
    step = lab.engine.step

    def controlled(tokens, dose):
        scores, info = step(tokens, dose)
        if len(tokens) > 2:
            rows = lab.engine.rows
            assert rows[-1].drug is rows[1].drug and not rows[-1].repaired and rows[-1].shadow == 1
            c = info["change"].zero_()  # Every repair looks perfect.
            for l in (4, 5):
                c[1, l, :4] = torch.tensor([.049, .25, .05, .25])
                c[-1, l, :4] = torch.tensor([0., .051, 0., .05])
        return scores, info

    monkeypatch.setattr(lab.engine, "step", controlled)
    links = lab.trace(body)["links"]
    assert {(tuple(x["from"]), tuple(x["to"])) for x in links} == {
        ((4, a), (5, b)) for a in (2, 3) for b in (2, 3)}


def test_frozen_prefix_text(lab, case, estimator, monkeypatch):
    body, prefix = case
    r = lab.runs[body["run"]]
    i = body["word"]
    # The drug repeats the leading byte. The sober word completes the character.
    mapping = {prefix[0]: ord("a"), prefix[-1]: 0xc3, r.sober[i]: 0xa9}

    def decode(ids, **kwargs):
        return bytes(mapping.get(t, 0x80) for t in ids).decode("utf8", "replace")

    monkeypatch.setattr(lab.tok, "decode", decode)
    key, done = run(lab)
    body = dict(run=key, word=i)
    result = lab.test(dict(body, parts=[[1, 4]]))
    trace = lab.trace(body)
    assert trace["drugged"] == result["drugged"] == done["words"][i]["text"] == ""
    assert trace["sober"] == result["sober"] == "é"
    scores, _ = replay(lab, prefix, [(1, 4)])
    winner = int(scores[2].argmax())
    assert result["writes"] == decode(prefix + [winner]).rstrip("\ufffd")[1:]


def test_test_and_scan(lab, case):
    body, prefix = case

    def ref(parts):
        scores, _ = replay(lab, prefix, parts)
        sober, drugged, writes = scores.argmax(-1).tolist()
        s, d, fixed = (scores[:, drugged] - scores[:, sober]).tolist()
        return (d - fixed) / (d - s), writes, writes == sober

    parts = [[3, 4], [2, 2]]
    result = lab.test(dict(body, parts=parts))
    back, writes, returned = ref(list(map(tuple, parts)))
    assert result["back"] == pytest.approx(back, abs=1e-5)
    assert result["writes"] == f" {writes}" and result["returned"] == returned
    assert len(result["random"]["back"]) == 20 and result["noise"] < 1e-5
    assert result["beats"] == sum(v < result["back"] for v in result["random"]["back"])
    events = list(lab.scan(body))
    assert events[0] == ("progress", {"done": 0, "of": 30})
    assert events[-2] == ("progress", {"done": 30, "of": 30})
    assert events[-1][0] == "done" and events[-1][1]["noise"] < 1e-5
    want = [ref([(l, p)])[0] for l in range(6) for p in range(5)]
    assert events[-1][1]["back"] == pytest.approx(want, abs=2e-5)


def test_controls():
    parts = [(2, 3), (2, 1), (2, 4), (5, 4)]
    draws = list(api._controls(parts, {(1, 4)}, 36, 4))
    assert draws == list(api._controls(parts[::-1], {(1, 4)}, 36, 4))
    heads = {("part", 2, 0), ("part", 2, 2)}
    assert len(draws) == 20
    assert all(heads < group and len(group) == 4 for group in draws)
    single = list(api._controls([(2, 4)], {(1, 4)}, 36, 4))
    assert set.union(*single) == {("part", j, 4) for j in (0, 3, 4, 5, 6, 7, 8, 9)}


def test_distinct_controls(lab, case):
    body, _ = case
    result = lab.test(dict(body, parts=[[0, 4]]))["random"]
    assert len(result["back"]) == 20 and result["distinct"] == 4
    result = lab.test(dict(body, parts=[[2, 0], [2, 2]]))["random"]
    assert len(result["back"]) == 20 and result["distinct"] == 1


@pytest.mark.parametrize("layer", [0, 1, 4, 5])
def test_inside_and_missing_lens(lab, case, layer):
    body, prefix = case
    mlp = lab.model.model.layers[layer].mlp
    captured = []
    hook = mlp.gate_proj.register_forward_pre_hook(lambda _, a: captured.append(a[0]))
    try:
        replay(lab, prefix)
    finally:
        hook.remove()
    with torch.inference_mode():
        h = captured[-1][:2]
        act = mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h)
        if layer == 1:
            act[1, 8] += 16
        delta = act[1] - act[0]
        score = delta.abs() * mlp.down_proj.weight.norm(dim=0) / lab.engine.typical[layer, 4]
        result = lab.inside(dict(body, layer=layer))
        changed = [k for k in score.topk(8).indices.tolist() if score[k] > 0]
        for k, item in zip(changed, result["neurons"], strict=True):
            assert item["neuron"] == k and item["change"] == pytest.approx(score[k].item(), abs=1e-5)
            assert item["up"] == bool(delta[k] > 0)
            x = mlp.down_proj.weight[:, k] * (1 if delta[k] > 0 else -1)
            ids = lab.model.lm_head(x).topk(8).indices.tolist()
            assert item["reads"] == [f" {t}" for t in ids]
    lab.lens = None
    result = lab.inside(dict(body, layer=layer))
    assert result["message"] == api.NO_LENS and all(n["reads"] == [] for n in result["neurons"])
    with pytest.raises(Refused, match=api.NO_LENS):
        lab.neuron(dict(layer=layer, neuron=8))
    with pytest.raises(Refused, match=api.NO_LENS):
        lab.find({"word": "ocean"})


def test_planted_neuron_and_readouts():
    model = tiny()
    tok = Tokens()
    lens = {l: torch.eye(48).half() for l in range(5)}
    lens[3] = lens[3].roll(7, 0)
    lab = api.Lab(Engine(model), tok, set(), {}, lens, [12.0] * 6)
    with torch.no_grad():
        W = model.lm_head.weight
        g = model.model.norm.weight
        g.copy_(torch.linspace(0.25, 2, 48))
        target = W[[ord("a"), ord("A")]].mean(0) - W.mean(0)
        planted = lens[3].float().T @ (target / g)
        model.model.layers[3].mlp.down_proj.weight[:, 9] = planted
        model.lm_head.weight = torch.nn.Parameter(torch.cat([W, 1000 * target[None]]))
        found = lab.find({"word": "a"})["neurons"]
        assert (found[0]["layer"], found[0]["neuron"]) == (3, 9)
        assert found[0]["score"] == pytest.approx(1.0)
        ref = []
        for l, layer in enumerate(model.model.layers):
            for k, col in enumerate(layer.mlp.down_proj.weight.T):
                direction = g * (lens[l].float() @ col if l < 5 else col)
                ref.append((float(torch.cosine_similarity(direction, target, dim=0)), l, k))
        for entry, (score, l, k) in zip(found, sorted(ref, reverse=True)[:10], strict=True):
            assert (entry["layer"], entry["neuron"]) == (l, k)
            assert entry["score"] == pytest.approx(score)
            assert entry["reads"] == lab.neuron(dict(layer=l, neuron=k))["up"]
        for l in (3, 5):
            info = lab.neuron(dict(layer=l, neuron=9))
            w = model.model.layers[l].mlp.down_proj.weight[:, 9]
            scores = W @ (target if l == 3 else g * w)
            assert info["up"] == [f" {t}" for t in scores.argsort(descending=True)[:8].tolist()]
            assert info["down"] == [f" {t}" for t in scores.argsort()[:8].tolist()]
            assert info["amount_at_1"] * w.norm().item() == pytest.approx(12)
        assert found[0]["amount_at_1"] == pytest.approx(12 / planted.norm().item())


def test_residual_before_final_norm(lab):
    prompts = json.loads(api.Path(api.__file__).with_name("calibration_texts.json").read_text())["normal_prompts"]
    seen = []
    hook = lab.model.model.norm.register_forward_pre_hook(lambda m, a: seen.append(a[0][0, 1:].norm(dim=1)))
    try:
        with torch.inference_mode():
            for p in prompts:
                lab.model(token_kinds(lab.tok, p)[0][None])
    finally:
        hook.remove()
    assert lab.residual_norm[-1] == pytest.approx(torch.cat(seen).mean().item())


def test_expiry_and_limit(lab, monkeypatch):
    monkeypatch.setattr(api, "MAX_NEW", 3)
    first, *_rest, last = [run(lab)[0] for _ in range(9)]
    assert len(lab.runs) == 8
    for key in ("unknown", first, last):
        if key == last:
            now = time.monotonic()
            monkeypatch.setattr(api, "time", type("Clock", (), {"monotonic": lambda: now + 901}))
        with pytest.raises(Refused) as exc:
            lab.trace(dict(run=key, word=1))
        assert str(exc.value) == api.EXPIRED


def test_bad_input(lab, case, monkeypatch):
    body, _ = case
    for bad in [None, {}, [], dict(ASK, extra=0), dict(ASK, prompt="x" * 201),
                dict(ASK, prompt="\ud800"), dict(ASK, drug={"kind": "ours", "name": []}),
                dict(ASK, drug={**OURS["drug"], "x": 0}), dict(ASK, drug={"kind": "recipe", "recipe": []}),
                dict(ASK, drug={"kind": "recipe", "recipe": dict(RECIPE, blocks=[dict(BLOCK, layer=True)])}),
                *(dict(ASK, strength=x) for x in [True, -1, 1.1, "x", float("nan"), float("inf"), 10**400])]:
        with pytest.raises(Refused):
            list(lab.run(bad))
    for x in [True, None, -1, 0, 1.0, float("nan"), 200]:
        with pytest.raises(Refused):
            lab.trace(dict(body, word=x))
    for parts in [None, [], [[1]], [[1, 2]] * 2, [[0, 0]] * 11, [[-1, 1]], [[0, True]], [[6, 1]], [[0, 5]]]:
        with pytest.raises(Refused):
            lab.test(dict(body, parts=parts))
    for x in [[], " ", "x" * 61, "ocean water", "\ud800", "<|im_start|>", True, "ocean"]:
        with pytest.raises(Refused):
            lab.find(dict(word=x))
    with pytest.raises(Refused):
        lab.neuron(dict(layer=0, neuron=False))
    with pytest.raises(Refused):
        lab.inside(dict(body, layer=0, extra=0))

    def fail(*a, **kw):
        raise ValueError("secret prompt")

    monkeypatch.setattr(api, "test_parts", fail)
    with pytest.raises(Refused) as exc:
        list(lab.scan(body))
    assert "secret" not in str(exc.value) and str(exc.value).count(".") == 1


class Wire:
    """Drive the actual HTTP parser and writer in memory, including broken writes."""
    def __init__(self, data=b"", disconnect=False):
        self.incoming, self.outgoing = BytesIO(data), BytesIO()
        self.disconnect = disconnect

    def settimeout(self, seconds):
        pass

    def makefile(self, *args):
        return self.incoming

    def sendall(self, data):
        if self.disconnect and data.startswith((b"event: token", b":")):
            raise BrokenPipeError
        self.outgoing.write(data)


@pytest.fixture
def http_call(runner):
    handler = server.make_handler(runner, 8000, "key1")

    def request(path, body=None, disconnect=False, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", 8000)
        conn.sock = Wire()
        conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                     {"Cookie": "key=key1", "Content-Type": "application/json", **headers})
        wire = Wire(conn.sock.outgoing.getvalue(), disconnect)
        handler(wire, ("127.0.0.1", 1234), None)
        response = http.client.HTTPResponse(Wire(wire.outgoing.getvalue()))
        response.begin()
        return response

    return request


def events(response):
    assert response.status == 200 and response.getheader("Content-Type").startswith("text/event-stream")
    return [(b.splitlines()[0][7:], json.loads(b.splitlines()[1][6:]))
            for b in response.read().decode().strip().split("\n\n") if not b.startswith(":")]


def test_disconnect_during_prefix(http_call, runner, case, monkeypatch):
    body, _ = case
    cancelled = Event()
    monkeypatch.setattr(api, "Event", lambda: cancelled)
    step = Engine.step
    calls = []

    def slow_step(engine, tokens, dose):
        calls.append(len(tokens))
        if len(calls) == 1:
            cancelled.wait(2)
        return step(engine, tokens, dose)

    monkeypatch.setattr(Engine, "step", slow_step)
    response = http_call("/lab/scan", body, disconnect=True)
    assert events(response) == [("progress", {"done": 0, "of": 30})]
    assert calls == [2] and cancelled.is_set() and not runner.busy.locked()


def test_one_replay_across_calls(runner, case, monkeypatch):
    body, _ = case
    lab = runner.lab
    starts = []
    start = Engine.start

    def count(engine, ids, kinds, rows, *args):
        starts.append(len(rows))
        return start(engine, ids, kinds, rows, *args)

    monkeypatch.setattr(Engine, "start", count)

    def call(name, **kwargs):
        event, result = list(runner.events(dict(body, **kwargs), route="/lab/" + name))[-1]
        assert event == "done"
        result.pop("seconds", None)
        return result

    def all_calls():
        return call("trace"), call("test", parts=[[1, 4]]), call("inside", layer=1), call("scan")

    expected = all_calls()
    assert all_calls() == expected
    assert starts == [2]
    # Exercise the uncached paths, including real gradients and independent link replay.
    lab.clear_prefix()
    monkeypatch.setattr(lab, "_prefix", lambda *args: None)
    assert all_calls() == expected
    assert starts == [2] * 6


def test_prefix_replaced_by_word_and_run_then_expires(lab, case):
    body, _ = case
    key, _ = run(lab)
    first = lab.runs[body["run"]]
    other = next(i for i in range(1, N) if i != body["word"] and first.sober[i] != first.tokens[i])

    def visit(request):
        lab.inside(dict(request, layer=1))
        return weakref.ref(lab._cached[2].keys)

    old = visit(dict(body, word=other))
    same_run = visit(body)
    assert old() is None
    last = visit(dict(body, run=key))
    assert same_run() is None
    first.created -= 901
    lab.expire()
    assert last() is not None
    lab.runs[key].created -= 901
    lab.expire()
    assert last() is None


def test_calls_release_caches_without_gc(runner, case, estimator, monkeypatch):
    body, _ = case
    key, _ = run(runner.lab, dict(ASK, strength=0.1))
    weak = dict(run=key, word=1)
    caches = []
    start = Engine.start
    step = Engine.step

    def track_prefix(engine, *args, **kwargs):
        scores = start(engine, *args, **kwargs)
        caches.extend([weakref.ref(engine.K), weakref.ref(engine.V)])
        return scores

    def track(engine, tokens, dose):
        caches.extend([weakref.ref(engine.K), weakref.ref(engine.V)])
        return step(engine, tokens, dose)

    monkeypatch.setattr(Engine, "start", track_prefix)
    monkeypatch.setattr(Engine, "step", track)
    monkeypatch.setattr(api, "BATCH", 2)
    enabled = gc.isenabled()
    gc.disable()
    try:
        for name, data, expected in [
            ("run", ASK, "done"), ("inside", dict(body, layer=1), "done"), ("trace", body, "done"),
            ("test", dict(body, parts=[[1, 4]]), "done"), ("test", dict(weak, parts=[[1, 4]]), "error"),
            ("inside", dict(body, layer=1), "done"), ("neuron", {}, "error"),
            ("scan", weak, "error"), ("scan", body, "done"), ("scan", body, "cancel"),
        ]:
            stream = runner.events(data, route="/lab/" + name)
            if expected == "cancel":
                next(stream)
                next(stream)
                stream.close()
            else:
                assert list(stream)[-1][0] == expected
            cached = runner.lab._cached
            if expected != "done" or name == "run":
                assert cached is None
            else:
                assert cached[0] is runner.lab.runs[body["run"]] and cached[1] == body["word"]
            live = {id(ref()) for ref in caches if ref() is not None}
            assert live == ({id(cached[2].keys), id(cached[2].values)} if cached else set())
    finally:
        if enabled:
            gc.enable()


def test_http_and_files(http_call, tmp_path, runner, monkeypatch):
    live = json.loads(http_call("/live").read())
    assert live == dict(live=True, lab=1, drugs=list(runner.drugs), tiny=True)
    if (server.ROOT / "web/tool/index.html").is_file():
        assert http_call("/tool/?key=key1", Cookie="").read() == (server.ROOT / "web/tool/index.html").read_bytes()
    assert http_call("/tool/french.json").read() == (server.ROOT / "web/lab/french.json").read_bytes()
    tool = tmp_path / "web/tool"
    tool.mkdir(parents=True)
    (tool / "index.html").write_text("test")
    (tool / "index.js").write_text("script")
    (tool / "a.py").write_text("secret")
    (tool / "link.js").symlink_to(tool / "a.py")
    monkeypatch.setattr(server, "ROOT", tmp_path)
    opened = http_call("/tool/?key=key1", Cookie="")
    assert "HttpOnly" in opened.getheader("Set-Cookie") and opened.read() == b"test"
    assert http_call("/tool/index.js?1").read() == b"script"
    for path in ("../index.html", "a.py", "%2e%2e/index.html", "link.js", "/index.js", "..\\index.js"):
        assert http_call("/tool/" + path).status == 404
    assert http_call("/tool/", Cookie="").status == 404
    for name in server.LAB:
        assert http_call(name, {}, Host="bad").status == 404
        assert http_call(name, {}, Cookie="").status == 404
        assert http_call(name, {}, **{"Content-Type": "text/plain"}).status == 415
    assert events(http_call("/lab/run", dict(ASK, strength=float("nan"))))[0][0] == "error"
    assert json.loads(http_call("/lab/trace", dict(run="secret", word=1)).read()) == dict(error=api.EXPIRED)
    assert http_call("/lab/_prefix", {}).status == 404


def test_http_two_visitors_and_all_calls(http_call, runner, estimator):
    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(lambda b: events(http_call("/lab/run", b)), [ASK, OURS]))
    assert all(ev[-1][0] == "done" for ev in runs)
    assert runs[0][0][1]["run"] != runs[1][0][1]["run"]
    body = dict(run=runs[0][0][1]["run"], word=2)
    for name, data, field in [("trace", body, "links"), ("test", dict(body, parts=[[2, 1]]), "back"),
                              ("inside", dict(body, layer=1), "neurons"), ("find", dict(word="a"), "neurons"),
                              ("neuron", dict(layer=3, neuron=4), "amount_at_1")]:
        assert field in json.loads(http_call("/lab/" + name, data).read())
    assert events(http_call("/lab/scan", body))[-1][0] == "done"
    assert not runner.busy.locked()
    http_call("/lab/run", ASK, disconnect=True)
    assert not runner.busy.locked() and len(runner.lab.runs) == 2


def test_leaving_and_shared_lock(runner, case, monkeypatch):
    body, _ = case
    monkeypatch.setattr(api, "BATCH", 2)
    for route, data in [("/lab/run", ASK), ("/lab/scan", body)]:
        active = runner.events(data, route=route)
        next(active)
        assert next(active)[0] in ("token", "progress")
        assert runner.busy.locked()
        assert list(runner.events({"prompt": "Hi"}, wait=0.01))[0][0] == "error"
        active.close()
        assert not runner.busy.locked()


def test_old_http_with_and_without_lab(http_call, runner):
    data = {"prompt": "Tea?", "drug": None, "paint": None}
    before = events(http_call("/run", data))
    assert before[-1][0] == "done"
    runner.lab = None
    runner.live = {"live": True}
    assert json.loads(http_call("/live").read()) == {"live": True}
    assert http_call("/lab/run", ASK).status == 404
    assert events(http_call("/run", data))[:-1] == before[:-1]
    for path in ("/", "/app.js", "/core.js", "/mind.js", "/style.css", "/replays/index.json"):
        assert http_call(path).status == 200
    assert http_call("/?key=key1", Cookie="").getheader("Set-Cookie")
    assert http_call("/run", data, Cookie="").status == 404
    assert http_call("/run", data, Host="bad").status == 404


def test_eos_only_stops_its_writer(lab):
    _, ref = run(lab)
    tokens = [int(w["text"]) for w in ref["words"]]
    normal = multi_run(Engine(lab.model), *token_kinds(lab.tok, ASK["prompt"]),
                       [(None, (), ())], [0] * N, set())[0]["normal"]
    end = next(t for t in tokens if t not in normal)
    lab.eos = {end}
    events = list(lab.run(ASK))
    assert events[-1][1]["finished"] == [False, True]
    assert events[-1][1]["words"] == ref["words"][:tokens.index(end)]
    assert sum(name == "token" and data["row"] == "normal" for name, data in events) == N
