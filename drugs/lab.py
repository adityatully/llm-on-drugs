"""The live lab. The caller serializes all use of the engine, including generators."""
import json
import random
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event

import torch

from .engine import Row, token_kinds
from .part_test import ReplayEngine, replay_prefix, test_parts
from .recipe import RecipeDrug, check_recipe, doses
from .stream import Pieces, Refused, check_request

EXPIRED = "This answer is no longer in memory. Please run it again."
NO_LENS = "The word clues are not loaded."
BATCH = 32
MAX_NEW = 64


@torch.inference_mode()
def residual_norms(model, tok):
    """Mean over prompt tokens except the first, before the final normalization."""
    prompts = json.loads(Path(__file__).with_name("calibration_texts.json").read_text())["normal_prompts"]
    layers = model.model.layers
    totals = torch.zeros(len(layers), device=model.device)
    count = 0

    def measure(i):
        def hook(module, args, output):
            x = output[0] if isinstance(output, tuple) else output
            totals[i] += x[0, 1:].float().norm(dim=-1).sum()
        return hook

    hooks = [layer.register_forward_hook(measure(i)) for i, layer in enumerate(layers)]
    try:
        for prompt in prompts:
            ids, _ = token_kinds(tok, prompt)
            model.model(ids[None].to(model.device), use_cache=False)
            count += len(ids) - 1
    finally:
        for hook in hooks:
            hook.remove()
    return (totals / count).tolist()


def _keys(body, *keys):
    if type(body) is not dict or body.keys() != set(keys):
        raise Refused("This request is not valid.")


def _index(i, size):
    if type(i) is not int or not 0 <= i < size:
        raise Refused("Please choose an existing word or model part.")
    return i


def _quality(tokens, words):
    seen, repeated, count = set(), set(), 0
    for j in range(len(tokens) - 3):
        gram = tuple(tokens[j:j + 4])
        if gram in seen:
            count += 1
            repeated.update(range(j, j + 4))
        seen.add(gram)
    broken = not any(w["text"].strip() for w in words) or count > 0.3 * max(0, len(tokens) - 3)
    best = None
    for w in words:
        if not w["testable"] or w["i"] in repeated:
            continue
        letters = sum(c.isalpha() for c in w["text"])
        digit = any(c.isdigit() for c in w["text"])
        if (letters >= 4 or digit) and w["surprise"] >= 3:
            return broken, w["i"]
        if (letters >= 2 or digit) and (best is None or w["surprise"] > best["surprise"]):
            best = w
    return broken, best["i"] if best else None


@dataclass
class Answer:
    created: float
    ids: torch.Tensor
    kinds: torch.Tensor
    drug: object
    own: set
    read: list | None
    dose: list
    tokens: list
    sober: list
    surprise: list
    change: list  # change[i] was measured while reading token i

    def check_words(self, i, sober, drugged):
        if sober != self.sober[i] or drugged != self.tokens[i]:
            raise Refused("The answer changed during the test, so please choose another word.")

    def piece(self, tok, i, token):
        pieces = Pieces(tok)
        for t in self.tokens[:i]:
            pieces.add(t)
        return pieces.add(token)


def _controls(parts, own, L, H):
    rng = random.Random(0)
    parts = sorted(parts)
    for _ in range(20):
        used = set(parts) | own
        control = set()
        for l, p in parts:
            if p == H:
                pool = [(j, H) for j in range(L) if (j, H) not in used]
                pool = sorted(pool, key=lambda x: abs(x[0] - l))[:8]
            else:
                pool = [(l, k) for k in range(H) if (l, k) not in used]
            if not pool:
                raise Refused("Try fewer parts so we can make a fair comparison.")
            other = rng.choice(pool)
            used.add(other)
            control.add(("part", *other))
        yield control


class _ScanEngine(ReplayEngine):
    """Observe test_parts batches and check for cancellation even during prompt replay."""
    def __init__(self, model, typical):
        super().__init__(model, typical)
        self.progress, self.cancelled = Queue(), Event()

    def step(self, tokens, dose):
        if self.cancelled.is_set():
            raise Refused("The scan stopped.")
        result = super().step(tokens, dose)
        if len(tokens) > 2:  # shadow + drug + repairs + empty control
            self.progress.put(len(tokens) - 3)
        return result


class Lab:
    def __init__(self, engine, tok, eos, drugs, lens, residual_norm):
        self.engine, self.tok, self.eos, self.drugs = engine, tok, eos, drugs
        self.model, self.device = engine.m, engine.m.device
        self.L, self.H, self.M = engine.L, engine.H, engine.cfg.intermediate_size
        self.lens, self.residual_norm = lens, residual_norm
        self.runs = {}
        self._cached = None
        self.parts = [(l, p) for l in range(self.L) for p in range(self.H + 1)]

    def clear_prefix(self):
        self._cached = None

    def _evict(self):
        oldest = self.runs.pop(next(iter(self.runs)))
        if self._cached and self._cached[0] is oldest:
            self.clear_prefix()

    def expire(self):
        cutoff = time.monotonic() - 900
        while self.runs and next(iter(self.runs.values())).created <= cutoff:
            self._evict()

    @contextmanager
    def _word(self, body, *more):
        try:
            yield self._check_word(body, *more)
        except BaseException:
            # Also release a cancelled scan's history after its worker has stopped.
            self.clear_prefix()
            raise

    def _check_word(self, body, *more):
        _keys(body, "run", "word", *more)
        key = body["run"]
        self.expire()
        if type(key) is not str or len(key) > 64 or key not in self.runs:
            raise Refused(EXPIRED)
        r = self.runs[key]
        i = _index(body["word"], len(r.tokens))
        if i == 0 or r.tokens[i] == r.sober[i]:
            raise Refused("Choose a word after the first where the normal model would write something else.")
        return r, i

    def _drug(self, spec, kinds, strength):
        if type(spec) is dict and spec.get("kind") == "ours":
            _keys(spec, "kind", "name")
            name = spec["name"]
            if type(name) is str and name in self.drugs:
                return self.drugs[name], set(), None, [strength] * MAX_NEW
        elif type(spec) is dict and spec.get("kind") == "recipe":
            _keys(spec, "kind", "recipe")
            try:
                recipe = check_recipe(spec["recipe"], self.L, self.H, self.M)
                recipe["name"].encode()
                read, dose = doses(recipe, kinds, MAX_NEW, strength)
            except ValueError:
                raise Refused("Please check the recipe and its amounts.") from None
            drug = RecipeDrug(recipe)
            own = {(l, self.H) for kind, l in drug.blocks if kind == "neurons"}
            return drug, own, read, dose
        raise Refused("Please choose a drug or a recipe.")

    @torch.inference_mode()
    def run(self, body):
        _keys(body, "prompt", "drug", "strength")
        strength = body["strength"]
        if type(strength) not in (int, float) or not 0 <= strength <= 1:
            raise Refused("Choose a strength between zero and one.")
        prompt, _, _ = check_request(self.tok, {"prompt": body["prompt"]})
        ids, kinds = token_kinds(self.tok, prompt)
        drug, own, read, dose = self._drug(body["drug"], kinds, strength)
        start, key = time.monotonic(), secrets.token_urlsafe(16)
        yield "start", {"run": key, "strength": strength, "seed": 0}
        rows = [Row(), Row(drug=drug, shadow=2), Row(reads=1)]
        scores = self.engine.start(ids.to(self.device), kinds, rows, MAX_NEW, read).expand(3, -1)
        pieces = [Pieces(self.tok), Pieces(self.tok)]
        finished, words, sober, changes = [False, False], [], [], []
        for i in range(MAX_NEW):
            active = scores[0:1] if finished[1] else scores[1:] if finished[0] else scores
            if not torch.isfinite(active).all():
                raise Refused("Please try a lower strength.")
            tokens = scores.argmax(-1)
            now = tokens.tolist()
            for j, row in enumerate(("normal", "drugged")):
                finished[j] = finished[j] or now[j] in self.eos
                if finished[j]:
                    continue
                text = pieces[j].add(now[j])
                if j == 1:
                    surprise = -scores[2].float().log_softmax(-1)[now[1]].item()
                    words.append(dict(i=i, text=text, surprise=surprise, testable=i > 0 and now[1] != now[2]))
                    sober.append(now[2])
                yield "token", dict(row=row, i=i, text=text)
            if all(finished) or i + 1 == MAX_NEW:
                break
            tokens[2] = tokens[1]
            scores, info = self.engine.step(tokens, dose[i])
            if not finished[1]:
                change = info["change"][1].cpu()
                if not torch.isfinite(change).all():
                    raise Refused("Please try a lower strength.")
                changes.append(change)
        tokens = pieces[1].ids
        broken, pick = _quality(tokens, words)
        self.expire()
        if len(self.runs) >= 8:
            self._evict()
        self.runs[key] = Answer(time.monotonic(), ids, kinds, drug, own, read, dose, tokens, sober,
                                [w["surprise"] for w in words], changes)
        yield "done", dict(seconds=time.monotonic() - start, same=pieces[0].ids == tokens,
                           broken=broken, words=words, pick=pick, finished=finished)

    def _prefix(self, r, i, engine=None):
        if self._cached and self._cached[0] is r and self._cached[1] == i:
            return self._cached[2]
        self.clear_prefix()
        if engine is None:
            engine = ReplayEngine(self.model)
        prefix = replay_prefix(engine, r.ids.to(self.device), r.kinds, r.drug, r.tokens, i, r.dose, r.read)
        self._cached = r, i, prefix
        return prefix

    def _resume(self, r, i, rows, prefix):
        if prefix is None:
            prefix = replay_prefix(self.engine, r.ids.to(self.device), r.kinds, r.drug, r.tokens, i, r.dose, r.read)
        prefix.resume(self.engine, rows)
        return torch.full((len(rows),), r.tokens[i - 1], device=self.device)

    def trace(self, body):
        with self._word(body) as (r, i):
            prefix = self._prefix(r, i)
            score = self._measure(self.engine, r, i, prefix=prefix)["score"].tolist()
            change = r.change[i - 1]
            suspects = sorted((x for x in self.parts if x not in r.own), key=lambda x: -score[x[0]][x[1]])[:10]
            links = self._links(r, i, suspects, prefix=prefix)
            return dict(word=i, drugged=r.piece(self.tok, i, r.tokens[i]), sober=r.piece(self.tok, i, r.sober[i]),
                        surprise=r.surprise[i], own=[list(x) for x in sorted(r.own)], links=links,
                        suspects=[dict(layer=l, part=p, estimate=score[l][p], change=float(change[l, p]))
                                  for l, p in suspects])

    @torch.inference_mode()
    def _links(self, r, i, suspects, prefix=None):
        sources = sorted(r.own) + suspects
        e = self.engine
        # Duplicate the drugged history, then repair only the step choosing i.
        rows = [Row(), Row(drug=r.drug, shadow=0)]
        rows.extend(Row(drug=r.drug, shadow=0, repair_parts=frozenset([x])) for x in sources)
        # Compare the empty repair directly to the drugged row, per part, in this batch.
        rows.append(Row(drug=r.drug, shadow=1))
        scores, info = e.step(self._resume(r, i, rows, prefix), r.dose[i - 1])
        r.check_words(i, *scores[:2].argmax(-1).tolist())
        measured = info["change"].cpu()
        real = (measured[1] >= 0.05) & (measured[1] >= 5 * measured[-1])
        links = []
        for j, src in enumerate(sources, 2):
            if not real[src]:
                continue
            for dst in suspects:
                later = dst[0] > src[0] or (dst[0] == src[0] and src[1] < self.H and dst[1] == self.H)
                if not later or not real[dst]:
                    continue
                before = float(measured[1][dst])
                share = 1 - float(measured[j][dst]) / before
                if share >= 0.1:
                    links.append({"from": list(src), "to": list(dst), "share": share})
        return links

    def _measure(self, engine, r, i, tests=None, prefix=None):
        args = engine, r.ids.to(self.device), r.kinds, r.drug, r.tokens, i, r.dose
        try:
            if tests is None:
                from .suspects import estimate
                result = estimate(*args, read_dose=r.read, prefix=prefix)
            else:
                result = test_parts(*args, tests, read_dose=r.read, batch=BATCH, prefix=prefix)
        except ValueError:
            pass  # Discard the traceback and its replay caches before raising a visitor-facing error.
        else:
            r.check_words(i, result["sober_word"], result["drugged_word"])
            return result
        raise Refused("Please choose another word because this one cannot be measured reliably.")

    def test(self, body):
        with self._word(body, "parts") as (r, i):
            return self._test(r, i, body["parts"])

    def _test(self, r, i, parts):
        if type(parts) is not list or not 1 <= len(parts) <= 10:
            raise Refused("Select one to ten parts.")
        chosen = []
        for x in parts:
            if type(x) is not list or len(x) != 2:
                raise Refused("Select a layer and a part.")
            pair = (_index(x[0], self.L), _index(x[1], self.H + 1))
            if pair in chosen:
                raise Refused("Select each part only once.")
            chosen.append(pair)
        start = time.monotonic()
        tests = [{("part", *x) for x in chosen}, *_controls(chosen, r.own, self.L, self.H)]
        t = self._measure(self.engine, r, i, tests, prefix=self._prefix(r, i))
        back, *others = t["back"].tolist()
        returned = t["top"] == t["sober_word"]
        distinct = len({frozenset(group) for group in tests[1:]})
        return dict(parts=parts, drugged=r.piece(self.tok, i, r.tokens[i]), sober=r.piece(self.tok, i, r.sober[i]),
                    writes=r.piece(self.tok, i, int(t["top"][0])), returned=bool(returned[0]), back=back,
                    random=dict(back=others, returned=int(returned[1:].sum()), distinct=distinct),
                    beats=sum(b < back for b in others),
                    noise=t["noise"], seconds=time.monotonic() - start)

    def scan(self, body):
        with self._word(body) as (r, i):
            yield from self._scan(r, i)

    def _scan(self, r, i):
        start = time.monotonic()
        tests = [{("part", l, p)} for l, p in self.parts]
        yield "progress", {"done": 0, "of": len(tests)}
        engine = _ScanEngine(self.model, self.engine.typical)

        def work():
            # A failed Future would retain the traceback, including the prefix and batch caches.
            try:
                return self._measure(engine, r, i, tests, prefix=self._prefix(r, i, engine))
            except Refused as exc:
                return str(exc)
            except Exception:
                return "The scan failed. Please try again."
            finally:
                engine.K = engine.V = engine.final = engine.kinds = None
                engine.rows = []

        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(work)
            job.add_done_callback(lambda _: engine.progress.put(None))
            try:
                done = 0
                while True:
                    try:
                        n = engine.progress.get(timeout=0.5)
                    except Empty:
                        yield None, None  # SSE comment checks the connection during prefix replay.
                        continue
                    if n is None:
                        break
                    done = min(done + n, len(tests))
                    if done < len(tests):
                        yield "progress", {"done": done, "of": len(tests)}
                t = job.result()
                if isinstance(t, str):
                    raise Refused(t)
            finally:
                engine.cancelled.set()
        yield "progress", {"done": len(tests), "of": len(tests)}
        yield "done", dict(back=t["back"].tolist(), noise=t["noise"], seconds=time.monotonic() - start)

    def _weight(self, l):
        return self.model.model.layers[l].mlp.down_proj.weight

    def _project(self, l, columns):
        if l != self.L - 1:
            columns = self.lens[l].to(device=self.device, dtype=torch.float32) @ columns
        return self.model.model.norm.weight.float()[:, None] * columns

    def _reads(self, directions):
        """Unembed several directions together without a full fp32 vocabulary matrix."""
        W = self.model.lm_head.weight
        n = min(len(W), len(self.tok)) if hasattr(self.tok, "__len__") else len(W)
        scores = torch.cat([w.float() @ directions for w in W[:n].split(8192)])
        top = scores.topk(min(n, 8), dim=0).indices.T.tolist()
        return [[self.tok.decode([t]) for t in ids] for ids in top]

    def _amount(self, l, k):
        length = self._weight(l)[:, k].float().norm().item()
        if not length:
            raise Refused("This neuron has no output direction.")
        return float(self.residual_norm[l]) / length

    def inside(self, body):
        with self._word(body, "layer") as (r, i):
            return self._inside(r, i, _index(body["layer"], self.L), prefix=self._prefix(r, i))

    @torch.inference_mode()
    def _inside(self, r, i, l, prefix=None):
        tokens = self._resume(r, i, [Row(), Row(drug=r.drug, shadow=0)], prefix)
        inputs = []
        down = self.model.model.layers[l].mlp.down_proj
        hook = down.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        try:
            scores, _ = self.engine.step(tokens, r.dose[i - 1])
        finally:
            hook.remove()
        r.check_words(i, *scores.argmax(-1).tolist())
        # First call is batched. A neuron drug projects its edited vector separately.
        sober, drugged = inputs[0]
        if len(inputs) > 1:
            drugged = inputs[-1]
        diff = drugged.float() - sober.float()
        typical = self.engine.typical
        scale = 1.0 if typical is None else typical[l, self.H].float().clamp_min(1e-6)
        change = diff.abs() * down.weight.float().norm(dim=0) / scale
        values, indices = change.topk(min(8, self.M))
        moved = values > 0
        values, indices = values[moved], indices[moved]
        up = diff[indices] > 0
        result = {"layer": l}
        if self.lens is None:
            result["message"] = NO_LENS
            reads = [[] for _ in indices]
        elif not len(indices):
            reads = []
        else:
            directions = self._project(l, down.weight[:, indices].float())
            reads = self._reads(directions * torch.where(up, 1, -1))
        result["neurons"] = [dict(neuron=k, change=v, up=u, reads=w)
                             for k, v, u, w in zip(indices.tolist(), values.tolist(), up.tolist(), reads)]
        return result

    @torch.inference_mode()
    def neuron(self, body):
        _keys(body, "layer", "neuron")
        l, k = _index(body["layer"], self.L), _index(body["neuron"], self.M)
        if self.lens is None:
            raise Refused(NO_LENS)
        x = self._project(l, self._weight(l)[:, k:k + 1].float())
        up, down = self._reads(torch.cat([x, -x], dim=1))
        return dict(layer=l, neuron=k, up=up, down=down, amount_at_1=self._amount(l, k))

    @torch.inference_mode()
    def find(self, body):
        _keys(body, "word")
        word = body["word"]
        if type(word) is not str or not 1 <= len(word) <= 60 or len(word.split()) != 1:
            raise Refused("Enter one short word.")
        word = word.strip()
        try:
            word.encode()
        except UnicodeError:
            raise Refused("Please check the spelling of the word.") from None
        if any(t in word for t in self.tok.get_added_vocab()):
            raise Refused("Choose a word without model control codes.")
        if self.lens is None:
            raise Refused(NO_LENS)
        variants = (word, " " + word, word.capitalize(), " " + word.capitalize())
        ids = sorted({v[0] for t in variants if len(v := self.tok(t, add_special_tokens=False)["input_ids"]) == 1})
        if not ids:
            raise Refused("Try a shorter word that the model reads in one piece.")
        W = self.model.lm_head.weight[:len(self.tok)]
        mean = sum(w.float().sum(0) for w in W.split(8192)) / len(W)
        u = (W[ids].float() - mean).mean(0)
        best = []
        layers = range(8, min(27, self.L)) if self.L > 8 else range(self.L)
        for l in layers:
            x = self._project(l, self._weight(l).float())
            cos = (u @ x) / (u.norm() * x.norm(dim=0)).clamp_min(1e-9)
            values, indices = cos.topk(min(10, self.M))
            best.extend((v, l, k, direction) for v, k, direction in
                        zip(values.tolist(), indices.tolist(), x[:, indices].T))
            del x
        neurons = sorted(best, reverse=True)[:10]
        reads = self._reads(torch.stack([x for _, _, _, x in neurons], dim=1))
        return dict(word=word, neurons=[dict(layer=l, neuron=k, score=v, reads=w, amount_at_1=self._amount(l, k))
                                        for (v, l, k, _), w in zip(neurons, reads)])
