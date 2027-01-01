"""Repair selected parts while reading a frozen answer, and measure one word."""
from dataclasses import dataclass

import torch

from .engine import Engine, Row
from .mechanisms import seeded
from .recipe import _pool


def _check(tests, cfg):
    """A negative or too large number would silently test something else."""
    top = {"layer": None, "part": cfg.num_attention_heads, "neuron": cfg.intermediate_size - 1}
    for test in tests:
        for item in test:
            ok = type(item) is tuple and len(item) > 1 and item[0] in top and all(type(x) is int and x >= 0 for x in item[1:])
            ok = ok and item[1] < cfg.num_hidden_layers and len(item) == (2 if item[0] == "layer" else 3)
            if not (ok and (item[0] == "layer" or item[2] <= top[item[0]])):
                raise ValueError("Select an existing part, neuron or layer to repair.")


def _repair_row(drug, test):
    return Row(drug=drug, shadow=0, repair_parts=frozenset(x[1:] for x in test if x[0] == "part"),
               repair_neurons=frozenset(x[1:] for x in test if x[0] == "neuron"),
               repair_layers=frozenset(x[1] for x in test if x[0] == "layer"))


class ReplayEngine(Engine):
    """Frozen replay needs activations and scores only. Skip unused per-layer statistics."""
    def _measure(self, *args):
        pass

    def _mass(self, *args):
        return 0


@dataclass(frozen=True)
class Prefix:
    """Two rows just before reading token i-1. Only resume writes to a working copy."""
    keys: torch.Tensor
    values: torch.Tensor
    pos: int
    kinds: torch.Tensor

    def resume(self, engine, rows):
        # All extra rows start with the drugged history. Even the last slot is private.
        if len(rows) == 2:
            engine.K, engine.V = self.keys.clone(), self.values.clone()
        else:
            source = torch.ones(len(rows), device=self.keys.device, dtype=torch.long)
            source[0] = 0
            engine.K = self.keys.index_select(1, source)
            engine.V = self.values.index_select(1, source)
        engine.rows, engine.pos, engine.kinds = rows, self.pos, self.kinds.clone()


def _replay(engine, prompt_ids, kinds, rows, frozen, i, dose, read_dose):
    engine.start(prompt_ids, kinds, rows, i, read_dose)
    for t in range(i - 1):
        engine.step(frozen[t].expand(len(rows)), dose[t])


@torch.inference_mode()
def replay_prefix(engine, prompt_ids, kinds, drug, tokens, i, dose, read_dose=None):
    """Transfer the two-row history from the engine to a reusable prefix."""
    frozen = torch.as_tensor(tokens, device=prompt_ids.device, dtype=torch.long)
    _replay(engine, prompt_ids, kinds, [Row(), Row(drug=drug, shadow=0)], frozen, i, dose, read_dose)
    prefix = Prefix(engine.K, engine.V, engine.pos, engine.kinds)
    engine.K = engine.V = None
    return prefix


@torch.inference_mode()
def test_parts(engine, prompt_ids, kinds, drug, tokens, i, dose, tests, when="here", read_dose=None,
               batch=32, min_separation=0.5, prefix=None):
    """Row 0 is the sober shadow, row 1 the drug, and subsequent rows the repairs.
    Step i - 1 reads the last frozen input that can affect the choice at i.
    Return gaps, recovery fractions and top token ids as CPU tensors in test order.
    Every batch has the same shape, its own sober and drugged row, and one empty repair, whose `back` should be 0.
    `noise` is the largest |back| of those empty repairs: do not believe effects near it.
    min_separation: refuse words where sober and drugged scores are this close, because `back` divides by that distance.
    prefix: replay_prefix for this same run and word. "always" must replay each repaired history.
    """
    if not 1 <= i < len(tokens) or i > len(dose):
        raise ValueError("Choose a word after the first one within the recorded answer and doses.")
    if drug.stateful:
        raise ValueError("A drug with a memory cannot be shared across repair tests.")
    if when not in ("here", "always"):
        raise ValueError("Choose here or always for the repair timing.")
    if batch < 1:
        raise ValueError("The batch size must be positive.")

    _check(tests, engine.cfg)
    frozen = torch.as_tensor(tokens, device=prompt_ids.device, dtype=torch.long)
    base = [Row(), Row(drug=drug, shadow=0)]

    if when == "here" and prefix is None:
        prefix = replay_prefix(engine, prompt_ids, kinds, drug, frozen, i, dose, read_dose)

    gaps, backs, tops, noise = [], [], [], 0.0
    drugged_word, sober_word = int(tokens[i]), None
    size = min(batch, max(1, len(tests)))
    for start in range(0, max(1, len(tests)), size):
        some = list(tests[start:start + size])
        n = len(some)
        rows = base + [_repair_row(drug, test) for test in some + [set()] * (size - n + 1)]
        if when == "always":
            _replay(engine, prompt_ids, kinds, rows, frozen, i, dose, read_dose)
        else:
            prefix.resume(engine, rows)

        scores, _ = engine.step(frozen[i - 1].expand(len(rows)), dose[i - 1])
        top = scores.argmax(-1)
        if sober_word is None: sober_word = int(top[0])
        if int(top[1]) != drugged_word:
            raise ValueError("The drug did not choose the recorded word at this step.")
        if sober_word == drugged_word:
            raise ValueError("The sober and drugged models chose the same word.")
        # In bf16, scores around 20 come in steps of 0.125. One neuron can do less than that, so read the gap in fp32.
        W = engine.m.lm_head.weight
        gap = engine.final.float() @ (W[drugged_word].float() - W[sober_word].float())
        sober, drugged = gap[:2].tolist()
        if not torch.isfinite(gap).all():
            raise ValueError("The drug is too strong here: the scores are no longer numbers.")
        if int(top[0]) != sober_word or not sober < 0 < drugged or not drugged - sober >= min_separation:
            raise ValueError("The two words are too close here to measure what brings the sober one back.")
        back = (drugged - gap) / (drugged - sober)
        if not gaps: gap_sober, gap_drugged = sober, drugged
        if max(abs(sober - gap_sober), abs(drugged - gap_drugged)) > 0.05 * (gap_drugged - gap_sober):
            raise ValueError("The same run gave different scores twice, so the results cannot be compared.")
        noise = max(noise, back[-1].abs().item())
        gaps.append(gap[2:2 + n].cpu())
        backs.append(back[2:2 + n].cpu())
        tops.append(top[2:2 + n].cpu())

    return dict(sober_word=sober_word, drugged_word=drugged_word, gap_sober=gap_sober, gap_drugged=gap_drugged,
                gap=torch.cat(gaps), back=torch.cat(backs), top=torch.cat(tops), noise=noise)


test_parts.__test__ = False  # also safe to import by name in pytest modules


def _covers(a, b, n_heads):
    """Does repairing a already repair b? A layer holds its parts and neurons, an MLP holds its neurons."""
    if a[1] != b[1] or a == b: return a == b
    return a[0] == "layer" or (a == ("part", a[1], n_heads) and b[0] == "neuron")


def random_like(tests, n_layers, n_heads, n_neurons, seed):
    """Sample without replacement within each layer for heads and neurons, across layers otherwise.
    Nothing in a random set may contain another member, or a member of the original set."""
    generator = seeded(seed)
    result = []
    for test in tests:
        if any(a != b and _covers(a, b, n_heads) for a in test for b in test):
            raise ValueError("A part is selected twice: once alone and once inside a larger part.")
        layers = {x[1] for x in test if x[0] == "layer"}
        mlps = {x[1] for x in test if x[0] == "part" and x[2] == n_heads}
        small = {}  # heads and neurons stay in their layers
        for x in sorted(test):
            if x[0] == "neuron" or (x[0] == "part" and x[2] < n_heads): small.setdefault(x[:2], set()).add(x[2])

        def pick(number, taken):
            free = [l for l in torch.randperm(n_layers, generator=generator).tolist() if l not in taken]
            if len(free) < number: raise ValueError("There is no fair random set for this selection.")
            return set(free[:number])
        # Whole layers first: every layer that is free for them is also free for an MLP, so this order never blocks itself.
        new_layers = pick(len(layers), {x[1] for x in test})
        new_mlps = pick(len(mlps), layers | mlps | new_layers | {l for kind, l in small if kind == "neuron"})
        control = {("layer", l) for l in new_layers} | {("part", l, n_heads) for l in new_mlps}
        for (kind, l), used in small.items():
            pool = _pool(used, n_neurons if kind == "neuron" else n_heads, generator)
            control |= {(kind, l, k) for k in pool[:len(used)]}
        result.append(control)
    return result
