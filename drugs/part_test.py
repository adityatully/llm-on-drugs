"""Repair selected parts while reading a frozen answer, and measure one word."""
import torch

from .engine import Row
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


@torch.inference_mode()
def test_parts(engine, prompt_ids, kinds, drug, tokens, i, dose, tests, when="here", read_dose=None, batch=32, min_separation=0.5):
    """Row 0 is the sober shadow, row 1 the drug, and subsequent rows the repairs.
    Step i - 1 reads the last frozen input that can affect the choice at i.
    Return gaps, recovery fractions and top token ids as CPU tensors in test order.
    Every batch has the same shape, its own sober and drugged row, and one empty repair, whose `back` should be 0.
    `noise` is the largest |back| of those empty repairs: do not believe effects near it.
    min_separation: refuse words where sober and drugged scores are this close, because `back` divides by that distance.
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

    def prefix(rows):
        engine.start(prompt_ids, kinds, rows, i, read_dose)
        for t in range(i - 1):
            engine.step(frozen[t].expand(len(rows)), dose[t])

    if when == "here":
        prefix(base)
        keys, values, pos = engine.K, engine.V, engine.pos

    gaps, backs, tops, noise = [], [], [], 0.0
    drugged_word, sober_word = int(frozen[i]), None
    size = min(batch, max(1, len(tests)))
    for start in range(0, max(1, len(tests)), size):
        some = list(tests[start:start + size])
        n = len(some)
        rows = base + [_repair_row(drug, test) for test in some + [set()] * (size - n + 1)]
        if when == "always":
            prefix(rows)
        else:
            # index_select allocates independent writable caches, including the last slot.
            source = torch.ones(len(rows), device=keys.device, dtype=torch.long)
            source[0] = 0
            engine.K, engine.V = keys.index_select(1, source), values.index_select(1, source)
            engine.rows, engine.pos = rows, pos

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
        if int(top[0]) != sober_word or not sober < 0 < drugged or not drugged - sober >= min_separation:
            raise ValueError("The two words are too close here to measure what brings the sober one back.")
        back = (drugged - gap) / (drugged - sober)
        if not gaps: gap_sober, gap_drugged = sober, drugged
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
    sizes = {"layer": n_layers, "mlp": n_layers, "neuron": n_neurons, "part": n_heads}

    def draw(groups):
        control = []
        for group, used in groups.items():
            for index in _pool(used, sizes[group[0]], generator)[:len(used)]:
                control.append(("part", index, n_heads) if group == ("mlp",) else (*group, index))
        return control

    result = []
    for test in tests:
        groups = {}
        for item in sorted(test):
            kind, layer = item[:2]
            if kind == "layer":
                group, index = ("layer",), layer
            elif kind == "part" and item[2] == n_heads:
                group, index = ("mlp",), layer
            else:
                group, index = (kind, layer), item[2]
            groups.setdefault(group, set()).add(index)
        for _ in range(1000):
            control = draw(groups)
            if not any(_covers(a, b, n_heads) or _covers(b, a, n_heads)
                       for k, a in enumerate(control) for b in [*test, *control[:k]]):
                break
        else:
            raise ValueError("There is no fair random set for this selection.")
        result.append(set(control))
    return result
