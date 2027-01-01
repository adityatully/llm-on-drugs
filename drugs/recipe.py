"""Validate untrusted recipe data before passing it to RecipeDrug."""
import torch

from .engine import reading_dose
from .mechanisms import USER, Drug, seeded


def check_recipe(recipe, n_layers, n_heads, n_neurons, limit=10):
    if type(recipe) is not dict or recipe.keys() != {"format", "name", "when", "blocks"}:
        raise ValueError("A recipe must contain exactly format, name, when and blocks.")
    if type(recipe["format"]) is not int or recipe["format"] != 1:
        raise ValueError("The recipe format must be the integer 1.")
    name = recipe["name"]
    if type(name) is not str or len(name) > 60 or not name.strip():
        raise ValueError("Give the recipe a nonblank name of at most 60 characters.")
    if recipe["when"] not in ("reading", "answering", "both"):
        raise ValueError("Choose reading, answering or both.")
    blocks = recipe["blocks"]
    if type(blocks) is not list or not 1 <= len(blocks) <= limit:
        raise ValueError(f"Give the recipe a list of 1 to {limit} blocks.")

    seen = set()
    for block in blocks:
        if type(block) is not dict or block.get("kind") not in ("neurons", "heads"):
            raise ValueError("Each block must select neurons or heads.")
        kind = block["kind"]
        keys = {"kind", "layer", kind, "amount"}
        if kind == "neurons":
            keys.add("mode")
        if block.keys() != keys:
            raise ValueError(f"A {kind} block must contain exactly {', '.join(sorted(keys))}.")
        layer = block["layer"]
        if type(layer) is not int or not 0 <= layer < n_layers:
            raise ValueError(f"Use an integer layer number from 0 to {n_layers - 1}.")
        size = n_neurons if kind == "neurons" else n_heads
        indices = block[kind]
        if type(indices) is not list or not indices:
            raise ValueError(f"Select a nonempty list of {kind}.")
        if kind == "neurons" and len(indices) > 64:
            raise ValueError("Select at most 64 neurons per block.")
        for index in indices:
            if type(index) is not int or not 0 <= index < size:
                raise ValueError(f"Select {kind} using integers from 0 to {size - 1}.")
            key = kind, layer, index
            if key in seen:
                raise ValueError("Select each neuron or head only once per layer.")
            seen.add(key)

        low, high = 0, 1
        if kind == "neurons":
            if block["mode"] not in ("add", "scale"):
                raise ValueError("Choose add or scale for a neuron block.")
            low, high = (-400, 400) if block["mode"] == "add" else (-10, 20)
        amount = block["amount"]
        if type(amount) not in (int, float) or not low <= amount <= high:
            raise ValueError(f"The amount must be a number from {low} to {high}.")
    return recipe


class RecipeDrug(Drug):
    """A checked recipe. Copy its selections so later edits cannot change a run."""
    def __init__(self, recipe):
        super().__init__()
        self.blocks = {}
        for block in recipe["blocks"]:
            kind, mode, amount = block["kind"], block.get("mode", "scale"), block["amount"]
            if amount == (0 if mode == "add" else 1):
                continue
            self.blocks.setdefault((kind, block["layer"]), []).append((block[kind].copy(), mode, amount))

    def _change(self, c, kind, values):
        blocks = self.blocks.get((kind, c.layer))
        if not blocks:
            return None
        out = values.clone()
        for indices, mode, amount in blocks:
            x = values[indices].float()
            y = x + c.a * amount if mode == "add" else x * (1 + c.a * (amount - 1))
            out[indices] = y.to(values.dtype)
        return out

    def heads(self, c, z):
        return self._change(c, "heads", z)

    def mlp(self, c, g, h, sober):
        changed = self._change(c, "neurons", h)
        return None if changed is None else ("neurons", changed)


def _norms(model, layer):
    """Length of every neuron's output vector in a layer, in fp32, as a list: one trip from the GPU."""
    return model.model.layers[layer].mlp.down_proj.weight.detach().float().norm(dim=0).tolist()


def push_amount(model, layer, neuron, length):
    norm = _norms(model, layer)[neuron]
    if norm == 0:
        raise ValueError("This neuron has no output direction.")
    return float(length) / norm


def _pool(used, size, generator):
    """Shuffle the available replacements outside the entire selection."""
    if size - len(used) < len(used):
        raise ValueError("There are too few other choices for this selection.")
    return [i for i in torch.randperm(size, generator=generator).tolist() if i not in used]


def other_neurons(recipe, model, seed):
    """The same recipe on random other neurons and heads of the same layers.
    add: every single push keeps its length (the sum of several can differ, because the directions differ).
    scale and heads: the amount is kept, NOT the length. A random neuron that hardly fires then does almost nothing. So this
    only asks "would any neuron react like this?". To compare with an equally strong push, use Row.twin_seed or placebo_of."""
    cfg = model.config
    check_recipe(recipe, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size)
    used, blocks, pushes, norms = {}, [], [], {}
    for block in recipe["blocks"]:
        kind, layer = block["kind"], block["layer"]
        used.setdefault((kind, layer), set()).update(block[kind])
        if block.get("mode") == "add":
            if layer not in norms: norms[layer] = _norms(model, layer)
            for old in block[kind]:
                single = {**block, "neurons": [old]}
                blocks.append(single)
                pushes.append((block["amount"] * norms[layer][old], single))
        else:
            blocks.append(block.copy())

    generator = seeded(seed)
    sizes = {"neurons": cfg.intermediate_size, "heads": cfg.num_attention_heads}
    pools = {key: _pool(indices, sizes[key[0]], generator) for key, indices in used.items()}
    # Longest pushes first so smaller ones cannot take their only eligible columns.
    for length, block in sorted(pushes, key=lambda p: abs(p[0]), reverse=True):
        layer = block["layer"]
        pool = pools["neurons", layer]
        for j, new in enumerate(pool):
            norm = norms[layer][new]
            if norm > 0 and abs(length / norm) <= 400:
                block.update(neurons=[pool.pop(j)], amount=float(length / norm))
                break
        else:
            raise ValueError("No other neuron can match this push within the amount limit.")
    for block in blocks:
        if block.get("mode") != "add":
            kind = block["kind"]
            block[kind] = [pools[kind, block["layer"]].pop() for _ in block[kind]]
    return {**recipe, "blocks": blocks}


def doses(recipe, kinds, max_new, level):
    if recipe["when"] != "answering" and USER not in kinds.tolist():
        raise ValueError("Ask a question first, because this drug acts while the model reads it.")
    read = None if recipe["when"] == "answering" else reading_dose(kinds, level)
    return read, [0.0 if recipe["when"] == "reading" else level] * max_new
