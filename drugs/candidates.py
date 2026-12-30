"""Three candidate drugs, from the idea round of 2026-12-30. Not on the page yet. Designs: docs/candidates.md.

They follow the interface in mechanisms.py, and none of them touches attention.
  Dissolver  psychedelic, ego dissolution: removes the difference between "me" and "you"
  Echo       dopamine, aberrant salience: neurons that fire unusually strongly keep echoing
  Synesthete psychedelic, mixed senses: what is about one sense is moved to another
"""
import json
from pathlib import Path

import torch

from .calibrate import as_answer
from .mechanisms import Drug, scaled_layer

SENSES = ("sight", "sound", "touch", "smell", "taste")
# Seen sounds are the best known drug-induced mixture. Sight itself has to go somewhere, so it goes to sound.
SWAP = {"sight": "sound", "sound": "sight", "touch": "sight", "smell": "sight", "taste": "sight"}


class Dissolver(Drug):
    """x' = x - a*c*(x.v - mid)*v in every layer of the band. v [n, d] unit, mid [n]: one per layer.
    v points from "about the reader" to "about the writer". a*c = 1 puts every token exactly halfway."""
    def __init__(self, v, mid, layers, seed=0, c=1.0):
        super().__init__(seed)
        assert 0 <= c <= 1, "above 1 it would swap me and you, not dissolve them"
        self.v, self.mid, self.c = v.float(), mid.float(), c
        self.row = {l: i for i, l in enumerate(layers)}

    def resid(self, c, x):
        i = self.row.get(c.layer)
        return None if i is None else -c.a * self.c * (x.float() @ self.v[i] - self.mid[i]) * self.v[i]


class Echo(Drug):
    """h' = h + a*c*m, then m = keep*m + (1 - keep)*r. m [M] is a memory per layer, empty at the start.
    r = h where |h| > theta (the neuron's own sober 99th percentile), 0 elsewhere. r uses h before the echo is added.
    Sober tokens are not remembered, but the memory fades during them."""
    stateful = True

    def __init__(self, theta, layers, seed=0, c=2.0, keep=0.85):
        super().__init__(seed)
        assert c >= 0 and 0 <= keep < 1
        self.theta, self.c, self.keep = theta.float(), c, keep  # [n, M]
        self.row = {l: i for i, l in enumerate(layers)}
        self.reset()

    def reset(self):
        self.m, self.last = {}, {}

    def mlp(self, c, g, h, sober):
        i = self.row.get(c.layer)
        if i is None:
            return None
        h32, out = h.float(), None
        if c.layer in self.m:
            assert c.t > self.last[c.layer], "tokens must come in order, one row per Echo"
            m = self.m[c.layer] * self.keep ** (c.t - self.last[c.layer] - 1)  # sober tokens in between
            out = "neurons", (h32 + c.a * self.c * m).to(h.dtype)
        else:
            m = torch.zeros_like(h32)
        self.m[c.layer] = self.keep * m + (1 - self.keep) * h32 * (h32.abs() > self.theta[i])
        self.last[c.layer] = c.t
        return out


class Synesthete(Drug):
    """At one middle layer: find the strongest sense i in x, and move it to its partner j.
    push = a*c*q_i*(s_j - s_i), with q_i = (x - center).s_i. Nothing happens if q_i is within the neutral band."""
    def __init__(self, s, center, band, layer, seed=0, c=1.0):
        super().__init__(seed)
        assert c >= 0
        self.s, self.center, self.band, self.layer, self.c = s.float(), center.float(), float(band), layer, c
        self.partner = [SENSES.index(SWAP[name]) for name in SENSES]

    def resid(self, c, x):
        if c.layer != self.layer:
            return None
        q = self.s @ (x.float() - self.center)  # [5]
        i = int(q.argmax())
        if q[i] <= self.band:
            return None
        return c.a * self.c * q[i] * (self.s[self.partner[i]] - self.s[i])


# ---------------------------------------------------------------- calibration

@torch.inference_mode()
def residuals(model, ids, start, layers):
    """One sober pass. Residual stream after each of `layers`, tokens start..n-1: [T, n_layers, d]."""
    got, hooks = {}, []
    for l in layers:
        hooks.append(model.model.layers[l].register_forward_hook(
            lambda _, a, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, start:].float())))
    try:
        model(ids.view(1, -1), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    return torch.stack([got[l] for l in layers], 1)


@torch.inference_mode()
def neurons(model, ids, start, layers):
    """One sober pass. |h| of every MLP neuron in `layers`, tokens start..n-1: [T, n_layers, M]."""
    got, hooks = {}, []
    for l in layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
            lambda _, a, l=l: got.__setitem__(l, a[0][0, start:].float().abs())))
    try:
        model(ids.view(1, -1), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    return torch.stack([got[l] for l in layers], 1)


def band_layers(first36, last36, n_layers):
    return list(range(scaled_layer(first36, n_layers), scaled_layer(last36, n_layers) + 1))


def unit(x):
    n = x.norm(dim=-1, keepdim=True)
    assert torch.isfinite(n).all() and (n > 1e-6).all(), "two groups of texts look the same"
    return x / n


def calibrate_self(model, texts, first36=16, last36=23):
    """texts [item][form] = (writer (ids, start), reader (ids, start)). One mean vector per text."""
    layers = band_layers(first36, last36, model.config.num_hidden_layers)
    means = torch.stack([torch.stack([torch.stack([residuals(model, ids, start, layers).mean(0) for ids, start in pair])
                                      for pair in item]) for item in texts])        # [items, forms, 2, n, d]
    each = unit((means[:, :, 0] - means[:, :, 1]).mean(0))                          # [forms, n, d]
    v = unit(each.sum(0))                                                           # both forms count equally
    # Decoy: a direction found in the same way in the same texts, but between two random halves of the events.
    order = torch.randperm(len(means), generator=torch.Generator().manual_seed(0))
    half = len(means) // 2
    d = means[order[:half]].mean((0, 1, 2)) - means[order[half:2 * half]].mean((0, 1, 2))   # [n, d]
    decoy = unit(d - (d * v).sum(-1, keepdim=True) * v)
    middle = means.mean((0, 1, 2))
    return {"v": v, "mid": (middle * v).sum(-1), "decoy": decoy, "decoy_mid": (middle * decoy).sum(-1),
            "layers": layers, "form_cosine": (each[0] * each[1]).sum(-1)}


def calibrate_echo(model, normal, first36=12, last36=17, share=0.01):
    """theta [n, M]: each neuron is above its own theta on `share` of the ordinary answer tokens."""
    layers = band_layers(first36, last36, model.config.num_hidden_layers)
    k, top, seen = max(1, int(share * sum(len(ids) - start for ids, start in normal))), None, 0
    for ids, start in normal:  # keep only the k + 1 largest per neuron, to save memory
        h = neurons(model, ids, start, layers)
        seen += len(h)
        top = h if top is None else torch.cat([top, h])
        top = top.topk(min(k + 1, len(top)), dim=0).values
    assert seen > k, "not enough tokens for this percentile"
    return {"theta": top[k], "layers": layers, "tokens": seen}


def calibrate_senses(model, texts, layer36=18):
    """texts {sense or neutral: [(ids, start)]}. s [5, d]: each sense minus the mean of the five."""
    layer = scaled_layer(layer36, model.config.num_hidden_layers)
    get = lambda name: [residuals(model, ids, start, [layer])[:, 0] for ids, start in texts[name]]
    means = torch.stack([torch.stack([x.mean(0) for x in get(name)]).mean(0) for name in SENSES])  # [5, d]
    center = means.mean(0)
    s = unit(means - center)
    neutral = torch.cat([(x - center) @ s.T for x in get("neutral")])  # [tokens, 5]
    return {"s": s, "center": center, "band": max(float(neutral.max(-1).values.quantile(0.9)), 0.0), "layer": layer}


def load_candidate_texts(tok, device):
    """Returns two dicts, for building and for testing the directions, and the prompts for ordinary answers."""
    data = json.loads((Path(__file__).parent / "candidate_texts.json").read_text())
    enc = lambda topic, text: as_answer(tok, f"Write one sentence about {topic}.", text, device)
    so, se = data["self_other"], data["senses"]
    pairs = lambda items, forms: [[tuple(enc(i["topic"], f"{who} {i['did']}.") for who in form) for form in forms] for i in items]
    scenes = lambda items: {k: [enc(i["topic"], f"{i['start']} {i[k]}.") for i in items] for k in (*SENSES, "neutral")}
    a, b = len(so["items"]) - so["held_out"], len(se["items"]) - se["held_out"]
    return ({"self": pairs(so["items"][:a], so["build_forms"]), "senses": scenes(se["items"][:b])},
            {"self": pairs(so["items"][a:], so["held_out_forms"]), "senses": scenes(se["items"][b:])}, data["normal_prompts"])


def calibrate_candidates(model, build, normal):
    return {"self": calibrate_self(model, build["self"]), "echo": calibrate_echo(model, normal),
            "senses": calibrate_senses(model, build["senses"])}


def check_directions(model, cal, held_out):
    """Do the directions work on texts and words they were not built from?"""
    s, forms = cal["self"], []
    for f in range(len(held_out["self"][0])):
        d = torch.stack([((residuals(model, *item[f][0], s["layers"]).mean(0)
                           - residuals(model, *item[f][1], s["layers"]).mean(0)) * s["v"]).sum(-1) for item in held_out["self"]])
        forms.append((d > 0).float().mean(0).tolist())  # per layer: share of pairs in the right order
    e, right = cal["senses"], []
    for i, name in enumerate(SENSES):
        for ids, start in held_out["senses"][name]:
            right.append(int(((residuals(model, ids, start, [e["layer"]])[:, 0].mean(0) - e["center"]) @ e["s"].T).argmax()) == i)
    return {"writer_above_reader": dict(zip(("pronouns", "speaker_listener"), forms)),
            "form_cosine": s["form_cosine"].tolist(), "senses_right": sum(right), "senses_total": len(right)}


CANDIDATES = ["dissolver", "echo", "synesthete"]


def make_candidate(name, cal, seed=0, decoy=False, **kw):
    if name == "dissolver":
        e = cal["self"]
        v, mid = (e["decoy"], e["decoy_mid"]) if decoy else (e["v"], e["mid"])
        return Dissolver(v, mid, e["layers"], seed, **kw)
    assert not decoy, "only the dissolver has a decoy, the others are compared with their twin"
    if name == "echo": return Echo(cal["echo"]["theta"], cal["echo"]["layers"], seed, **kw)
    if name == "synesthete":
        e = cal["senses"]
        return Synesthete(e["s"], e["center"], e["band"], e["layer"], seed, **kw)
    raise ValueError(name)
