"""The drugs. Each one follows docs/drugs.md, section 3. All strengths are starting guesses.

Shapes for ONE row at ONE token, with n = tokens so far (current one included):
  s     [H, n]      attention scores before softmax (H = 32 heads)
  w     [H, n]      sober attention weights
  v     [H, n, D]   values (D = 128)
  g     [M]         gate_proj(x)  (M = 12288)
  h     [M]         the sober neurons, SiLU(g) * up_proj(x), exactly as the model computed them
  x     [d]         residual stream after a layer (d = 4096)

A drug may define:
  attn(c, s, w, v)       -> (z [H, D], weights [H, n]) or None
  heads(c, z)            -> z [H, D] with some heads changed, or None. Only asked if attn gave None
  mlp(c, g, h, sober)    -> (kind, tensor): ("neurons", [M]) goes through down_proj, ("out", [d]) is final. Or None
  resid(c, x)            -> push [d] added to x, or None
None means "not touched here". At dose 0 the engine never calls the drug.
"""
from dataclasses import dataclass

import torch

FIRST, TEMPLATE, USER, OWN = 0, 1, 2, 3  # token kinds


@dataclass
class Ctx:
    a: float             # dose at this token, 0 < a <= 1
    layer: int           # 0-based
    n_layers: int
    t: int               # absolute position of the current token
    kinds: torch.Tensor  # [n], kind of every token so far


def seeded(*key):
    """CPU generator that depends only on the key, so repeated runs get the same random numbers."""
    h = 1469598103934665603
    for k in key:
        h = ((h ^ (int(k) + 0x9E3779B9)) * 1099511628211) % (1 << 63)
    return torch.Generator().manual_seed(h)


def scaled_layer(l36, n_layers):
    """A layer number written for 36 layers, scaled to a model with n_layers (exact for 36)."""
    return round(l36 * n_layers / 36)


def attend(s, v):
    """Same number formats as transformers' eager attention: softmax in fp32, then the model's dtype."""
    w = torch.softmax(s, dim=-1, dtype=torch.float32).to(v.dtype)
    return (w[:, None] @ v)[:, 0], w


class Drug:
    strength = 1.0  # 100% on the page means dose = strength in the formulas. The engine multiplies the dose by it.
    stateful = False  # True: it remembers earlier tokens, so every row needs its own copy

    def __init__(self, seed=0):
        self.seed = seed

    def reset(self): pass  # called by the engine before every run
    def attn(self, c, s, w, v): return None
    def heads(self, c, z): return None
    def mlp(self, c, g, h, sober): return None
    def resid(self, c, x): return None


class Stimulant(Drug):
    """Higher gain: sharper attention, sharper and slightly stronger MLP neurons."""
    def __init__(self, seed=0, max_gain=4.0, b=0.5):
        super().__init__(seed)
        assert max_gain >= 1 and 0 <= b <= 0.5, "response gain 1 + b*a is capped at 1.5"
        self.max_gain, self.b = max_gain, b

    def attn(self, c, s, w, v):
        return attend(s.float() * self.max_gain ** c.a, v)

    def mlp(self, c, g, h, sober):
        # g*sigmoid(G*g)*u = h * sigmoid(G*g)/sigmoid(g). Starting from h keeps "no change" exact in bf16.
        g32, ls = g.float(), torch.nn.functional.logsigmoid
        ratio = torch.exp(ls(self.max_gain ** c.a * g32) - ls(g32))
        return "neurons", ((1 + self.b * c.a) * ratio * h.float()).to(h.dtype)


class Depressant(Drug):
    """More inhibition: weaker MLP neurons, faintest ones silenced.
    even=True is the control: shrink the whole output to the same length, choosing no neurons."""
    def __init__(self, theta, down_proj, seed=0, b=0.7, even=False):
        super().__init__(seed)
        assert 0 <= b < 1
        self.theta = [float(x) for x in theta]  # one threshold per layer
        self.down_proj, self.b, self.even = down_proj, b, even

    def mlp(self, c, g, h, sober):
        h = h.float()
        h = (1 - self.b * c.a) * torch.sign(h) * (h.abs() - c.a * self.theta[c.layer]).clamp_min(0)
        if not self.even:
            return "neurons", h.to(sober.dtype)
        # If the sober output is exactly 0 there is nothing to rescale, and the control stays 0.
        drugged = self.down_proj[c.layer](h.to(sober.dtype)).float()
        ratio = drugged.norm() / sober.float().norm().clamp_min(1e-9)
        return "out", (sober.float() * ratio).to(sober.dtype)


class Hallucinogen(Drug):
    """Associations spread wider. Controls: k=0 (only flatter), shuffle=True (cosines shuffled)."""
    def __init__(self, norm_weight, norm_eps, unembed, unembed_mean, seed=0, T=2.0, k=4.0, c=0.3,
                 top=50, shuffle=False, first=24, last=34):
        super().__init__(seed)
        assert T > 1 and k >= 0 and c > 0
        self.nw, self.eps, self.W, self.Wm = norm_weight, norm_eps, unembed, unembed_mean
        self.T, self.k, self.c, self.top, self.shuffle, self.first, self.last = T, k, c, top, shuffle, first, last

    def decode(self, x, rows):  # x [..., d], rows [K, d] -> [..., K]
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.nw.float() * x * r) @ rows.T

    def target(self, c, z, rows):  # z [K] sorted, best first -> p* [K]
        f = torch.softmax(torch.log_softmax(z, -1) / self.T, -1)
        cen = rows - self.Wm
        cos = torch.nn.functional.cosine_similarity(cen[1:], cen[:1], dim=-1)  # [K-1]
        if self.shuffle:
            cos = cos[torch.randperm(len(cos), generator=seeded(self.seed, 5, c.layer, c.t)).to(cos.device)]
        rest = torch.softmax(torch.log(f[1:].clamp_min(1e-30)) + self.k * cos, -1)
        return torch.cat([f[:1], (1 - f[0]) * rest])

    def resid(self, c, x):
        lo, hi = scaled_layer(self.first, c.n_layers), scaled_layer(self.last, c.n_layers)
        if not lo <= c.layer <= hi:
            return None
        x32 = x.float()
        r = torch.rsqrt(x32.pow(2).mean() + self.eps)
        full = self.W @ (self.nw.float() * x32 * r).to(self.W.dtype)  # [vocab], rounded in bf16
        idx = full.float().topk(min(4 * self.top, len(full))).indices   # so take 200, rescore in fp32, keep 50
        rows = self.W[idx].float()
        z, order = self.decode(x32, rows).topk(min(self.top, len(idx)))  # sorted, best first
        rows = rows[order]  # [K, d]
        p_star = self.target(c, z, rows)
        # Gradient of cross_entropy(p*, softmax(z)) with respect to x, through the final RMSNorm.
        gy = self.nw.float() * (rows.T @ (torch.softmax(z, -1) - p_star))  # [d]
        grad = r * gy - r ** 3 * x32 * (x32 @ gy) / len(x32)
        size = grad.norm()
        way = -grad / size.clamp_min(1e-20) * (size > 1e-8)  # 0 if there is no direction
        unit, limit = torch.linspace(0, 1, 65, device=x.device), self.c * x32.norm()
        lo, hi = torch.zeros_like(limit), limit
        for _ in range(3):  # coarse search, then twice inside the best interval (also next to 0)
            steps = lo + (hi - lo) * unit
            logp = torch.log_softmax(self.decode(x32 + steps[:, None] * way, rows), -1)  # [65, K]
            i = (-(p_star * logp).sum(-1)).argmin()
            best, lo, hi = steps[torch.stack([i, (i - 1).clamp_min(0), (i + 1).clamp_max(64)])].unbind()
        return c.a * best * way  # fp32, the engine rounds once when it adds this


class Dissociative(Drug):
    """Working memory gets weak and noisy: earlier tokens (not the first) get flatter, noisy scores."""
    def __init__(self, seed=0, flatten=2.0, c=1.0):
        super().__init__(seed)
        self.flatten, self.c = flatten, c

    def attn(self, c, s, w, v):
        s = s.float().clone()
        old = slice(1, c.t)
        if c.t <= 1:
            return None
        part = s[:, old]
        mean = part.mean(-1, keepdim=True)
        e = torch.randn(part.shape, generator=seeded(self.seed, 4, c.layer, c.t)).to(s.device)
        s[:, old] = mean + (part - mean) / self.flatten ** c.a + c.a * self.c * e
        return attend(s, v)


class Deliriant(Drug):
    """The outside world fades: lower scores for the visitor's words, a little for the model's own."""
    def __init__(self, seed=0, c=4.0, own=0.25):
        super().__init__(seed)
        self.c, self.own = c, own

    def attn(self, c, s, w, v):
        cut = torch.zeros(len(c.kinds), device=s.device)
        cut[c.kinds == USER] = c.a * self.c
        cut[c.kinds == OWN] = c.a * self.c * self.own
        cut[c.t] = 0  # the current token is not an "earlier" word
        return attend(s.float() - cut, v)


class Anaesthetic(Drug):
    """Parts stop talking: earlier tokens contribute less, and MLPs go silent in windows. Grows with depth.
    shuffle_plan=(position of new token 0, dose list) is the control: in every layer, the silence planned
    for this answer is moved to random other drugged tokens, so the total stays exactly the same."""
    def __init__(self, seed=0, full_depth=18, period=8, shuffle_plan=None):
        super().__init__(seed)
        self.full_depth, self.period, self.plan, self.moved = full_depth, period, shuffle_plan, {}

    def depth(self, c):
        return min(c.layer / max(scaled_layer(self.full_depth, c.n_layers), 1), 1.0)

    def cut(self, c):
        return c.a * self.depth(c)

    def silent(self, layer, t):
        phase = int(torch.randint(self.period, (1,), generator=seeded(self.seed, 6, layer)))
        return (t + phase) % self.period < self.period // 2

    def silence(self, c):
        """How much of the MLP output is removed at this token, 0 to 1."""
        if self.plan is None:
            return self.cut(c) if self.silent(c.layer, c.t) else 0.0
        if c.layer not in self.moved:
            start, dose = self.plan
            on = [i for i, a in enumerate(dose) if a > 0]
            amount = [dose[i] * self.strength if self.silent(c.layer, start + i) else 0.0 for i in on]
            order = torch.randperm(len(on), generator=seeded(self.seed, 7, c.layer)).tolist()
            self.moved[c.layer] = {start + i: amount[j] for i, j in zip(on, order)}
        return self.moved[c.layer][c.t] * self.depth(c)

    def attn(self, c, s, w, v):
        if self.cut(c) == 0:
            return None
        keep = torch.full((c.t + 1,), 1 - self.cut(c), device=w.device)
        keep[0] = keep[c.t] = 1
        w = (w.float() * keep).to(v.dtype)
        return (w[:, None] @ v)[:, 0], w

    def mlp(self, c, g, h, sober):
        off = self.silence(c)
        return None if off == 0 else ("out", sober * (1 - off))


class Euphoric(Drug):
    """Mood shifts to positive, along v = mean(positive) - mean(negative), at one middle layer.
    c0 is in units of `gap`, the distance between the positive and negative means."""
    def __init__(self, v, center, gap, band, seed=0, c0=0.5, c1=1.0, layer=18):
        super().__init__(seed)
        assert 0 <= c1 <= 1 and c0 >= 0
        self.v, self.center, self.gap, self.band = v.float(), center.float(), float(gap), float(band)
        self.c0, self.c1, self.layer = c0, c1, layer

    def size(self, c, x):
        q = float((x.float() - self.center) @ self.v)
        push = c.a * self.c0 * self.gap
        if q > self.band:
            push += c.a * self.c1 * q
        elif q < -self.band:
            push = min(push - c.a * self.c1 * q, -q)  # softened, never turned positive
        return push

    def resid(self, c, x):
        if c.layer != scaled_layer(self.layer, c.n_layers):
            return None
        return self.size(c, x) * self.v


class Placebo(Euphoric):
    """Same place and same length as the Euphoric's push, in one fixed random direction."""
    def resid(self, c, x):
        if c.layer != scaled_layer(self.layer, c.n_layers):
            return None
        r = torch.randn(len(x), generator=seeded(self.seed, 8)).to(x.device)
        return self.size(c, x) * r / r.norm()


DRUGS = ["stimulant", "depressant", "hallucinogen", "dissociative", "deliriant", "anaesthetic", "euphoric", "placebo"]


def make_drug(name, model, cal=None, seed=0, strength=1.0, **kw):
    """cal is the dict from drugs/calibrate.py. Needed by the depressant, euphoric and placebo."""
    assert 0 < strength <= 1, "the formulas are only defined for doses up to 1"
    drug = _make(name, model, cal, seed, **kw)
    drug.strength = strength
    return drug


def _make(name, model, cal, seed, **kw):
    if name == "stimulant": return Stimulant(seed, **kw)
    if name == "dissociative": return Dissociative(seed, **kw)
    if name == "deliriant": return Deliriant(seed, **kw)
    if name == "anaesthetic": return Anaesthetic(seed, **kw)
    if name == "depressant":
        return Depressant(cal["theta"], [l.mlp.down_proj for l in model.model.layers], seed, **kw)
    if name == "hallucinogen":
        W = model.lm_head.weight.detach()
        mean = sum(part.float().sum(0) for part in W.split(8192)) / len(W)  # in pieces, to save GPU memory
        return Hallucinogen(model.model.norm.weight.detach(), model.model.norm.variance_epsilon,
                            W, mean, seed, **kw)
    if name in ("euphoric", "placebo"):
        e = cal["euphoric"]
        cls = Euphoric if name == "euphoric" else Placebo
        return cls(e["v"], e["center"], e["gap"], e["band"], seed, layer=e["layer36"], **kw)
    raise ValueError(name)
