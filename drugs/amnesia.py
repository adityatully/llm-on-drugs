"""Amnesia: turns down the heads that copy earlier text. Not on the page yet. Design: docs/new_drugs.md.

A head here is (layer, head), both 0-based. How the heads are found:
  text = first token, then n random tokens A, then the same A again.
  At A[i] in the second copy, a copying ("induction") head looks at the token AFTER the first A[i], because that comes next.
  copy score [L, H] = that attention weight, averaged over i and over several texts.
The control is the same drug with other heads: same layers, same number, similar output size, low copy score.
"""
import torch

from .engine import Row
from .mechanisms import FIRST, Drug


class Amnesia(Drug):
    """z[h] * (1 - a) for the chosen heads, z [H, D] = the input of o_proj. Everything else stays exactly as it was."""
    def __init__(self, heads, seed=0):
        super().__init__(seed)
        self.of = {}
        for l, h in heads: self.of.setdefault(int(l), []).append(int(h))

    def heads(self, c, z):
        if c.layer not in self.of:
            return None
        out = z.clone()
        out[self.of[c.layer]] = (z[self.of[c.layer]].float() * (1 - c.a)).to(z.dtype)
        return out


class CopyProbe(Drug):
    """Changes nothing. Adds up the attention from the second copy to the token after the first copy."""
    stateful = True

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.reset()

    def reset(self): self.total, self.count = {}, {}

    def attn(self, c, s, w, v):
        # The second copy sits at n+1 .. 2n. At 2n the text ends, so nothing comes next there.
        if self.n < c.t < 2 * self.n:
            self.total[c.layer] = self.total.get(c.layer, 0) + w[:, c.t - self.n + 1].float()
            self.count[c.layer] = self.count.get(c.layer, 0) + 1
        return None

    def score(self):  # [L, H]
        assert set(self.count.values()) == {self.n - 1}, "the probe did not see the whole second copy"
        return torch.stack([self.total[l] / self.count[l] for l in sorted(self.total)])


class LookProbe(Drug):
    """Changes nothing. Keeps every head's attention to the first `n` tokens (the prompt), for every token of the answer."""
    stateful = True

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.reset()

    def reset(self): self.seen = {}

    def attn(self, c, s, w, v):
        self.seen.setdefault(c.t - self.n, []).append(w[:, : self.n].float())
        return None

    def look(self, step, places):
        """Attention to `places` together, while answer token `step` is read (it chooses token step + 1). -> [L, H]"""
        return torch.stack(self.seen[step])[:, :, places].sum(-1)


def random_texts(seeds, n, lo, hi):
    """One text per seed: n different random tokens from lo..hi-1. -> [B, n]"""
    return torch.stack([torch.randperm(hi - lo, generator=torch.Generator().manual_seed(s))[:n] + lo for s in seeds])


@torch.inference_mode()
def read_twice(engine, first, texts, drugs):
    """Every drug (None = sober) reads every text twice. The first copy is read sober, the second one on the drug.
    -> [drugs, B]: how often the likeliest next token in the second copy is the right one."""
    B, n = texts.shape
    dev = engine.m.device
    make = [d if callable(d) else (lambda d=d: d) for d in drugs]
    rows = [Row(drug=m()) for m in make for _ in range(B)]
    both = torch.cat([texts, texts], 1).repeat(len(drugs), 1).to(dev)  # [R, 2n]
    engine.start(torch.tensor([first], device=dev), torch.tensor([FIRST]), rows, 2 * n)
    hits = torch.zeros(len(rows), device=dev)
    for i in range(2 * n - 1):
        scores, _ = engine.step(both[:, i], 1.0 if i >= n else 0.0)
        assert torch.isfinite(scores).all(), "NaN or infinity"
        if i >= n: hits += scores.argmax(-1) == both[:, i + 1]
    return (hits / (n - 1)).view(len(drugs), B).cpu(), rows


def copy_scores(engine, first, texts):
    """-> copy score per text [B, L, H], and the sober copying accuracy [B]."""
    acc, rows = read_twice(engine, first, texts, [lambda: CopyProbe(texts.shape[1])])
    return torch.stack([r.drug.score() for r in rows]).cpu(), acc[0]


@torch.inference_mode()
def head_sizes(model, texts):
    """Mean length of what each head adds to the stream, on ordinary answers. texts: list of (ids [n], answer start). -> [L, H]"""
    H, D, sizes, hooks = model.config.num_attention_heads, model.config.head_dim, {}, []
    for l, layer in enumerate(model.model.layers):
        O = layer.self_attn.o_proj.weight.float().view(-1, H, D)       # [d, H, D]
        gram = torch.einsum("dha,dhb->hab", O, O)                       # |O z|^2 = z' (O'O) z
        def hook(_, a, l=l, gram=gram):
            z = a[0][0, start:].float().view(-1, H, D)                  # [T, H, D]
            sizes.setdefault(l, []).append(torch.einsum("tha,hab,thb->th", z, gram, z).clamp_min(0).sqrt())
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        for ids, start in texts: model(ids.view(1, -1), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    return torch.stack([torch.cat(sizes[l]).mean(0) for l in range(len(sizes))]).cpu()


def top_heads(score, k):
    """The k heads with the highest score [L, H], best first."""
    H = score.shape[1]
    return [(i // H, i % H) for i in score.flatten().topk(k).indices.tolist()]


def control_heads(chosen, score, size, low=0.05, avoid=(), each=3.0, total=1.25):
    """For each chosen head, another head of the same layer with a score below `low` and the nearest output size.
    Loudest first, no head twice. None if there is no fair control: a layer has too few such heads, one head's size
    is off by more than `each` times, or all sizes together by more than `total` times."""
    used, out = set(chosen) | set(avoid), {}
    for l, h in sorted(chosen, key=lambda x: -float(size[x])):
        free = [i for i in range(score.shape[1]) if (l, i) not in used and score[l, i] < low]
        if not free:
            return None
        near = min(free, key=lambda i: abs(float(torch.log(size[l, i].clamp_min(1e-9) / size[l, h].clamp_min(1e-9)))))
        if not 1 / each <= float(size[l, near] / size[l, h].clamp_min(1e-9)) <= each:
            return None
        used.add((l, near))
        out[l, h] = (l, near)
    if not 1 / total <= sum(float(size[x]) for x in out.values()) / sum(float(size[x]) for x in chosen) <= total:
        return None
    return [out[x] for x in chosen]
