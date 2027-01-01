"""Runs Qwen3 one token at a time for several rows that share one prompt.

It uses the model's own weights, but computes each layer explicitly, so a drug cannot fail silently.
tests/ check that it gives the same scores as transformers.

A "part" is one head (index 0..H-1) or the MLP (index H). Layers are 0-based.
Timing: the prompt is read sober. Its last token gives new token 0, which is therefore always sober.
Step i reads new token i with dose[i], and its scores choose new token i+1.
Exception: with read_dose, the drug also acts while the prompt is read. Then new token 0 is chosen on the drug too.
"""
from dataclasses import dataclass, field

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from .mechanisms import FIRST, OWN, TEMPLATE, USER, Ctx, Drug, seeded


@dataclass
class Row:
    drug: Drug | None = None
    reads: int | None = None        # read the tokens of this row instead of its own (live runs)
    shadow: int | None = None       # sober row that this one is compared with and repaired from
    placebo_of: int | None = None   # add the matched placebo of that drugged row
    placebo_seed: int = 0
    placebo_fresh: bool = False     # True: a new random direction at every token
    twin_seed: int | None = None    # with drug: follow the drug's rule on this row's own state, but turn every push randomly
    scale: float = 1.0              # placebo or twin size, 1 = same length as the drug's change
    repair_parts: frozenset = field(default_factory=frozenset)   # {(layer, part)}
    repair_layers: frozenset = field(default_factory=frozenset)  # {layer}: also copies the residual stream
    repair_neurons: frozenset = field(default_factory=frozenset)  # {(layer, neuron)}

    @property
    def repaired(self):
        return bool(self.repair_parts or self.repair_layers or self.repair_neurons)


def matched_noise(delta, row, site, layer, t, cache):
    """delta [P, D], one line per part -> same length, other direction. site keeps random numbers separate."""
    P, D = delta.shape
    if row.placebo_fresh:
        r = torch.randn(P, D, generator=seeded(row.placebo_seed, 1, site, layer, t)).to(delta.device)
        out = r / r.norm(dim=-1, keepdim=True) * delta.norm(dim=-1, keepdim=True)
    else:  # one signed permutation per part, the same at every token
        key = (row.placebo_seed, site, layer)
        if key not in cache:
            g = seeded(row.placebo_seed, 2, site, layer)
            cache[key] = (torch.rand(P, D, generator=g).argsort(-1).to(delta.device),
                          (torch.randint(2, (P, D), generator=g) * 2 - 1).to(delta.device))
        perm, sign = cache[key]
        out = delta.gather(-1, perm) * sign
    return out * row.scale


class Engine:
    def __init__(self, model, typical_norm=None):
        self.m, self.cfg = model, model.config
        self.L, self.H, self.D = self.cfg.num_hidden_layers, self.cfg.num_attention_heads, self.cfg.head_dim
        self.typical = typical_norm  # [L, H+1] or None
        self.perms = {}

    @torch.inference_mode()
    def start(self, prompt_ids, kinds, rows, max_new, read_dose=None):
        """Read the prompt and give every row its own copy of the cache. Returns the scores after the last prompt token.
        Without read_dose: one sober reading for all rows, scores [vocab].
        read_dose: one dose per prompt token. The part before the visitor's words (or the first dose) is read sober, once.
        From there on, every row reads the prompt itself, token by token, and only drugged rows are changed.
        Scores [R, vocab]. All zeros gives the sober model on this same path, a control without other bf16 rounding."""
        n = prompt_ids.shape[-1]
        assert len(kinds) == n and kinds[0] == FIRST
        sober = n  # how many prompt tokens are read sober, once
        if read_dose is not None:
            assert len(read_dose) == n and all(0 <= a <= 1 for a in read_dose), "one dose from 0 to 1 per prompt token"
            sober = next(i for i, a in enumerate(read_dose) if a or kinds[i] == USER)
            assert sober > 0, "the first token must be read sober"
        for r in rows:  # a negative or too large number would silently repair something else
            for (l, k), top in [(x, self.H) for x in r.repair_parts] + [(x, self.cfg.intermediate_size - 1) for x in r.repair_neurons]:
                assert 0 <= l < self.L and 0 <= k <= top, "repair an existing part or neuron"
            assert all(0 <= l < self.L for l in r.repair_layers), "repair an existing layer"
        for i, r in enumerate(rows):
            if r.shadow is not None:
                s = rows[r.shadow]
                assert s.drug is None and s.placebo_of is None and not s.repaired
            assert not r.repaired or r.shadow is not None
            assert r.drug is None or r.placebo_of is None
            if r.placebo_of is not None:
                src = rows[r.placebo_of]  # a repaired drug row no longer carries the drug's full change
                assert src.drug is not None and not src.repaired
        memory = [id(r.drug) for r in rows if r.drug is not None and r.drug.stateful]
        assert len(set(memory)) == len(memory), "a drug with a memory cannot be shared by two rows"
        for r in rows:
            if r.drug is not None: r.drug.reset()
        prompt_ids = prompt_ids.view(-1)
        out = self.m(prompt_ids[None, :sober], use_cache=True, logits_to_keep=1)
        R, dev, dt = len(rows), prompt_ids.device, self.m.dtype
        G = self.cfg.num_key_value_heads
        self.K = torch.zeros(self.L, R, G, n + max_new, self.D, device=dev, dtype=dt)
        self.V = torch.zeros_like(self.K)
        for l, layer in enumerate(out.past_key_values.layers):
            self.K[l, :, :, :sober], self.V[l, :, :, :sober] = layer.keys, layer.values
        self.rows, self.pos = rows, sober
        if len(self.perms) > 1000: self.perms.clear()  # keeps placebo memory below about 50 MB
        self.kinds = torch.cat([kinds.to(dev), torch.full((max_new,), OWN, device=dev)])
        scores = out.logits[0, -1]
        for i in range(sober, n):
            scores, _ = self.step(prompt_ids[i].repeat(R), read_dose[i])
        return scores

    @torch.inference_mode()
    def step(self, tokens, a):
        """tokens [R], dose a. Returns scores [R, vocab] and a dict of measurements for this token."""
        rows, t, R = self.rows, self.pos, len(self.rows)
        dev = tokens.device
        change = torch.zeros(R, self.L, self.H + 1, device=dev)
        arrived, mass = torch.zeros_like(change), torch.zeros(R, self.L, 5, device=dev)
        injected = torch.zeros(R, self.L, self.H + 2, device=dev)
        kinds = self.kinds[: t + 1]
        x = self.m.model.embed_tokens(tokens)[:, None]  # [R, 1, d]
        rope = self.m.model.rotary_emb(x, torch.tensor([[t]], device=dev))
        for l, layer in enumerate(self.m.model.layers):
            ctx = Ctx(a, l, self.L, t, kinds)
            # ---- attention ----
            at = layer.self_attn
            h = layer.input_layernorm(x)
            q = at.q_norm(at.q_proj(h).view(R, 1, -1, self.D)).transpose(1, 2)
            k = at.k_norm(at.k_proj(h).view(R, 1, -1, self.D)).transpose(1, 2)
            v = at.v_proj(h).view(R, 1, -1, self.D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rope)
            self.K[l, :, :, t], self.V[l, :, :, t] = k[:, :, 0], v[:, :, 0]
            keys = repeat_kv(self.K[l, :, :, : t + 1], at.num_key_value_groups)    # [R, H, n, D]
            vals = repeat_kv(self.V[l, :, :, : t + 1], at.num_key_value_groups)
            s = (q @ keys.transpose(2, 3) * at.scaling)[:, :, 0]                   # [R, H, n]
            w = torch.softmax(s, dim=-1, dtype=torch.float32).to(s.dtype)
            z = (w[:, :, None] @ vals)[:, :, 0]                                    # [R, H, D]
            dz = self._apply(z, l, t, a, 0, ctx, lambda r: self._attn(r, ctx, s, w, vals, z))
            for r, row in enumerate(rows):
                heads = [p for ll, p in row.repair_parts if ll == l and p < self.H]
                if l in row.repair_layers: heads = list(range(self.H))
                if heads:
                    z[r, heads], w[r, heads] = z[row.shadow, heads], w[row.shadow, heads]
                    dz[r, heads] = 0
            self._measure(change, arrived, l, slice(0, self.H), z, dz)
            injected[:, l, : self.H] = dz.norm(dim=-1)
            mass[:, l] = self._mass(w, kinds, t)
            x = x + at.o_proj(z.reshape(R, 1, -1))
            # ---- MLP ----
            h = layer.post_attention_layernorm(x)[:, 0]
            g, u = layer.mlp.gate_proj(h), layer.mlp.up_proj(h)
            neurons = layer.mlp.act_fn(g) * u                                     # [R, M]
            m = layer.mlp.down_proj(neurons)                                      # [R, d]
            out = m[:, None].clone()                                              # [R, 1, d]
            fixed = {r: sorted(j for ll, j in row.repair_neurons if ll == l) for r, row in enumerate(rows)}
            fixed = {r: ids for r, ids in fixed.items() if ids and not ((l, self.H) in rows[r].repair_parts or l in rows[r].repair_layers)}
            # Neuron repairs go in BEFORE down_proj, in the same batch shape as above. So a repair that changes no value
            # changes no bit, and rounding cannot look like an effect.
            patched, pm = neurons, m
            if fixed:
                patched = neurons.clone()
                for r, ids in fixed.items(): patched[r, ids] = neurons[rows[r].shadow, ids]
                pm = layer.mlp.down_proj(patched)                                 # [R, d], repaired but without the drug
            done = set()  # rows whose drugged neurons were repaired inside _mlp
            dm = self._apply(out, l, t, a, 1, ctx, lambda r: self._mlp(r, ctx, g, neurons, m, layer, fixed, patched, pm, done))
            for r, row in enumerate(rows):
                if (l, self.H) in row.repair_parts or l in row.repair_layers:
                    out[r], dm[r] = out[row.shadow], 0
                elif r in fixed:
                    if r not in done:  # the drug added a push to the output (or nothing): keep the push, repair below it
                        out[r, 0] = out[r, 0].float() + (pm[r].float() - m[r].float()) if dm[r].any() else pm[r]
                    dm[r, 0] = out[r, 0].float() - pm[r].float()
            self._measure(change, arrived, l, slice(self.H, self.H + 1), out, dm)
            injected[:, l, self.H] = dm[:, 0].norm(dim=-1)
            x = x + out
            # ---- residual stream ----
            y = x.clone()
            dx = self._apply(y, l, t, a, 2, ctx, lambda r: self._resid(r, ctx, x))
            for r, row in enumerate(rows):
                if l in row.repair_layers:
                    y[r], dx[r] = y[row.shadow], 0
            injected[:, l, self.H + 1] = dx[:, 0].norm(dim=-1)
            x = y
        self.pos += 1
        self.final = self.m.model.norm(x)[:, 0]  # [R, d], what the scores are read from
        scores = self.m.lm_head(self.final)
        return scores, {"change": change, "arrived": arrived, "mass": mass, "injected": injected}

    def _apply(self, out, l, t, a, site, ctx, drugged):
        """Change `out` [R, P, D] in place for drugged and placebo rows.
        Returns what was really added after rounding to the model's dtype, in fp32."""
        delta = torch.zeros(out.shape, device=out.device)
        if a == 0:
            return delta
        acted = set()
        for r, row in enumerate(self.rows):
            if row.drug is not None:
                ctx.a = a * row.drug.strength
                new = drugged(r)
                if new is not None:
                    before = out[r].float().clone()  # clone: in fp32, .float() is a view
                    out[r] = new
                    delta[r] = out[r].float() - before
                    if row.twin_seed is not None:
                        turned = matched_noise(delta[r], Row(placebo_seed=row.twin_seed, scale=row.scale), site, l, t, self.perms)
                        out[r] = (before + turned).to(out.dtype)
                        delta[r] = out[r].float() - before
                    acted.add(r)
        for r, row in enumerate(self.rows):
            if row.placebo_of in acted:
                before = out[r].float().clone()
                out[r] = (before + matched_noise(delta[row.placebo_of], row, site, l, t, self.perms)).to(out.dtype)
                delta[r] = out[r].float() - before
        return delta

    def _attn(self, r, ctx, s, w, vals, z):
        res = self.rows[r].drug.attn(ctx, s[r], w[r], vals[r])
        if res is None:
            return self.rows[r].drug.heads(ctx, z[r])
        if self.rows[r].twin_seed is None: w[r] = res[1]  # keep the drugged weights for the attention-mass record
        return res[0]

    def _mlp(self, r, ctx, g, neurons, m, layer, fixed, patched, pm, done):
        res = self.rows[r].drug.mlp(ctx, g[r], neurons[r], m[r])
        if res is None:
            return None
        kind, val = res
        # A twin turns the drug's push, so it needs the push of the unrepaired neurons.
        if kind == "neurons" and r in fixed and self.rows[r].twin_seed is None:
            done.add(r)
            val = val.clone()
            val[fixed[r]] = patched[r, fixed[r]]
            if torch.equal(val, patched[r]):  # the repair undid everything the drug did here
                return pm[r][None]
        return (layer.mlp.down_proj(val) if kind == "neurons" else val)[None]

    def _resid(self, r, ctx, x):
        push = self.rows[r].drug.resid(ctx, x[r, 0])
        return None if push is None else (x[r, 0].float() + push)[None]

    def _measure(self, change, arrived, l, parts, out, delta):
        for r, row in enumerate(self.rows):
            if row.shadow is None:
                continue
            diff = out[r].float() - out[row.shadow].float()  # [P, D]
            typ = 1.0 if self.typical is None else self.typical[l, parts].clamp_min(1e-6)
            change[r, l, parts] = diff.norm(dim=-1) / typ
            arrived[r, l, parts] = (diff - delta[r]).norm(dim=-1) / typ

    def _mass(self, w, kinds, t):
        """Mean attention over heads, on: first, template, visitor, own earlier, current token. [R, 5]"""
        w, old = w.float().mean(1), torch.arange(t + 1, device=w.device) < t
        groups = [(kinds == k) & old for k in (FIRST, TEMPLATE, USER, OWN)] + [~old]
        return torch.stack([(w * g).sum(-1) for g in groups], -1)


def paint_to_dose(paint, n):
    """paint[i] = dose the visitor painted on word-piece i of the normal answer -> n doses, one per step.
    Step i reads piece i and chooses piece i + 1, so it takes paint[i + 1]. Piece 0 is always sober.
    Past the end of the paint the model is sober."""
    assert all(0 <= a <= 1 for a in paint), "a dose must be between 0 and 1"
    return [float(paint[i + 1]) if i + 1 < len(paint) else 0.0 for i in range(n)]


def token_kinds(tokenizer, message):
    """Chat-formatted prompt ids [n] and the kind of each token (first, template or visitor)."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    head = "<|im_start|>user\n"
    start = text.index(head) + len(head)
    assert text[start:start + len(message)] == message
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    kinds = [USER if b > start and a < start + len(message) else TEMPLATE for a, b in enc["offset_mapping"]]
    kinds[0] = FIRST
    return torch.tensor(enc["input_ids"]), torch.tensor(kinds)


def reading_dose(kinds, level):
    """The drug starts at the first word of the visitor's question and stays on to the end of the prompt. -> n doses"""
    first = kinds.tolist().index(USER)
    return [0.0] * first + [float(level)] * (len(kinds) - first)


def entropy_and_kl(scores, rows):
    logp = torch.log_softmax(scores.float(), -1)
    ent = -(logp.exp() * logp).sum(-1)
    kl = torch.zeros(len(rows), device=scores.device)
    for r, row in enumerate(rows):
        if row.shadow is not None:
            q = logp[row.shadow]
            kl[r] = (q.exp() * (q - logp[r])).sum()  # KL(normal || row)
    return ent, kl


def multi_run(engine, prompt_ids, kinds, drug_rows, dose, eos, read_dose=None):
    """Several drugs in one batch, all with the same dose list. Row 0 is normal. Each drug adds two rows:
    the drugged one, and its shadow (normal model, drugged words). Greedy. dose: one number per possible new token.
    drug_rows: list of (drug, repair_parts, repair_layers), and optionally a twin_seed. Returns one result per drug.
    read_dose: one dose per prompt token, see Engine.start. Shadow rows always read the prompt sober.
    kl_choice: how far the drugged scores that chose word i were from sober (kl: the scores after reading word i).
    push: length of everything the drug added at that token, over all places together.
    The end-of-answer token is neither in the words nor in the measurements. `finished` says if the model wrote it."""
    rows, D = [Row()], len(drug_rows)
    for i, (drug, parts, layers, *twin) in enumerate(drug_rows):
        rows += [Row(drug=drug, twin_seed=twin[0] if twin else None, shadow=2 * i + 2, repair_parts=frozenset(parts), repair_layers=frozenset(layers)),
                 Row(reads=2 * i + 1)]
    writers = [0] + [2 * i + 1 for i in range(D)]
    first = engine.start(prompt_ids, kinds, rows, len(dose), read_dose)
    first = first.expand(len(rows), -1)                 # [R, vocab], also when all rows shared one reading
    sober = torch.log_softmax(first.float(), -1)        # what each row expects next
    tokens = first.argmax(-1)
    for r in writers[1:]: tokens[r + 1] = tokens[r]     # a shadow reads the drugged words
    texts, done, recs = {r: [] for r in writers}, {r: False for r in writers}, {r: [] for r in writers[1:]}
    for a in dose:
        now = tokens.tolist()
        for r in writers:
            done[r] = done[r] or now[r] in eos
            if not done[r]:
                texts[r].append(now[r])
        active = [r for r in recs if not done[r]]  # drugged rows that wrote a word at this step
        if all(done.values()):
            break
        chosen = {r: (sober[r + 1].exp() * (sober[r + 1] - sober[r])).sum() for r in active}  # KL(shadow || drugged)
        scores, info = engine.step(tokens, a)
        if active:
            ent, kl = entropy_and_kl(scores, rows)
            for r in active:
                # surprise[i]: how unlikely the sober model (shadow row) found word i, after reading the words before it
                recs[r].append({"surprise": -sober[r + 1, now[r]], "dose": a, "change": info["change"][r], "arrived": info["arrived"][r],
                                "mass": info["mass"][r:r + 2], "entropy": ent[r:r + 2], "kl": kl[r], "kl_choice": chosen[r],
                                "push": info["injected"][r].norm()})
        sober = torch.log_softmax(scores.float(), -1)
        tokens = scores.argmax(-1)
        for r in recs:
            tokens[r + 1] = tokens[r]
    out, L, P = [], engine.L, engine.H + 1
    empty = {"dose": (0,), "change": (0, L, P), "arrived": (0, L, P), "mass": (0, 2, L, 5), "entropy": (0, 2), "kl": (0,), "kl_choice": (0,), "surprise": (0,), "push": (0,)}
    for r, rec in recs.items():
        nums = {k: torch.stack([torch.as_tensor(x[k]) for x in rec]).cpu() if rec else torch.zeros(shape)
                for k, shape in empty.items()}
        out.append({"normal": texts[0], "normal_finished": done[0], "drugged": texts[r], "finished": done[r], **nums})
    return out


def live_run(engine, prompt_ids, kinds, drug, dose, eos, repair_parts=(), repair_layers=()):
    """The site's run: rows normal, drugged, shadow."""
    return multi_run(engine, prompt_ids, kinds, [(drug, repair_parts, repair_layers)], dose, eos)[0]


def placebo_mismatch(rec, rows):
    """Largest relative gap between a placebo's real push and its target length, over the pushes that matter
    (at least 1% of that row's largest). bf16 rounds small pushes, so check this before comparing."""
    assert torch.isfinite(rec["injected"]).all(), "the run produced NaN or infinity"
    worst = 0.0
    for r, row in enumerate(rows):
        if row.placebo_of is not None:
            want, got = rec["injected"][:, row.placebo_of] * row.scale, rec["injected"][:, r]
            assert (got[want == 0] == 0).all(), "the placebo acted where the drug did not"
            big = want > 0.01 * want.max()
            if big.any(): worst = max(worst, float(((got - want).abs() / want)[big].max()))
    return worst


def compare_run(engine, prompt_ids, kinds, tokens, rows, dose, keep_scores=False):
    """Every row reads the same fixed tokens [T]. Used for drug vs placebo. Records are [T, R, ...]."""
    assert len(tokens) == len(dose)
    engine.start(prompt_ids, kinds, rows, len(tokens))
    rec = []
    for tok, a in zip(tokens, dose):
        scores, info = engine.step(torch.full((len(rows),), int(tok), device=prompt_ids.device), a)
        info["entropy"], info["kl"] = entropy_and_kl(scores, rows)
        if keep_scores: info["scores"] = scores.float()
        rec.append({k: v.cpu() for k, v in info.items()})  # keep GPU memory flat
    return {k: torch.stack([r[k] for r in rec]) for k in rec[0]}
