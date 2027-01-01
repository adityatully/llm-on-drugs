"""Estimate the effect of repairing each head or MLP at one frozen word."""
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from .engine import Row
from .part_test import ReplayEngine, _replay


class _Capture(ReplayEngine):
    """Private replay so no cache, hooks or graph are left on the caller's engine."""
    saved = None

    def _apply(self, out, l, t, a, site, ctx, drugged):
        delta = super()._apply(out, l, t, a, site, ctx, drugged)
        if self.saved is not None:
            self.saved[site].append(out)  # no repairs, so these won't change again
        return delta


def _pin(clean, value):
    # Equivalent to clean + (value - clean).detach(), arranged to keep value exact in bf16.
    return value + (clean - clean.detach())


def _forward(model, token, keys, values, pins):
    """One token. Only earlier positions in the drugged row's cache are constants."""
    heads, mlps, streams = pins
    x = model.embed_tokens(token.view(1, 1)).detach()
    rope = model.rotary_emb(x, torch.tensor([[keys.size(-2)]], device=x.device))
    parts = []
    for l, layer in enumerate(model.layers):
        at = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (1, 1, -1, keys.size(-1))
        q = at.q_norm(at.q_proj(h).view(shape)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(shape)).transpose(1, 2)
        v = at.v_proj(h).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rope)
        k = repeat_kv(torch.cat((keys[l], k), dim=2), at.num_key_value_groups)
        v = repeat_kv(torch.cat((values[l], v), dim=2), at.num_key_value_groups)
        s = q @ k.transpose(2, 3) * at.scaling
        w = torch.softmax(s, dim=-1, dtype=torch.float32).to(s.dtype)
        z = _pin((w @ v)[:, :, 0], heads[l]).requires_grad_()
        x = x + at.o_proj(z.reshape(1, 1, -1))
        m = _pin(layer.mlp(layer.post_attention_layernorm(x)), mlps[l])
        parts.extend((z, m))
        x = _pin(x + m, streams[l])
    return model.norm(x)[0, 0], parts


def _contributions(model, token, keys, values, pins, delta, direction):
    final, parts = _forward(model, token, keys, values, pins)
    # Request only intermediate derivatives. Never accumulate gradients on weights.
    grads = torch.autograd.grad(final.float() @ direction, parts)
    heads, mlps = (torch.stack(grads[j::2]).float() for j in (0, 1))
    return torch.cat(((heads * delta[0]).sum(-1), (mlps * delta[1]).sum(-1)), dim=-1)[:, 0]


@torch.inference_mode(False)
def estimate(engine, prompt_ids, kinds, drug, tokens, i, dose, read_dose=None, points=(0.0, 0.5, 1.0), prefix=None):
    """Signed estimates of test_parts back, one part at a time, at the step choosing token i."""
    if not 1 <= i < len(tokens) or i > len(dose):
        raise ValueError("Choose a word after the first one within the recorded answer and doses.")
    if drug.stateful:
        raise ValueError("A drug with a memory cannot be shared across repair tests.")
    if not points or not all(0 <= a <= 1 for a in points):
        raise ValueError("Choose at least one point between 0 and 1.")

    replay = _Capture(engine.m)
    frozen = torch.as_tensor(tokens, device=prompt_ids.device, dtype=torch.long)
    rows = [Row(), Row(drug=drug, shadow=0)]
    if prefix is None:
        _replay(replay, prompt_ids, kinds, rows, frozen, i, dose, read_dose)
    else:
        prefix.resume(replay, rows)
    pos = replay.pos
    replay.saved = ([], [], [])
    scores, _ = replay.step(frozen[i - 1].expand(2), dose[i - 1])
    sober, drugged = scores.argmax(-1).tolist()
    if not torch.isfinite(scores).all():
        raise ValueError("The drug is too strong here: the scores are no longer numbers.")
    if drugged != int(tokens[i]):
        raise ValueError("The drug did not choose the recorded word at this step.")
    if sober == drugged:
        raise ValueError("The sober and drugged models chose the same word.")
    W = engine.m.lm_head.weight.detach()
    direction = W[drugged].float() - W[sober].float()
    lo, hi = (replay.final.float() @ direction).tolist()
    if not torch.isfinite(torch.tensor([lo, hi, hi - lo])).all():
        raise ValueError("The drug is too strong here: the scores are no longer numbers.")
    if not lo < 0 < hi or hi - lo < 0.5:
        raise ValueError("The two words are too close here to measure what brings the sober one back.")

    # Move out of inference tensors before autograd saves any values for backward.
    token = frozen[i - 1].clone()
    keys, values = (cache[:, 1:2, :, :pos].clone() for cache in (replay.K, replay.V))
    measured = [torch.stack(site) for site in replay.saved]
    del replay
    delta = [x[:, 1:2].float() - x[:, :1].float() for x in measured[:2]]
    # Approximate integrated gradients along the joint path. These are estimates:
    # other parts move too, and we treat each drug push as a constant.
    total = 0
    for a in points:
        pins = [torch.lerp(x[:, 1:2].float(), x[:, :1].float(), a).to(x.dtype) for x in measured]
        total = total + _contributions(engine.m.model, token, keys, values, pins, delta, direction)
    score = (total / (len(points) * (hi - lo))).cpu()
    if not torch.isfinite(score).all():
        raise ValueError("The drug is too strong here: non-finite estimate.")
    return dict(score=score, sober_word=sober, drugged_word=drugged)
