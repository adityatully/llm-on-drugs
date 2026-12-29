"""Measures the normal model once, sober. The drugs need these numbers:
  typical_norm [L, H+1]  median output norm of every part
  theta        [L]       a low percentile of |h| over MLP neurons (Depressant)
  euphoric               unit vector v [d], center [d], gap, neutral band
"""
import json
from pathlib import Path

import torch

from .mechanisms import scaled_layer


@torch.inference_mode()
def record(model, ids, start, layer):
    """One sober pass over ids [n]. Returns, for tokens start..n-1:
    head norms [T, L, H], MLP norms [T, L], a sample of |h| per layer, residual after `layer` [T, d]."""
    cfg, hooks = model.config, []
    H, D = cfg.num_attention_heads, cfg.head_dim
    heads, mlps, hs, res = {}, {}, {}, {}
    for l, blk in enumerate(model.model.layers):
        hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(
            lambda _, a, l=l: heads.__setitem__(l, a[0][0, start:].float().view(-1, H, D).norm(dim=-1).cpu())))
        hooks.append(blk.mlp.register_forward_hook(
            lambda _, a, o, l=l: mlps.__setitem__(l, o[0, start:].float().norm(dim=-1).cpu())))
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(
            lambda _, a, l=l: hs.__setitem__(l, a[0][0, start:].float().abs().flatten()[::7].cpu())))
    hooks.append(model.model.layers[layer].register_forward_hook(
        lambda _, a, o: res.__setitem__(0, (o[0] if isinstance(o, tuple) else o)[0, start:].float().cpu())))
    try:
        model(ids.view(1, -1), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    L = range(cfg.num_hidden_layers)
    return torch.stack([heads[l] for l in L], 1), torch.stack([mlps[l] for l in L], 1), [hs[l] for l in L], res[0]


def calibrate(model, normal, moods, percentile=0.2, layer36=18):
    """normal: list of (ids [n], start) with the model's own sober answers, counted from start.
    moods: dict positive/negative/neutral -> list of (ids [n], start), also counted from start."""
    layer = scaled_layer(layer36, model.config.num_hidden_layers)
    assert normal and all(start < len(ids) for ids, start in normal), "a normal answer has no tokens"
    assert all(moods[m] and all(start < len(ids) for ids, start in moods[m]) for m in ("positive", "negative", "neutral"))
    recs = [record(model, ids, start, layer) for ids, start in normal]
    heads, mlps = torch.cat([r[0] for r in recs]), torch.cat([r[1] for r in recs])
    typical = torch.cat([heads, mlps[..., None]], -1).median(0).values  # [L, H+1]
    theta = []
    for l in range(model.config.num_hidden_layers):
        h = torch.cat([r[2][l] for r in recs])
        theta.append(h.kthvalue(max(1, int(percentile * len(h)))).values)
    # one mean vector per text, so long texts do not count more
    means = {m: torch.stack([record(model, ids, start, layer)[3].mean(0) for ids, start in texts]) for m, texts in moods.items()}
    pos, neg, neu = (means[m].mean(0) for m in ("positive", "negative", "neutral"))
    gap = (pos - neg).norm()
    assert torch.isfinite(gap) and gap > 1e-6, "positive and negative texts look the same"
    v = (pos - neg) / gap
    assert all(torch.isfinite(x).all() for x in (typical, neu, *theta)), "NaN or infinity in the calibration"
    neutral_q = torch.cat([(record(model, ids, start, layer)[3] - neu) @ v for ids, start in moods["neutral"]])
    dev = model.device
    band = float(neutral_q.abs().quantile(0.9))
    assert band == band and band < float("inf"), "the neutral band is not a number"
    return {"typical_norm": typical.to(dev), "theta": torch.stack(theta).to(dev), "percentile": percentile,
            "euphoric": {"v": v.to(dev), "center": neu.to(dev), "gap": float(gap),
                         "band": band, "layer36": layer36}}


def as_answer(tokenizer, prompt, answer, device):
    """The chat prompt followed by `answer`, as if the model had written it. Returns (ids [n], answer start)."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    head = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids = head + tokenizer(answer, add_special_tokens=False)["input_ids"]
    return torch.tensor(ids, device=device), len(head)


def load_texts(tokenizer, device):
    """Returns (moods for building v, held-out moods, prompts for normal answers)."""
    data = json.loads((Path(__file__).parent / "calibration_texts.json").read_text())
    cut = len(data["moods"]) - data["held_out"]
    make = lambda items: {m: [as_answer(tokenizer, f"Write one sentence about {i['topic']}.", i[m], device)
                              for i in items] for m in ("positive", "negative", "neutral")}
    return make(data["moods"][:cut]), make(data["moods"][cut:]), data["normal_prompts"]


def check_mood(model, cal, held_out):
    """Mean position of each held-out text on v, in units of the gap (0 = neutral)."""
    e = cal["euphoric"]
    layer = scaled_layer(e["layer36"], model.config.num_hidden_layers)
    v, center = e["v"].cpu(), e["center"].cpu()
    return {m: [float((record(model, ids, start, layer)[3].mean(0) - center) @ v) / e["gap"] for ids, start in texts]
            for m, texts in held_out.items()}
