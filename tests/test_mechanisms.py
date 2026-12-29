import math
import pytest, torch
from drugs.mechanisms import (Anaesthetic, Ctx, Deliriant, Depressant, Dissociative, Euphoric, Hallucinogen, Placebo,
                              Stimulant, attend, scaled_layer)

H, D, N = 4, 8, 20
g = torch.Generator().manual_seed(0)
S, V = torch.randn(H, N, generator=g) * 2, torch.randn(H, N, D, generator=g)
KINDS = torch.tensor([0, 1, 1] + [2] * 8 + [1] * 3 + [3] * 6)
ctx = lambda a=1.0, layer=20, t=N - 1: Ctx(a, layer, 36, t, KINDS[: t + 1])
Z, W = attend(S, V)


def test_layer_numbers():
    assert [scaled_layer(l, 36) for l in (18, 24, 34)] == [18, 24, 34]


def test_stimulant_is_sharper():
    z, w = Stimulant().attn(ctx(), S, W, V)
    assert (w.max(-1).values > W.max(-1).values).all()
    G, u = torch.tensor([1.0, -1.0, 5.0]), torch.ones(3)
    kind, h = Stimulant(b=0).mlp(ctx(), G, torch.nn.functional.silu(G) * u, None)
    assert kind == "neurons" and abs(h[0] - 0.982) < 1e-3 and abs(h[1]) < 0.269


def test_dissociative_leaves_first_and_current_scores():
    d = Dissociative(c=0.0)
    _, w = d.attn(ctx(), S, W, V)
    ratio = lambda x: x[:, 0] / x[:, -1]  # untouched scores keep their ratio
    assert torch.allclose(ratio(w), ratio(W), rtol=1e-4)
    old = lambda x: x[:, 1:-1] / x[:, 1:-1].sum(-1, keepdim=True)
    ent = lambda p: -(p * p.log()).sum(-1)
    assert (ent(old(w)) > ent(old(W))).all()


def test_deliriant_hides_the_visitor_most():
    _, w = Deliriant(c=2.0).attn(ctx(), S, W, V)
    drop = (w / W).log() - (w[:, :1] / W[:, :1]).log()
    want = torch.zeros(N); want[KINDS == 2] = -2; want[KINDS == 3] = -0.5; want[-1] = 0
    assert torch.allclose(drop, want.expand(H, N), atol=1e-3)


def test_anaesthetic_keeps_only_first_and_current_at_full_depth():
    a = Anaesthetic()
    z, _ = a.attn(ctx(), S, W, V)
    assert torch.allclose(z, W[:, :1] * V[:, 0] + W[:, -1:] * V[:, -1], atol=1e-5)
    assert a.attn(ctx(layer=0), S, W, V) is None


def test_silent_windows():
    a = Anaesthetic()
    on = {l: [a.silent(l, t) for t in range(80)] for l in range(36)}
    assert all(sum(o) == 40 and o[:72] == o[8:] for o in on.values())  # half of every 8, repeating
    assert len({tuple(o) for o in on.values()}) > 3                    # layers are out of step


def test_depressant_never_flips_and_even_control_matches_length():
    torch.manual_seed(0)
    down = torch.nn.Linear(64, 16, bias=False)
    G, u = torch.randn(64), torch.randn(64)
    h = torch.nn.functional.silu(G) * u
    theta = torch.full((36,), h.abs().quantile(0.2).item())
    _, out = Depressant(theta, [down] * 36).mlp(ctx(), G, h, down(h))
    assert (out * h >= 0).all() and (out.abs() <= h.abs()).all() and 0.15 < (out == 0).float().mean() < 0.25
    _, even = Depressant(theta, [down] * 36, even=True).mlp(ctx(), G, h, down(h))
    assert torch.allclose(even.norm(), down(out).norm(), rtol=1e-4)
    assert torch.nn.functional.cosine_similarity(even, down(h), dim=0) > 0.9999


def test_euphoric_never_turns_negative_into_positive():
    v = torch.zeros(6); v[0] = 1
    for q in (-5.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0):
        for a in (0.3, 1.0):
            e = Euphoric(v, torch.zeros(6), gap=2.0, band=0.5, c0=0.5, c1=1.0)
            x = torch.zeros(6); x[0] = q; x[1] = 3
            new = q + float(e.resid(ctx(a, 18), x)[0])
            assert new > q - 1e-6
            if q < -0.5: assert new <= 1e-6
            p = Placebo(v, torch.zeros(6), gap=2.0, band=0.5, c0=0.5, c1=1.0).resid(ctx(a, 18), x)
            assert abs(p.norm() - (new - q)) < 1e-5


@pytest.fixture(scope="module")
def hall():
    torch.manual_seed(4)
    d, vocab = 64, 200
    W = torch.randn(vocab, d)
    W[1:6] = 0.8 * W[0] + 0.6 * W[1:6]  # tokens 1-5 are related to token 0
    x = 0.12 * W[0] + 0.05 * W[10] + 0.05 * W[11] + 0.02 * torch.randn(d)
    make = lambda **k: Hallucinogen(torch.ones(d), 1e-6, W, W.mean(0), **{"c": 3.0, **k})
    probs = lambda y: torch.softmax(make().decode(y, W), -1)
    return x, make, probs


def test_hallucinogen_gradient_matches_autograd(hall):
    x, make, _ = hall
    h = make()
    push = h.resid(ctx(layer=30), x)
    y = x.clone().requires_grad_()
    idx = h.decode(x, h.W).topk(50).indices  # sorted, best first
    z = h.decode(y, h.W[idx])
    target = h.target(ctx(layer=30), z.detach(), h.W[idx])
    # the target, computed independently
    f = torch.softmax(z.detach().double() / h.T, -1); cen = (h.W[idx] - h.W.mean(0)).double()
    cos = (cen[1:] @ cen[0]) / cen[1:].norm(dim=-1) / cen[0].norm()
    rest = f[1:] * torch.exp(h.k * cos)
    assert torch.allclose(target.double(), torch.cat([f[:1], (1 - f[0]) * rest / rest.sum()]), atol=1e-5)
    (-(target * torch.log_softmax(z, -1)).sum()).backward()
    assert torch.nn.functional.cosine_similarity(push, -y.grad, dim=0) > 0.9999


def test_hallucinogen_flattens_toward_related_words(hall):
    x, make, probs = hall
    ent = lambda p: float(-(p * p.clamp_min(1e-30).log()).sum())
    tops, sizes = [], []
    for a in (0.25, 0.5, 1.0):
        push = make().resid(ctx(a, 30), x)
        tops.append(probs(x + push)[0]); sizes.append(push.norm())
    assert probs(x).argmax() == 0 and probs(x)[0] > tops[0] > tops[1] > tops[2]
    assert math.isclose(sizes[2] / sizes[0], 4, rel_tol=1e-3)
    related = lambda **k: probs(x + make(**k).resid(ctx(1.0, 30), x))[1:6].sum()
    assert related() > related(k=0.0) and related() > related(shuffle=True)
    assert ent(probs(x + make(k=0.0).resid(ctx(1.0, 30), x))) > ent(probs(x))
    assert make().resid(ctx(layer=23), x) is None and make().resid(ctx(layer=35), x) is None


def test_hallucinogen_finds_small_steps():
    """The review's case: the best step is far below the first coarse step."""
    d = 4096
    W = torch.zeros(50, d); W[torch.arange(50), torch.arange(50)] = 4.0; W[0, 0] = 4.5
    h = Hallucinogen(torch.ones(d), 1e-6, W, torch.zeros(d), k=0.0)
    x = torch.ones(d, dtype=torch.bfloat16)
    push = h.resid(ctx(layer=30), x)
    ce = lambda y: -(h.target(ctx(layer=30), h.decode(x.float(), W), W) * torch.log_softmax(h.decode(y, W), -1)).sum()
    assert push.norm() > 0 and ce(x.float() + push) < ce(x.float())


def test_depressant_never_strengthens_a_neuron_in_bf16():
    torch.manual_seed(0)
    G, u = torch.randn(12288).bfloat16(), torch.randn(12288).bfloat16()
    h = torch.nn.functional.silu(G) * u
    _, out = Depressant([0.01] * 36, None).mlp(ctx(0.001), G, h, h)
    assert (out.abs() <= h.abs()).all()
