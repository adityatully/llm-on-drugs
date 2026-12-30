"""Do the drugs change different parts, or do they all cause the same damage? Uses the saved maps of step 2. CPU only.

Usage: python scripts/drug_vs_drug.py STEP2_FOLDER/main OUTPUT.json      (or only: python scripts/drug_vs_drug.py check)

Clean pair: Dissociative and Deliriant push only the attention, in every layer. Stimulant and Anaesthetic push the
attention in every layer and also MLPs, so the group of four has mixed places. The group of seven differs in place even more. Fixed limits of this data: the drugs differ in strength (KL), one dose,
ten texts. A map shows where change arrives, not which part matters.

raw        = log-shape of the drug's map. Shared damage is still in it.
signature  = the same minus the mean log-shape of the drug's own random versions (twins) at equal KL. It keeps what the
             DIRECTION of the drug adds. Shared damage that random pushes also cause is taken out.
r[A, B]    = correlation of A on question q with B on another question q'. The two sides use different twins, so that
             twin noise cannot repeat. r[A, A] = how well the pattern repeats on a new text.
similarity = r[A, B] / sqrt(r[A, A] r[B, B]): a correlation corrected for how
             well each pattern repeats. Near 1 = very alike, near 0 = little shared, noise can push it over 1. Hidden when r[A, A] or r[B, B] < 0.1.
Range = 90% of bootstrap draws over the questions, hidden when under 90% of the draws are usable.
Baseline: a twin in the drug's place. A fixed RANDOM direction also has a pattern that repeats.
"""
import itertools, json, sys
from pathlib import Path

import torch

ATTENTION = ["stimulant", "dissociative", "deliriant", "anaesthetic"]
MIN_REPEAT = 0.1


def shape(maps, floor):
    """[..., N] -> log(map / its mean), with a floor."""
    return torch.log((maps / maps.mean(-1, keepdim=True)).clamp_min(floor))


def similarity(left, right, boot=300):
    """left, right [S, D, Q, N]: S splits of the twins. left and right of one split use different twins."""
    def z(x):
        x = x - x.mean(-1, keepdim=True)
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    c = torch.einsum("saqn,sbpn->qpab", z(left), z(right)) / len(left)  # [Q, Q, D, D]
    c = (c + c.permute(1, 0, 3, 2)) / 2
    Q = len(c)

    def one(qs):
        w = torch.zeros(Q).index_add_(0, qs, torch.ones(len(qs)))
        w = w[:, None] * w[None] * (1 - torch.eye(Q))  # never the same text on both sides
        r = torch.einsum("qp,qpab->ab", w / w.sum(), c)
        r = (r + r.T) / 2
        d = r.diagonal()
        ok = (d >= MIN_REPEAT)
        s = r / d.clamp_min(1e-9).sqrt()[:, None] / d.clamp_min(1e-9).sqrt()[None]
        return r, torch.where(ok[:, None] & ok[None], s, torch.nan)

    r, s = one(torch.arange(Q))
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([one(torch.randint(Q, (Q,), generator=g))[1] for _ in range(boot)])
    used = (~draws.isnan()).float().mean(0)
    lo, hi = draws.nanquantile(0.05, 0), draws.nanquantile(0.95, 0)
    return r, s, torch.where(used >= 0.9, lo, torch.nan), torch.where(used >= 0.9, hi, torch.nan)


def sides(files, drugs, layers, floor, mode, fake=None):
    """-> left, right [S, D, Q, N]"""
    twins = [i for i, k in enumerate(files[0][drugs[0]]["others"]) if k == "twin"]
    rest = [t for t in twins if fake is None or t != twins[fake]]
    splits = [(a, [t for t in rest if t not in a]) for a in itertools.combinations(rest, 3)]
    me = torch.stack([torch.stack([shape((f[d]["drug"] if fake is None else f[d]["equal_kl"]["maps"][twins[fake]])[layers].flatten(), floor)
                                   for f in files]) for d in drugs])  # [D, Q, N]
    if mode == "raw": left = right = me[None]
    else:
        t = torch.stack([torch.stack([shape(f[d]["equal_kl"]["maps"][:, layers].flatten(1), floor) for f in files]) for d in drugs])  # [D, Q, T, N]
        left = torch.stack([me - t[:, :, list(a)].mean(2) for a, _ in splits])
        right = torch.stack([me - t[:, :, list(b)].mean(2) for _, b in splits])
    real = torch.stack([torch.stack([shape(f[d]["drug"][layers].flatten(), floor) for f in files]) for d in drugs])
    keep = (real > torch.log(torch.tensor(floor)) + 1e-4).float().mean((0, 1)) > 0.5  # parts mostly under the floor say nothing. Same mask for the baseline
    return left[..., keep], right[..., keep]


def off(m):
    return m[~torch.eye(len(m), dtype=torch.bool)]


def check():
    """Known answers, with fixed twins that repeat over the questions: the noise that must not count."""
    g = torch.Generator().manual_seed(0); n = lambda *s: torch.randn(*s, generator=g)
    for share in (0.0, 0.5, 1.0):
        files, own = [], share ** 0.5 * n(1, 36, 33) + (1 - share) ** 0.5 * n(4, 36, 33)
        place, dirs = n(4, 36, 33), n(4, 7, 36, 33)
        for q in range(10):
            text = n(36, 33)
            files.append({d: {"others": ["twin"] * 7, "drug": torch.exp(.3 * (place[i] + text + own[i] + n(36, 33))),
                              "equal_kl": {"maps": torch.exp(.3 * (place[i] + text + dirs[i] + n(7, 36, 33)))}} for i, d in enumerate(ATTENTION)})
        r, s, lo, hi = similarity(*sides(files, ATTENTION, list(range(25, 36)), 0.001, "signature"), boot=50)
        got = float(off(s).nanmean())
        print(f"check: shared part {share:.1f} -> similarity {got:.2f}")
        assert abs(got - share) < 0.12


def main(folder, out):
    check()
    files = [torch.load(p, weights_only=True) for p in sorted(Path(folder).glob("q*.pt"))]
    seven, res = list(files[0]), {"mean KL": {d: sum(f[d]["kl_drug"] for f in files) / len(files) for d in files[0]}}
    print("mean KL:", " ".join(f"{d} {k:.2f}" for d, k in res["mean KL"].items()))
    for name, drugs, layers, floors in (("4 attention drugs, layers 1-35", ATTENTION, range(1, 36), (0.003, 0.01, 0.03)),
                                        ("4 attention drugs, layers 25-35", ATTENTION, range(25, 36), (0.01,)),
                                        ("all 7, layers 25-35", seven, range(25, 36), (0.01,))):
        for mode in ("signature", "raw"):
            for floor in floors:
                r, s, lo, hi = similarity(*sides(files, drugs, list(layers), floor, mode))
                fakes = [similarity(*sides(files, drugs, list(layers), floor, mode, i), boot=1)[:2] for i in range(7)]
                pair = ~s.isnan() & ~torch.stack([x[1].isnan() for x in fakes]).any(0) & ~torch.eye(len(s), dtype=torch.bool)  # the same pairs for all
                base = [float(x[1][pair].mean()) for x in fakes]
                v = {"drugs": drugs, "repeats": r.diagonal().tolist(), "raw_r": r.tolist(), "similarity": s.tolist(), "low": lo.tolist(), "high": hi.tolist(),
                     "mean": float(s[pair].mean()), "pairs_used": int(pair.sum()) // 2, "random_pair_similarity": torch.stack([x[1] for x in fakes]).tolist(), "random_mean": base, "random_repeats": torch.stack([x[0].diagonal() for x in fakes]).mean(0).tolist()}
                res[f"{name}, {mode}, floor {floor}"] = v
                print(f"\n== {name} | {mode}, floor {floor} | {v['pairs_used']} pairs, mean similarity {v['mean']:.2f}, random versions {min(base):.2f} to {max(base):.2f}")
                if "dissociative" in drugs:
                    a, b = drugs.index("dissociative"), drugs.index("deliriant")
                    print(f"  clean pair Dissociative-Deliriant: {s[a, b]:.2f}, random versions " + " ".join(f"{x[1][a, b]:.2f}" for x in fakes))
                if floor != 0.01: continue
                print(f"  {'':13s}repeats (random)  " + " ".join(f"{d[:6]:>17s}" for d in drugs))
                for i, d in enumerate(drugs):
                    print(f"  {d:13s}{v['repeats'][i]:6.2f} ({v['random_repeats'][i]:.2f})    " + " ".join(
                        f"{'-':>17s}" if i == j else f"{s[i, j]:5.2f} [{lo[i, j]:.2f},{hi[i, j]:.2f}]".rjust(17) for j in range(len(drugs))))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main(*sys.argv[1:3])
