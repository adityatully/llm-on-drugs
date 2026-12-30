"""Gate 2: does the DIRECTION of a drug's pushes matter, or is it damage of a certain size? Runs on the CPU.

Usage: python scripts/step2_analysis.py STEP2_FOLDER/VARIANT OUTPUT.json

Map = `arrived` averaged over tokens, [36, 33]: the change that reached a part, without what was injected there.
Shape distance between two maps = standard deviation, over parts, of log(map A / map B), after each map is divided by its
own mean. So overall size does not count. 0.69 means that parts typically differ by a factor of 2.
Twin test: per question, every row (drug + 7 twins) gets its mean distance to the other 7. Averaged over the questions, how
high does the drug rank (a tie counts against it)? If direction did not matter, the drug would be first 1 time in 8, for each drug. The twins keep
their direction over all questions, so the whole experiment is ONE draw per drug, not ten. Seven drugs, seven draws.
Replays are only descriptive: they do not react to their own state, so they are not a fair test alone.
"""
import json, sys
from math import comb
from pathlib import Path

import torch

FLOOR, TOLERANCE = 0.01, 1.5  # floor: share of a map's mean. tolerance: KL ratio that still counts as equal


def shape(maps):
    """[..., L, P] -> log of the map divided by its mean, flat."""
    m = maps.flatten(-2)
    assert (m.mean(-1) > 0).all(), "a map is empty"
    return torch.log((m / m.mean(-1, keepdim=True)).clamp_min(FLOOR))


def distances(maps):
    """maps [M, L, P] -> [M, M]. Parts that are under the floor in every map are left out."""
    m = shape(maps)
    m = m[:, (m > torch.log(torch.tensor(FLOOR)) + 1e-6).any(0)]
    d = m[:, None] - m[None]
    return d.std(-1, unbiased=False)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-9))


def naming(sig):
    """sig {drug: [question] -> flat}. Leave one question out, name the drug by the most similar mean signature."""
    drugs, n, right, own = list(sig), len(next(iter(sig.values()))), {}, {}
    for d in drugs:
        hits, same = 0, []
        for q in range(n):
            c = {e: corr(sig[d][q], torch.stack([sig[e][i] for i in range(n) if i != q]).mean(0)) for e in drugs}
            hits += max(c, key=c.get) == d
            same.append(c[d])
        right[d], own[d] = hits, sum(same) / n
    return right, own


def analyse(files):
    drugs, out, n = list(files[0]), {}, len(files)
    for match in ("equal_scale", "equal_kl"):
        res = {d: {} for d in drugs}
        for d in drugs:
            for kind in ("replay", "twin"):
                pick = [i for i, k in enumerate(files[0][d]["others"]) if k == kind]
                if not pick: continue
                each, off = [], []
                for f in files:
                    D = distances(torch.cat([f[d]["drug"][None], f[d][match]["maps"][pick]]))
                    each.append(D.sum(1) / len(pick))
                    off += [max(f[d][match]["kl"][i] / f[d]["kl_drug"], f[d]["kl_drug"] / f[d][match]["kl"][i]) for i in pick]
                mean = torch.stack(each).mean(0)  # [1 + others], averaged over questions
                res[d][kind] = {"rank_of_drug": int((mean[1:] >= mean[0]).sum()) + 1, "of": len(mean), "drug": float(mean[0]),
                                "farthest_other": float(mean[1:].max()), "mean_other": float(mean[1:].mean()),
                                "questions_where_drug_is_first": int(sum(bool(e[0] > e[1:].max()) for e in each)),
                                "kl_within_tolerance": sum(o <= TOLERANCE for o in off) / len(off), "worst_kl_ratio": max(off)}
            res[d]["kl_drug"] = sum(f[d]["kl_drug"] for f in files) / n
        out[match] = {"drugs": res}
        ranks = [res[d]["twin"]["rank_of_drug"] for d in drugs if "twin" in res[d]]
        if ranks:
            k, p = sum(r == 1 for r in ranks), 1 / res[drugs[0]]["twin"]["of"]
            out[match]["drugs_ranked_first"] = k
            out[match]["p_all_drugs_together"] = sum(comb(len(ranks), i) * p ** i * (1 - p) ** (len(ranks) - i) for i in range(k, len(ranks) + 1))
        # Is the difference from the others the same on new questions, and does it belong to this drug? Chance 1 in 7.
        rest = lambda f, d: shape(f[d][match]["maps"])
        L = files[0][drugs[0]]["drug"].shape[0]
        for label, lo in (("all layers", 0), ("last layer only", L - 1)):
            cut = lambda x: x.view(*x.shape[:-1], L, -1)[..., lo:, :].flatten(-2)
            real = {d: [cut(shape(f[d]["drug"]) - rest(f, d).mean(0)) for f in files] for d in drugs}
            # the same with another row in the drug's place: what can be named from WHERE we push, without the drug
            fake = {d: [cut(rest(f, d)[-1] - rest(f, d)[:-1].mean(0)) for f in files] for d in drugs}
            (hit, own), (hit0, own0) = naming(real), naming(fake)
            out[match][f"named, {label}"] = {"drug": hit, "a random row instead": hit0, "similarity to itself on new questions": own,
                                             "same for the random row": own0}
    out["twin_push_length_vs_drug"] = {d: [round(min(x), 2), round(max(x), 2)] for d in drugs
                                       for x in [[l / f[d]["length_drug"] for f in files for l in f[d]["length_others"]]]}
    out["length_mismatch"] = {d: max(f[d]["length_mismatch"] for f in files) for d in drugs}
    out["controls"] = {}
    for d in drugs:
        for label in files[0][d]["controls"]:
            rows = []
            for f in files:
                c, e = f[d]["controls"][label], f[d]
                D = distances(torch.cat([e["drug"][None], c["map"][None], e["equal_scale"]["maps"]]))
                rows.append([float(D[0, 1]), float(D[0, 2:].mean()), float(D[1, 2:].mean()), e["kl_drug"], c["kl"]])
            out["controls"][f"{d} vs {label}"] = dict(zip(("drug_to_control", "drug_to_others", "control_to_others", "kl_drug", "kl_control"),
                                                          [sum(x) / n for x in zip(*rows)]))
    return out


if __name__ == "__main__":
    files = [torch.load(p, weights_only=True) for p in sorted(Path(sys.argv[1]).glob("q*.pt"))]
    out = analyse(files)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    for match in ("equal_scale", "equal_kl"):
        o = out[match]
        print(f"\n== {match}, {len(files)} questions. Drugs ranked first: {o.get('drugs_ranked_first')}, together p = {o.get('p_all_drugs_together')}")
        for d, r in o["drugs"].items():
            for kind in ("twin", "replay"):
                if kind in r:
                    k = r[kind]
                    print(f"  {d:13s} vs {kind:6s} rank {k['rank_of_drug']}/{k['of']}  first in {k['questions_where_drug_is_first']:2d} questions  distance: drug {k['drug']:.2f}, "
                          f"others {k['mean_other']:.2f} (max {k['farthest_other']:.2f})  KL {r['kl_drug']:.3f}, equal in {k['kl_within_tolerance']:.0%} (worst {k['worst_kl_ratio']:.1f}x)")
        for k in o:
            if k.startswith("named"): print("  ", k, "| drug", list(o[k]["drug"].values()), "| random row", list(o[k]["a random row instead"].values()))
    print("\npush length of replays and twins / drug, min and max:", out["twin_push_length_vs_drug"])
    print("length mismatch of replays", {k: round(v, 3) for k, v in out["length_mismatch"].items()})
    for k, v in out["controls"].items(): print("control", k, {a: round(b, 3) for a, b in v.items()})
