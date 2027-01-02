"""Version 3 of docs/drug_test.md. Pure scoring on saved log probabilities."""
import json
from math import comb
from pathlib import Path
import re

import numpy as np

EXTRA = {"stimulant": (), "hallucinogen": ("k0", "shuffled"),
         "deliriant": ("source_blind",), "euphoric": (), "amnesia": ()}
PARTS = dict(stimulant=("lookalikes", "easy"), hallucinogen=("caption",),
             deliriant=("visitor", "own"), euphoric=("good", "bad", "neutral", "fact"),
             amnesia=("ship", "capital"))
NO_DATA = "not enough data"


def roles(name):
    return ("right", "related", "spelling", "unrelated") if name == "hallucinogen" else ("right", "rival")


def measurements(name, questions):
    """Align arms by seed and choices by role. Axes: arm, question, part, layout, role."""
    groups = [{(a["arm"], a["seed"]): a for a in q["arms"]} for q in questions]
    keys = sorted(set().union(*groups))
    shape = len(keys), len(questions), len(PARTS[name]), len(questions[0]["parts"][PARTS[name][0]])
    lp = np.zeros((*shape, len(roles(name))))
    matched = np.zeros(shape[:2], bool)
    broken = np.zeros(shape)
    correct = np.zeros((2, *shape[1:]), bool)  # sober, drug
    for j, (q, arms) in enumerate(zip(questions, groups)):
        for i, key in enumerate(keys):
            if key not in arms: continue
            arm = arms[key]
            matched[i, j] = arm["matched"]
            for k, part in enumerate(PARTS[name]):
                for l, (layout, row) in enumerate(zip(q["parts"][part], arm["parts"][part], strict=True)):
                    lp[i, j, k, l] = [row["logp"][layout[r]] for r in roles(name)]
                    broken[i, j, k, l] = row["choice"] is None
                    if key[0] in ("sober", "drug"):
                        correct[int(key[0] == "drug"), j, k, l] = row["choice"] == layout.get("key", layout["right"])
    kl = [arms["drug", 0]["kl"] for arms in groups]
    return [key for key, seed in keys], lp, correct, broken.mean((2, 3)), kl, matched


def components(name, lp):
    """D, S, signed promise in D and P, signed safeguards in P. All higher is better."""
    if name == "hallucinogen":
        right, related, spelling, unrelated = np.moveaxis(lp[:, :, 0], -1, 0)
        slip = (related - np.maximum(spelling, unrelated)).mean(-1)
        d = np.stack((slip, (right-related).mean(-1)), -1)
        p = np.exp(lp[:, :, 0]).mean(-2)
        return d, slip, d[..., :1], p[..., 1:2], -p[..., 2:]
    d = (lp[..., 0] - lp[..., 1]).mean(-1)
    p = np.exp(lp[..., 0]).mean(-1)
    if name == "euphoric":
        return d, d[..., :2].mean(-1), d[..., :2], p[..., :2], p[..., 2:]
    sign = 1 if name == "stimulant" else -1
    return d, sign*(d[..., 0]-d[..., 1]), sign*d[..., :1], sign*p[..., :1], p[..., 1:]


def scaled(sober, drug):
    # If all sober leads vanish every fit predicts zero.
    norm = (sober*sober).sum(-1)
    return np.divide((sober*drug).sum(-1), norm, out=np.zeros_like(norm), where=norm != 0)


def verdict(name, questions, checks=True, copying=True, *, simulated=None):
    if name == "amnesia" and copying is None:
        return dict(verdict=NO_DATA, reason="missing head twins")
    if name == "amnesia" and not copying:
        return dict(verdict="failed", reason="copying")
    if not checks or len(questions) != 40 or any(q.get("split") == "practice" for q in questions):
        return dict(verdict=NO_DATA, reason="checks or test count")
    keys, lp, correct, broken, kl, matched = simulated or measurements(name, questions)
    s, a = keys.index("sober"), keys.index("drug")
    d, scores, leads, want, safe = components(name, lp)
    fit = scaled(d[s], d[a])
    gaps = dict(sober=scores[a]-scores[s], scaled_sober=scores[a]-fit*scores[s])
    full = np.ones(40, bool)
    for key in ("twin", *EXTRA[name], "constant"):
        ids = [i for i, k in enumerate(keys) if k == key]
        if key == "constant" and not ids: continue
        if len(ids) != (3 if key in ("twin", "shuffled") else 1):
            return dict(verdict=NO_DATA, reason="missing controls")
        ok = matched[ids].all(0)
        gaps[key] = np.where(ok, scores[a]-scores[ids].mean(0), np.nan)
        if key != "constant": full &= ok
    acc = dict(zip(PARTS[name], correct[0].mean((0, 2)).tolist()))
    twins = broken[np.array(keys) == "twin"].mean(-1).tolist()
    out = dict(n=int(full.sum()), sober_accuracy=acc, broken=float(broken[a].mean()),
               twin_broken=twins, kl=float(np.mean(kl)))
    reasons = []
    if out["n"] < 32: reasons.append("matches")
    if min(v for k, v in acc.items() if k != "lookalikes") < .75: reasons.append("accuracy")
    if want[s].mean(0).max() > .90 or acc.get("lookalikes", 0) > .95: reasons.append("room")
    if name in ("deliriant", "amnesia"):
        p = np.exp(lp[s, ..., 0]).mean((0, 2))
        if abs(p[0]-p[1]) > .10: reasons.append("parts not equally easy")
    if out["kl"] < .05: reasons.append("KL")
    if max(twins) > .10: reasons.append("twin readability")
    if reasons: return dict(out, verdict=NO_DATA, reasons=reasons)

    def compare(gap):
        n = int(np.isfinite(gap).sum())
        wins = int(((gap >= 1e-6) & full).sum())
        advantage = float(np.nanmean(gap)) if n else None
        return dict(n=n, advantage=advantage, wins=wins, passed=wins >= 28 and advantage >= .25-1e-12)
    if "constant" in gaps: out["constant"] = compare(gaps.pop("constant"))
    comparisons = {k: compare(v) for k, v in gaps.items()}
    promise, gain, spared = [(x[a]-x[s]).mean(0).tolist() for x in (leads, want, safe)]
    minimum = .08 if name in ("deliriant", "amnesia") else .03
    ok = (all(v["passed"] for v in comparisons.values()) and min(promise) >= .25-1e-12
          and min(gain) >= minimum-1e-12 and min(spared) >= -.04-1e-12 and out["broken"] <= .10)
    if name == "stimulant":
        out["greedy_gain"] = float(correct[1, :, 0].mean() - correct[0, :, 0].mean())
        ok = ok and out["greedy_gain"] > 0
    return dict(out, comparisons=comparisons, promised_d=promise, promised=gain, protected=spared,
                verdict="passed" if ok else "failed")


def design(name, items):
    """Choice indices for each role, actual place of each choice, and accuracy keys."""
    def indices(q, v):
        text = v["user"] + v["prefix"]
        if name == "stimulant": order = re.findall(r"goes to (.)", text)
        elif name == "deliriant": order = re.findall(r"uses bay (.)", text)
        elif name == "euphoric": order = q["choices"]
        else: order = text.split("Choose from ")[1].split(".")[0].split(", ")
        return ([q["choices"].index(v[r]) for r in roles(name)], [order.index(w) for w in q["choices"]],
                q["choices"].index(v.get("key", v["right"])))
    rows = [[[indices(q, v) for v in q["parts"][part]] for part in PARTS[name]] for q in items]
    return tuple(np.array([[[v[i] for v in part] for part in q] for q in rows]) for i in range(3))


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def simulate(name, layout, sober, drug, rng):
    """Synthetic log probabilities on real layouts, with random KL-matched directions."""
    roles_at, _, key = layout
    controls = [k for k in ("twin", *EXTRA[name]) for _ in range(3 if k in ("twin", "shuffled") else 1)]
    def average(x): return x.sum(-1, keepdims=True).mean((-2, -3), keepdims=True)
    p = np.exp(sober)
    kl = average(p*(sober-drug))
    direction = rng.normal(size=(len(controls), *sober.shape))
    scale = 1.
    for _ in range(6):
        lp = logsoftmax(sober + scale*direction)
        actual = average(p*(sober-lp))
        matched = (actual >= .8*kl) & (actual <= 1.25*kl)
        if matched.all(): break
        slope = average((np.exp(lp)-p)*direction)
        scale = np.maximum(1e-6, scale+(kl-actual)/np.maximum(slope, 1e-12))
    keys = ["sober", "drug", *controls]
    mask = np.ones((len(keys), len(key)), bool)
    mask[2:] = matched.reshape(len(controls), -1)
    logs = np.take_along_axis(np.stack([sober, drug, *lp]), roles_at[None], -1)
    return keys, logs, np.stack([sober.argmax(-1) == key, drug.argmax(-1) == key]), np.zeros_like(mask), kl.ravel(), mask


def trial(name, layout, kind, rng):
    roles_at, places, key = layout
    n = places.shape[-1]
    right = np.arange(n) == key[..., None]
    confidence = rng.uniform(.50, .85, right.shape[:-1]+(1,))
    sober = np.log(np.where(right, confidence, (1-confidence)/(n-1)))
    if name == "stimulant":  # On three in ten lookalike layouts the sober model picks the rival.
        rival = np.arange(n) == roles_at[..., 1, None]
        wrong = (rng.random(right.shape[:-1]) < .3)[..., None] & (np.arange(2) == 0)[None, :, None, None]
        sober = np.where(wrong, np.log(np.where(right, .35, np.where(rival, .45, .2/(n-2)))), sober)
    drug = sober.copy()
    if kind == "noise": drug += rng.normal(size=drug.shape)
    if kind in ("scale", "mixed"): drug *= rng.uniform(.25, 2.75, (len(key), 1, 1, 1))
    if kind in ("letter", "mixed"): drug += rng.normal(size=(len(key), 1, 1, n))
    if kind in ("place", "mixed"):
        drug += np.take_along_axis(rng.normal(size=(len(key), 1, 1, n)), places, -1)
    if kind == "equal":  # Change only the third choice so D ties at nonzero KL.
        drug += 1.5*(~(np.arange(n)[:, None] == roles_at[..., None, :]).any(-1))
    if kind in ("perfect", "reversed"):
        target = roles_at[..., int(name == "hallucinogen")]
        push = -2. if name in ("deliriant", "amnesia") else 2.
        if kind == "reversed": push = -push
        parts = 2 if name == "euphoric" else 1
        drug[:, :parts] += push*(np.arange(n) == target[:, :parts, :, None])
    return simulate(name, layout, sober, logsoftmax(drug), rng)


def upper95(passes, trials):
    """One-sided exact binomial upper confidence limit."""
    lo, hi = 0., 1.
    for _ in range(50):
        p = (lo + hi)/2
        if sum(comb(trials, i)*p**i*(1-p)**(trials-i) for i in range(passes+1)) > .05:
            lo = p
        else:
            hi = p
    return hi


def self_check(seed=28, trials=300):
    bank = json.loads((Path(__file__).resolve().parents[1]/"docs/drug_test_questions.json").read_text())
    rng = np.random.default_rng(seed)
    nulls, known, positive = {}, {}, {}
    for name, qs in bank.items():
        sets = [[q["lists"][n] for q in qs[4:]] for n in ("6", "12", "24")] if name == "stimulant" else [qs[4:]]
        layouts = [design(name, items) for items in sets]
        for kind in ("noise", "scale", "letter", "place", "mixed"):
            passes = missing = 0
            for i in range(trials):
                j = i % len(sets)
                data = trial(name, layouts[j], kind, rng)
                result = verdict(name, sets[j], simulated=data)
                passes += result["verdict"] == "passed"
                missing += result["verdict"] == NO_DATA
            nulls[f"{name}/{kind}"] = dict(passes=passes, missing=missing, rate=passes/trials,
                                            upper95=upper95(passes, trials))
        data = trial(name, layouts[-1], "perfect", rng)
        positive[name] = verdict(name, sets[-1], simulated=data)["verdict"]
        if name == "deliriant":
            known["perfect"] = positive[name]
            for kind in ("reversed", "equal"):
                data = trial(name, layouts[0], kind, rng)
                known[kind] = verdict(name, sets[0], simulated=data)["verdict"]
    return dict(known=known, positive=positive, trials=trials, nulls=nulls,
                ok=known == dict(perfect="passed", reversed="failed", equal="failed")
                and all(v == "passed" for v in positive.values())
                and all(v["rate"] <= .01 and v["missing"] < trials for v in nulls.values()))
