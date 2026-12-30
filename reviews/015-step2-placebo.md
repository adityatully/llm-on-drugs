**Gate 2 does not currently establish the claim.** The matched pushes are useful descriptive controls, but the significance test is unjustified.

## A. Bugs that make results wrong

1. **Invalid p-values** (`step2_analysis.py:49–63`). Exchangeability requires symmetry of the six trajectories. The drug generates state-dependent deltas on its own trajectory. Five placebos replay transformations of those deltas on different trajectories. Only the drug retains feedback. Even granting within-question exchangeability, independent placebo seeds cannot guarantee independent wins. In 100,000 CPU simulations with one shared random drug and five fresh random controls per question, six or more wins occurred **3.63%** of the time versus the binomial **0.244%**. Holm cannot fix this. Calibrate the whole experiment using random pseudo-drugs with identical feedback and cross-question persistence, or remove p-values.

2. **False KL matching** (`step2_placebo.py:55–73`, `step2_analysis.py:54–59`). Pass four wins unconditionally, even if earlier passes matched better. Nonmonotonicity and scale bounds can defeat the search. The worst ratio uses five-placebo averages. I reproduced a reported 1× match despite an individual 100× mismatch. Retain the closest trial per seed, enforce prespecified tolerances, report failures and individual ratios. Tuning only placebos against observed drug KL also breaks exchangeability.

3. **Shape distance retains magnitude** (`analysis:21–33`). Clipping before centering creates differences between proportional maps. A CPU example gave distance 0.327 for an exact fourfold rescaling. Normalize before flooring. Handle empty masks, zero spread, zero KL and classifier ties explicitly.

## B. Limits on claims

- `arrived` correctly subtracts the local injection. However, attention injections immediately reach the same layer’s MLP. Repeated injections continually reveal their location and operation. The promised single-layer experiments are missing.
- Signature subtraction preserves onset boundaries and spatial support. Naming can exploit these, including residual injection depth. Seven classes give nominal chance **1/7**. Test common downstream regions and location-only baselines.
- Controls receive equal nominal dose. Depressant matches its own counterfactual output norm, Anaesthetic preserves scheduled suppression, and Hallucinogen lacks entropy matching. None receives equivalent KL matching. Compare against each separately.
- Equal length and equal KL are separate experiments. Neither matches KL across drugs.

**Defensible wording:** “On these fixed texts, we measured how each intervention’s propagated activation map differed from five randomized transformations of its own pushes, at matched push lengths and separately at approximately matched mean KL.”

**Memory:** 47 rows × 96 positions require approximately 0.67 GB of bf16 KV cache. With 16.4 GB weights, 24 GB looks sufficient, subject to measured peak allocation.

Read-only review. CPU checks only. No files changed.