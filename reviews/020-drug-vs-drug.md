DO NOT USE

- **Critical — `drug_vs_drug.py:5–7,55–59,85–86`.** Subtracting the average placebo removes the average site effect, but direction-by-site interactions survive. Layers 25–35 still contain ongoing injections for six drugs. Compare drugs sharing injection sites separately. Cross directions with sites experimentally where feasible.

- **High — `step2_placebo.py:62–63`, `drug_vs_drug.py:37–41,92–94`.** Fixed twins create persistent, drug-specific estimation noise. This inflates repeatability and can depress corrected similarity. The seven overlapping fake sets cannot quantify that bias. Use independent twin pools across question splits and replicate across seeds.

- **High — `drug_vs_drug.py:40–45,91`.** Clamping negative or negligible reliability to 0.001 makes disattenuation arbitrary. Extreme ratios can dominate the mean. Suppress unreliable pairs, report raw correlations and bootstrap questions and twin seeds. Leave-one-out extrema are not confidence intervals.

- **High — `step2_placebo.py:80–100`, `drug_vs_drug.py:56`.** KL targets differ across drugs. Even within-drug matching can fail silently here. Match all drugs to common per-question KL targets, verify achieved ratios and repeat across effect sizes.

- **Medium — `step2_analysis.py:18–31`, `drug_vs_drug.py:59`.** The 1% floor censors small changes. Universally floored coordinates remain in correlations and can induce artificial agreement after centering. Mask them consistently and sweep floor values.

- **Medium — `drug_vs_drug.py:37,74–75`, `step2_placebo.py:128–132`.** Cross-question pairing correctly excludes identical-text pairs. Shared sober-answer conventions can persist across questions. Replicate across independent text distributions.

**If high:** On these texts and layers, drugs show aligned, reproducible relative activation-change patterns after subtracting their respective placebo averages.

**If low:** Given adequate reliability, those relative patterns differ. Drugs could still share substantial absolute damage removed by subtraction.

Neither result establishes which components causally matter. That requires repair experiments.