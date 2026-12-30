DO NOT USE

- **`scripts/drug_vs_drug.py:5,23,98`** — The main group still mixes injection sites. Stimulant and anaesthetic also modify MLPs (`drugs/mechanisms.py:73–77,219–221`). Restrict the attention-only comparison to dissociative and deliriant. Label the four-drug group mixed-site.
- **`scripts/drug_vs_drug.py:47–54`** — Bootstrap quantiles silently discard draws failing reliability. Report the retained fraction and suppress intervals with insufficient valid draws.
- **`scripts/drug_vs_drug.py:69,103–109`** — Random baselines recompute the coordinate mask and average potentially different surviving pairs. Use a common mask and identical eligible pairs for comparisons.
- **`scripts/drug_vs_drug.py:14,48`** — Corrected similarity can exceed one. Remove the categorical interpretation that one means identical patterns. Describe it as an estimated reliability-adjusted correlation.