# What would count as a drug receptor?

A receptor should do three things.

1. **React.** Its output changes when the drug arrives.
2. **Carry the effect.** Restoring its sober output weakens the drug’s effect.
3. **Show selectivity.** The same repair helps less against equally disruptive random pushes.

A part that passes only the first test is a responder. One that passes the first two may carry damage common to many drugs. Reserve *receptor* for all three. Test other drugs before calling it unique.

The existing results justify looking. Step 2 found distinctive change maps, although Euphoric ranked second among eight at equal KL. Step 3 found that repairing individual parts removed a median 8% of KL at 60% dose. Whole layers removed 51%. Both were selected on the test text.

**Propagation needs its own experiment.** When every layer receives another dose, a bright late layer could simply be receiving another injection. Measure incoming change as `‖drug − shadow − local push‖ / typical norm`. Then inject at one layer alone and follow the consequences. Keep the full drug as a separate test.

# Experiment plan

Reuse Experiment 17’s progression from groups to parts to neurons. Use eager attention, greedy decoding, 60% page dose and 32 fixed sober tokens. Start every comparison from the same sober prompt cache.

**Score.** Let `K` be mean next-token KL(sober ‖ drug). Repair score `R = 1 − K_repaired/K`. Keep negative scores. Exclude `K < 0.05`. Compute in fp32. This measures restored predictions. Check actual answers separately.

**Controls.** Replay each measured push with four random signed permutations. Match length first, then separately match KL within 1.5×. Check actual lengths after rounding. Reuse Step 2’s seven twins where available.

**Proposed pass rule.** Select candidates on questions 4, 7 and 9. Freeze them. Require median repair of at least 10% and a ten percentage point advantage over median matched controls on six of seven remaining questions. Treat this as a screening rule. Confirm survivors on fresh questions.

Layer numbers below are zero-based.

| Drug | Experiment |
|---|---|
| Stimulant | Separate attention gain from MLP gain, then combine them. Strength 0.39. Pulse layers 6, 18 and 30 separately. Match each head `[128]` and MLP output `[4096]` independently. |
| Deliriant | Apply the score penalty `11a` to user tokens and `2.75a` to earlier own tokens in `[32,n]`. Pulse the same layers. Track attention to user, own and first tokens. Test paired fact recall. |
| Hallucinogen | Pulse residual `[4096]` after layers 24, 29 and 34. Compare the top-50 rule at `T=25` against random pushes, `k=0` and shuffled similarities. Require an advantage over flattening before claiming semantic selectivity. |
| Euphoric | Push after layer 18 using the calibrated vector and `c0=20`. Trace layers 19–35. Compare positive, negative and neutral prompts against random directions. |
| Placebo | Repeat Euphoric’s location and size rule with several fixed random directions. Measure how often unrelated seeds pass the receptor screen. This estimates false discoveries. |

**Tracing.** Repair four-layer groups, then individual MLPs and groups of four heads sharing keys and values, before `o_proj` `[32,128]`. Rank neurons `[12288]` with RelP. Verify ranked sets and individual finalists by real repairs against equal-size random sets.

For an edge, replace only the sender’s contribution to the receiver’s input with its sober contribution. Recompute the receiver. Measure its activation and output KL. Test both incoming and outgoing edges. Draw only confirmed edges.

**Checks.** Zero dose gives zero change. A planted toy circuit identifies its known path. Repairing all 1,188 parts restores sober scores for internal drugs. Residual injections can survive this repair.

**GPU budget.** The measured A5000 speed implies roughly 2.6–3.4 seconds per 32-token, three-row replay. Budget 30–60 minutes per drug for 600–1,000 such batches. Benchmark larger batches first. Price RelP and J-lens separately before expanding.

# Four page views

| View | Measurement and claim boundary |
|---|---|
| Injection | Actual push norms. “We changed these parts.” Cannot establish importance. |
| Spread | Incoming change `[36,33]` and isolated pulses. “Change reached here.” Cannot establish necessity. |
| Circuit | Held-out repair scores, controls and edge tests. “These parts carried this much effect.” Cannot establish the complete circuit. |
| Neuron | Firing, repair, tested writers and readers. Show `W_U RMSNorm(Jₗ Δhⱼ W_down[:,j])` token rankings. Estimate the `[4096,4096]` average Jacobian’s action only along shortlisted directions, including future positions. Readouts suggest consequences. They cannot establish meaning. |

# Smallest first run

**Euphoric, layer 23.** Its saved repairs removed 92%, 68% and 55% on the three discovery questions. Test its 33 parts together on the other seven questions against four matched random pushes. Reuse saved KL scales if available. Allow 3–15 GPU minutes. If it passes, split heads from MLPs. If it fails, investigate shared damage before funding neuron tracing.

No files changed. No model run.