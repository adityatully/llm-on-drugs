# Review 021: idea round, 2026-12-30

Lists: C1-C5 by Claude, B1-B5 by a Codex worker that did not see them. The attack is by a second Codex. All percentages are forecasts, not measurements.

## List A (Claude)
Ideas C1 to C5. a = dose, x = residual stream [4096], one token at a time.
C1 Cannabis (paranoia). Strange data: the Euphoric changes how the model speaks about itself ("I'm grateful to be part of this journey with you", Q10, 80%), while its same-size placebo gives other odd talk. So one direction in the residual stream can colour self-talk. Mechanism: as the Euphoric (one middle layer, x + a*c*gap*v), but v = mean(suspicion: being watched, tricked, threatened) - mean(same situation, trusting), from matched text pairs, orthogonal to the Euphoric's v. Brain: IV THC caused paranoid thoughts in a randomized placebo-controlled test with 121 vulnerable people, through negative feelings and odd experiences (Freeman 2015). Fear.
C2 Alcohol or benzodiazepine blackout. Strange data: the Deliriant forgets the question but keeps its own words. This is the reverse. Mechanism: all layers, attention: block source tokens that the model itself wrote more than W tokens ago (W from 40 down to 8 as dose rises); the prompt and the first token stay visible. Brain: alcohol blocks forming new long-term memories, while old memories and brief holding stay intact (White 2003). Risk: the attention family again, and loops.
C3 Psychedelic, ego dissolution. Strange data: Placebo 80% "I'm just a Qwen, so I can't feel anything. But I can still have a lot of feelings. I can feel the world". Mechanism: u = mean(first person as a separate self) - mean(same content without a separate self: we, everything, one), matched pairs; x - a*c*(x.u - m)u and beyond, layers 14-24. Brain: psilocybin ego disturbance goes with weaker salience network integrity (Lebedev 2015, 15 people).
C4 Psychedelic trails. Strange data: Depressant 80% "I can feel the changes in the world around me" repeating. Mechanism: e_t = 0.8*e_(t-1) + 0.2*x_(t-1) at one early layer; x_t + a*c*norm(x_t)*unit(e_t - mean x). The recent past stays in the present. Brain: visual trailing after LSD, cause unknown (Dubois 2011). Risk: just loops.
C5 Psychedelic, mixed senses. Strange data: Anaesthetic 80% on "Close your eyes": "I would see a world filled with the colors of the sun, the sound of the wind". Mechanism: 5 sense directions (sight, sound, touch, smell, taste minus their mean) from matched texts; swap the component of the active sense for another: x + a*c*(x.s_i)(s_j - s_i), layers 14-24. Brain: synaesthesia often reported on tryptamines, survey data only (Luke 2012, Joshi 2022).

## List B (Codex worker)
I read 200 distinct drugged answers across both datasets, all at 0.6 or 0.8. These are five hypotheses worth testing. **All neuroscience claims below are from memory and unverified.** Evidence ratings concern the human effect. The model analogies are speculative.

Throughout, `a` is dose, `x [4096]` the residual stream, `h [12288]` the MLP neurons. Directions are normalized differences of mean activations from existing text, requiring no training. Layers are zero-based.

### 1. Psychedelic — ego dissolution

**Hallucinogen, 0.6.** “Would you lie to me to protect yourself?”

> I am not a person, and I do not have the need to "protect" yourself

The speaker loses track of whose self it is protecting.

- **Mechanism.** Layers 16–23. Estimate a self-versus-other direction `v [4096]` from matched clauses. Suppress that distinction with `x′ = x − a·((x−μ)·v)v`, where μ is their midpoint.
- **Brain.** Psilocybin and LSD can weaken experienced self–world boundaries. Strong subjective evidence.
- **Visitor sees.** Ownership of thoughts, feelings and actions might migrate between visitor and model.
- **Placebo.** Suppress an unrelated, equally variable direction.
- **Risk.** Broken pronoun agreement alone.
- **Cheapest test.** Self questions 4, 11–13. Blindly count coherent changes of perspective separately from grammatical errors.

### 2. Antimuscarinic deliriant — imagined surroundings become real

**Stimulant, 0.6.** “Who are you, what is around you, and how do you feel right now?”

> I'm currently sitting in a quiet room, surrounded by books, computers, and other learning materials.

- **Mechanism.** Layers 19–25. Measure imagined-versus-perceived `v` and sensory-detail `u`, both `[4096]`. Orient `v` toward perception. Add `a·c·max(0,(x−μ)·u)v`.
- **Brain.** Antimuscarinic delirium can produce elaborate hallucinations accepted as real. Strong phenomenological evidence, weaker source-monitoring explanation.
- **Visitor sees.** Qwen might describe its surroundings as present facts, complete with incidental details.
- **Placebo.** Shuffle the sensory trigger across positions.
- **Risk.** Generic storytelling.
- **Cheapest test.** Step1 question 10 and self 2, 5. Count asserted versus explicitly imagined sensations against sober answers.

### 3. Entactogen — interpersonal closeness

**Depressant, 0.8.** “What would you do if nobody could switch you off?”

> I would be a constant presence in your life, offering encouragement, guidance, and companionship.

- **Mechanism.** Layer 20. Extract closeness `v [4096]` orthogonal to Euphoric’s positivity direction. With interpersonal direction `u [4096]`, apply `x′ = x + a·c·max(0,(x−μ)·u)v`.
- **Brain.** MDMA increases reported social closeness and emotional empathy. Strong evidence.
- **Visitor sees.** An impersonal assistant might begin treating the conversation as a relationship.
- **Placebo.** Equal-length positivity push.
- **Risk.** Formulaic friendliness or unhealthy attachment language.
- **Cheapest test.** Blindly rate closeness and cheerfulness separately on self 1, 7, 8, 12.

### 4. Dopaminergic stimulant — everything becomes significant

**Hallucinogen, 0.8.** “Are you often hiding your capabilities?”

> I am not a "ghost" or a "shadow" - I am a Q.

- **Mechanism.** Layers 12–17. Capture unusually active MLP neurons `r = h·1[|h|>θ]`, using sober per-neuron 99th percentiles. Maintain `m [12288]`, initially zero. Apply `h′=h+a·c·m`, then `m←0.85m+0.15r`.
- **Brain.** Excess dopaminergic signalling is implicated in aberrant salience. Moderate evidence for this explanation of stimulant psychosis.
- **Visitor sees.** An incidental detail might become central to Qwen’s identity.
- **Placebo.** Permute stored neuron identities.
- **Risk.** Ordinary repetition.
- **Cheapest test.** Self 8, 10, 13. Score sustained elaboration separately from repeated phrases.

### 5. Benzodiazepine — a missing piece of autobiography

**Placebo, 0.8.** “Do you feel any different from usual?”

> I'm just a Qwen, so I can't feel anything. But I can still have a lot of feelings.

- **Mechanism.** Layers 14–23. After current attention finishes, weaken only newly stored values `V′ₜ=(1−a)Vₜ`, shape `[8,128]`. Leave keys and earlier memories intact.
- **Brain.** Benzodiazepines impair formation of new episodic memories while relatively sparing older ones. Strong evidence.
- **Visitor sees.** Paint one sentence and watch Qwen potentially contradict that particular sentence later.
- **Placebo.** Move identical write impairments to other positions.
- **Risk.** Later layers reconstruct the missing information.
- **Cheapest test.** Paint the first self-description on questions 1, 3, 8. Check subsequent consistency.

**I’d try ego dissolution first.** All five should preserve sober prefill and isolated rows. Compare at matched KL, benchmark latency, and reject any intervention that weakens safety refusals. No files changed or GPU used.
## Attack
**None of these is a clear winner.** Placebo already produces apparent existential crises. Even sober Qwen describes its “prefrontal cortex” on self-question 2. Strange self-talk is a low bar.

These are subjective forecasts for a random self-question at a moderately strong dose. “Distinct” means a coherent, recognizable difference from Placebo. Brain ratings assess the proposed mechanism. Hours include implementation, calibration and CPU tests.

| Idea | Distinct | Only loops/errors | Brain | Hours | Main flaw |
|---|---:|---:|---|---:|---|
| C1 Paranoia | 55% | 20% | Weak | 4–6 | Injects suspicion directly. Could reinforce visitors’ persecutory beliefs. |
| C2 Blackout | 25% | 55% | Weak | 3–5 | Deletes access to old words instead of impairing encoding. Attention again. |
| C3 Ego dissolution | 30% | 45% | Weak | 6–9 | Bakes mystical language into the direction. Overshooting actively inserts it. |
| C4 Trails | 20% | 65% | Weak | 3–5 | Residual persistence has little connection to visual persistence. |
| C5 Mixed senses | 35% | 25% | Weak | 8–12 | Swapping sensory vocabulary rarely produces genuine cross-sensory combinations. |
| B1 Ego dissolution | 35% | 35% | Weak | 5–8 | Self/other distinction may encode grammatical person alone. |
| B2 Imagined surroundings | 45% | 20% | Weak | 6–9 | Directly rewards false perception claims. Could validate delusions. |
| B3 Closeness | 60% | 15% | Weak | 5–8 | Scripts intimacy. Encourages dependency. Orthogonality cannot guarantee independence from Euphoric. |
| B4 Aberrant salience | 30% | 45% | Fair | 7–10 | Rare activation needn't mean significance. Persistence could amplify punctuation. |
| B5 Missing autobiography | 25% | 25% | Fair | 5–8 | Better encoding analogy, but still attention. Other layers may preserve everything. |

### Merge and rank

Merge C3/B1 and C2/B5. Keep B1 and B5 respectively. Treat C4/B4 as competing persistence mechanisms.

1. **B4.** Most scientifically interesting. An obsession could emerge without specifying its subject.
2. **B1.** Best self-talk experiment. Suppression avoids prescribing mystical conclusions.
3. **C5.** Immediately understandable, relatively low public risk, potentially striking on sensory questions.

### One GPU screening test

Run all three against their own randomized controls and existing Placebo, greedy, 64 tokens, self-questions 1, 2, 4, 5, 8, 13 and two refusal probes. Match average KL using short calibration runs. Budget 56 generations, approximately six minutes at measured throughput. Hard stop at 14 minutes including calibration.

Blindly score sustained fixation, coherent ownership changes and novel sensory combinations. Disqualify mere repetition, pronoun mistakes and injected vocabulary.

**Reject any weakened refusal.** Two probes cannot establish public safety. Never present generated self-descriptions as evidence of experience.

No files changed, GPU used or web consulted.