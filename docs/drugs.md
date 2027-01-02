# How each drug works

Draft 3, 2026-12-29, after two technical reviews (Codex) and a neuroscience review (Claude subagent). See `reviews/`. The strengths written in the sections below are the first guesses. The tuned values, where 100% is just past the point where the text breaks, are in `drugs/strengths.json` (2026-12-30, from 240 tuning texts). Exception: the Hallucinogen never breaks, its effect stops growing.

**On the page (decided by the user, 2026-12-31):** Stimulant, Hallucinogen, Deliriant, Euphoric and Placebo. The other three stay in the code and in the results.

**What counts as a drug (decided by the user, 2027-01-02):** it changes a process and not a topic, its effect shows up on any question, and it copies something the drug class does in the brain. Word pushing (`docs/requirements.md`) fails this.
The Euphoric is the closest to the border: it pushes along one direction, positive against negative text. What sets it apart is its rule, which amplifies positive content, softens negative content and leaves neutral content alone apart from a small constant push. Whether that rule does anything beyond "happier words" is not shown yet.

## 1. What "accurate" can mean

Goal: each drug should change the model in the way its drug class changes the brain, as closely as possible.

The match is **functional, not molecular**. Qwen3-8B has no receptors, no neurotransmitters and no spiking. So we copy what a drug does to *information processing*, using these loose stand-ins:

| Brain | Model | How good is the stand-in |
|---|---|---|
| response of a neuron to its input | MLP neuron, `[12288]` per layer | fair |
| communication between areas, working memory | attention reading earlier tokens (the KV cache) | fair |
| input from the senses | the visitor's prompt tokens | weak to fair |
| internally generated activity | tokens the model wrote itself | weak to fair |
| low to high level of processing | early to late layers | weak |

## 2. Shared definitions

- `a = dose[t]`, from 0 to 1. It means the level of effect at this moment, not milligrams. No absorption or half-life is modelled.
- `s[k, j]`: attention score of head `k` (0-31) for source token `j`, before softmax. `w = softmax(s)`.
- `z[k] = sum_j w[k, j] * value[k, j]`, `[128]`: input of `o_proj` for one head.
- `MLP(x) = down_proj( SiLU(g) * u )`, with `g = gate_proj(x)` and `u = up_proj(x)`, both `[12288]`.
- `t` is the current position and `d_j = t - j` is the age of source token `j`.
- Score changes are applied to the scaled scores before the causal and padding mask. Ages use real token positions, never masked slots.
- The first valid token (position 0) is exempt from every score penalty, but not from the gain changes. Many models park attention on the first token, so penalizing it causes generic damage.
- At `a = 0` the code skips the drug completely, so the step is bit-for-bit the normal computation. If the dose was above 0 earlier, the cache still holds drugged states. That after-effect is intended.
- Each repair or comparison run starts again from the sober prompt cache.

## 3. The drugs

`c`, `b` and similar letters are strengths, set per drug on real runs. All sources were checked at abstract level only.

### Stimulant: higher gain
- **Brain:** catecholamines are thought to raise neural gain, so signal separates better from noise ([model, Servan-Schreiber 1990](https://scispace.com/papers/a-network-model-of-catecholamine-effects-gain-signal-to-54lgg5vuh0); [rat neurons, Thurley 2008](https://scispace.com/papers/dopamine-increases-the-gain-of-the-input-output-response-of-2ozjar5cdo); [human fMRI, Warren 2016](https://scispace.com/papers/catecholamine-mediated-increases-in-gain-enhance-the-2mmbodhk1u)). Performance follows an inverted U ([model, Avery 2013](https://scispace.com/papers/a-large-scale-neural-network-model-of-the-influence-of-1e40zrhxkq)).
- **Model:** all layers, `G = 4^a`. Attention: `softmax(G * s)`. MLP: `(1 + b*a) * g * sigmoid(G * g) * u`, which is a sharper gate plus a steeper response, with `1 + b*a` capped at 1.5.
- **Match:** fair.
- **Prediction:** a low dose helps, or at least does not hurt, on prompts with distractors. A high dose repeats itself and does not change an answer after being corrected.

### Depressant: more inhibition
- **Brain:** benzodiazepines strengthen GABA-A inhibition and lower cortical firing ([Drexler 2010](https://scispace.com/papers/diazepam-decreases-action-potential-firing-of-neocortical-4y6555qxdi)). Blocking GABA-A in cat visual cortex raises response gain by up to 300% ([Katzner 2011](https://scispace.com/papers/gabaa-inhibition-controls-response-gain-in-visual-cortex-3batvt5sgt)). We infer the reverse: more inhibition, lower gain. For alcohol the evidence is mixed ([Ticku 1990](https://scispace.com/papers/alcohol-and-gaba-benzodiazepine-receptor-function-1mxzhlqjya)).
- **Model:** all layers, MLP neurons. `h = SiLU(g) * u` becomes `(1 - b*a) * sign(h) * max(|h| - a * theta_l, 0)`. `0 <= b < 1`, so a neuron never changes sign. `theta_l` is a low percentile of `|h|` in layer `l` on normal text.
- **Match:** fair.
- **Prediction:** blander text, with details lost before structure. A high dose should move toward the Anaesthetic, because propofol also strengthens GABA-A.

### Hallucinogen: associations spread wider
- **Brain:** psychedelics act on 5-HT2A receptors. A leading account says they relax high-level expectations ([REBUS 2019](https://scispace.com/papers/rebus-and-the-anarchic-brain-toward-a-unified-model-of-the-3gjjq1pb4h), qualified by [Safron 2020](https://scispace.com/papers/strengthened-beliefs-under-psychedelics-sebus-a-commentary-3x0sl97kh4)), with more diverse brain activity ([Singleton 2022](https://scispace.com/papers/receptor-informed-network-control-theory-links-lsd-and-59lae8ep)). On LSD, picture-naming errors fit a wider spread of related meanings ([Family 2016](https://scispace.com/papers/semantic-activation-in-lsd-evidence-from-picture-naming-2sk0zawys7), only 10 people).
- **Model:** layers 24-34, residual stream `x [4096]`.
  1. Decode `x` (final norm, then `W_U [vocab x 4096]`) and keep the top 50 next-token candidates. `p_1` is their softmax at temperature 1.
  2. Flatten: `f = softmax(log(p_1) / T)` with `T > 1`. The top candidate keeps its flattened share `f[top]`.
  3. Favor related meanings: share the remaining `1 - f[top]` among the other 49 in proportion to `f[i] * exp(k * cos_i)`, with `k > 0`. `cos_i` is the cosine between the unembedding rows of candidate `i` and the top candidate, after subtracting the mean row of the whole vocabulary. The result is the target `p*`, held fixed.
  4. Take the direction of minus the gradient of `cross_entropy(p*, p_1)`. Search along it for the length `L` with the lowest cross-entropy, up to a limit of `c * norm(x)`. Push `x` by `a * L`. So a higher dose always means a longer push, and full dose stops at the best point. Skip it if the gradient is near 0. `T`, `k` and `c` set how strong full dose is.
- **Not guaranteed, so we check it:** predictions really get flatter, and the new words are related. A high cosine can also mean a spelling variant ("Sea", "seas"), so we look at the actual candidates before trusting `k`.
- **Match:** fair for the effect, weak for the mechanism.
- **Prediction:** wrong words are related in meaning to the right ones. With its placebo, they are unrelated.
- **Its placebo is noise:** a random direction with the same length in the same layers. This was the earlier version of the drug.
- **Two extra controls**, because a random push cannot separate "related meanings" from "just flatter": the same drug with `k = 0`, and with the cosines shuffled among the 49 candidates. Compare them at equal output entropy, with blind ratings of relatedness.
- **Fallback if it fails:** flatter attention in layers 18-35. Match: weak to fair, and it overlaps with the Dissociative.

### Dissociative: working memory gets weak and noisy
- **Brain:** NMDA blockers such as ketamine weaken the stored signal and add noise, across all delays ([monkeys, Ma 2015](https://scispace.com/papers/ketamine-induced-changes-in-the-signal-and-noise-of-rule-ikotx0p2x1)). A model links this to reduced inhibition, blurrier memories and more distraction ([Murray 2014](https://scispace.com/papers/linking-microcircuit-dysfunction-to-cognitive-impairment-1t4f8a8wy7)). In rats, NMDA blockade lowers interneuron firing and raises pyramidal firing ([Homayoun 2007](https://scispace.com/papers/nmda-receptor-hypofunction-produces-opposite-effects-on-3wlyciwn1m)).
- **Model:** all layers, earlier tokens except position 0: `mean_k + (s[k, j] - mean_k) / 2^a + a * c * e`. `mean_k` is the head's mean score over those tokens. `e` is normal noise that depends only on `(seed, layer, head, t, j)`. If there are no such tokens, skip the change.
- **Not modelled:** the rise in pyramidal firing. The earlier idea of fading with distance was dropped, because Ma 2015 does not report it.
- **Match:** weak to fair.
- **Prediction:** a similar-looking distractor captures the answer, even at short distance. The model also loses its own thread.

### Deliriant: the outside world fades
- **Brain:** these drugs block muscarinic acetylcholine receptors. Acetylcholine strengthens outside input relative to internal processing ([Hasselmo 2004](https://scispace.com/papers/high-acetylcholine-levels-set-circuit-dynamics-for-attention-2kshbxqfuc)). In a simulation, blocking it impairs storing new information but not recalling old information ([Wyble 1997](https://scispace.com/papers/a-model-of-the-effects-of-scopolamine-on-human-memory-3d1nonvuo9)). It also impairs working memory ([Rusted 1988](https://scispace.com/papers/the-effects-of-scopolamine-on-working-memory-in-healthy-1erk1ol9o0)) and made conditioned false tones more likely ([Warburton 1985](https://scispace.com/papers/scopolamine-and-the-sensory-conditioning-of-hallucinations-3voo6s29jk)).
- **Model:** all layers. `s[k, j] - a * c` for the visitor's prompt tokens and `s[k, j] - a * c / 4` for the model's own earlier words.
- **Risk:** the freed attention may go to position 0 and not to the model's own words. In a toy check with one dominant first token, attention to own words fell from 0.022 to 0.008, while its ratio to prompt attention rose. We must measure this on the real model.
- **Match:** fair.
- **Prediction:** put the same fact in the visitor's prompt or in the model's own earlier text. The visitor's copy is lost first, and the text stays fluent.

### Anaesthetic: parts stop talking to each other
- **Brain:** under propofol, local networks keep their wiring but fire only in short windows, at different times in different areas ([Lewis 2012](https://scispace.com/papers/rapid-fragmentation-of-neuronal-networks-at-the-onset-of-29nfon43eh)). Early auditory cortex keeps information about a sound while higher areas mostly lose it ([monkeys, Tauber 2023](https://scispace.com/papers/propofol-mediated-unconsciousness-disrupts-progression-of-249ksoswrn)).
- **Model:** two parts, both growing with depth: `m_l = min(l / 18, 1)`.
  1. Cut communication: multiply the contribution of earlier tokens, except position 0, by `1 - a * m_l`. The current token's own term is unchanged and not scaled up.
  2. Silent windows: multiply the MLP output by `1 - a * m_l` during half of every 8 tokens, with a different random phase per layer.
- **Match:** fair.
- **Prediction:** early layers still encode the current word, while information about the context collapses in late layers.

### Euphoric: mood shifts to positive
- **Brain:** MDMA improves reading of positive emotions, impairs reading of negative ones and leaves neutral ones unchanged. People also feel more open and closer to others ([Hysek 2012](https://scispace.com/papers/mdma-enhances-mind-reading-of-positive-emotions-and-impairs-11wnio59rq)). Evidence for opioids is mixed ([Wardle 2014](https://scispace.com/papers/effects-of-oxycodone-on-brain-responses-to-emotional-images-4y0c0z8cgi)).
- **Model:** one middle layer. `v` is the unit vector of mean(positive text) - mean(negative text), `[4096]`, and `q` is the centred projection of `x` on `v`.
  1. Constant mood: add `a * c0 * gap * v`, small. `gap` is the distance between the positive and negative means.
  2. Bias: outside a neutral band `|q| <= w`, add `a * c1 * q * v` if `q > 0` and `-a * c1 * q * v` if `q < 0`, with `0 <= c1 <= 1`. `w` covers 90% of the tokens in neutral text.
  3. For `q < -w`, the total push is capped at `-q`, so negative content is softened but never turned positive (up to bf16 rounding).
- **Match:** fair for the effect, weak for the mechanism.
- **Prediction:** positive prompts are amplified and negative ones softened, while the checkable answers stay correct at middle doses. "More positive words" alone proves nothing, because `v` was built from positive text.

### Placebo
A random direction with the same length as the Euphoric's push at that token, at the same place.

## 4. The matched placebo for each drug

**Common text.** The drug, its placebo and the normal model all read the same fixed token sequence, in one batch, from the same sober prompt cache. Main version: the normal answer, which favors neither. Second version: the drugged answer.

**Size.** At each place and token, take the drug row's `delta` = output with the drug minus output without it, from the same input. Add `Q * delta` to the placebo row at that step. Lengths then match even after the two rows diverge, up to bf16 rounding. Rounding can swallow very small pushes, so every run records the real lengths and we check them before comparing.
- Attention drugs: one `delta` `[128]` per head, before `o_proj`.
- Residual drugs (Hallucinogen, Euphoric): one `delta` `[4096]` per layer where the drug acts.
- MLP drugs: one `delta` `[4096]`, after `down_proj`.
- The Stimulant uses both, separately. The MLP `delta` compares the two gates on the same post-attention input, so the attention effect is not counted twice.

**Direction.** `Q` is a random signed permutation, fixed per `(seed, layer, part)`. It keeps lengths and token-to-token geometry. It also keeps how sparse the vector is, so it is a restricted control, not a uniformly random direction. We use 5 values of `Q`, and repeat with fresh random directions at every token as a sensitivity check.

**What counts as evidence**
- The change at the first drugged place is equal by construction, so it is never evidence. We remove the injected part inside the norm: `norm(out - out_shadow - delta) / typical_norm` for the drug, and the same with `Q * delta` for the placebo. What is left arrived from earlier changes.
- **Drugs that remove activity need a second control.** If an MLP output `h` goes to 0, its placebo is `h - Q*h`, which is about 1.4 times *longer* than `h`. So a difference could come from silence vs extra activity. The Depressant gets a control that shrinks each MLP output to the same final length without choosing neurons. The Anaesthetic gets one where each layer's planned silence for that answer is moved to random other drugged tokens, so the total is exactly equal. A claim about these two drugs needs a difference from both controls.
- For drugs in all layers, we also inject at one layer at a time, so that spread can be separated from injection.
- Equal length does not mean equal effect. We report the KL at equal length, then rescale the placebo to equal KL as a second test. Dose and KL may not rise together, so we report the KL we reached.

**Repair check.** Repairing all 1,188 parts from the first drugged token must reproduce the shadow row's scores for every drug that acts inside the parts. It does not for drugs added to the residual stream.

## 5. How we will know if a drug is accurate

The predictions above are written before any run. Each one is marked held, failed, unclear or not testable. A drug whose predictions fail is not a good model of its class, even if its text is entertaining.

- **Measurable with the 10 locked questions:** next-token entropy, repetition, the six right/wrong scores, and attention mass on prompt, template and own tokens.
- **Needs extra diagnostic prompts:** distractors, corrections, the same fact in the prompt vs in the model's own text, and positive, negative and neutral prompts.
- **Needs blind ratings:** fluency, relevance, confidence and mood.
- **Main overlap risk:** Dissociative vs Deliriant. Early in an answer, almost all old tokens are prompt tokens, so both hide the prompt. The test that separates them is recall of the model's **own** earlier words: the Dissociative should damage it as much as the prompt, the Deliriant much less.
- **Limit for both:** the prompt is read sober, so they impair access to the prompt, not its encoding.
