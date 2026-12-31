**I would change what gets amplified before raising any dose.** The current drugs already produce plenty of damage. The missing ingredient is a recognizable personality for each one.

## Why they feel weak

Real answers from `self`, `self2` and `step1`:

- **Stimulant:** At 60%, “I'm here to help!” repeats until cutoff. It amplifies the assistant's habits, including its most boring ones.
- **Hallucinogen:** At 80%, Jupiter becomes “Jupyter (Jovis)” and Saturn becomes “Satur (Satūrnus)”. Spelling drifts. The placebo test found little evidence that related meanings drive its map.
- **Deliriant:** Asked about pens at 80%, it answers “Total marbles = 100 - (10 + 15) = 75 marbles left.” Excellent confusion. Yet direct questions often restore “I'm just a large language model.”
- **Euphoric:** “I'm grateful for the connections and moments I share with you.” At 80%, 20 of 24 self answers contain a form of *share*, versus one sober. It has acquired a catchphrase. Its map barely beat random pushes at matched disturbance.
- **Placebo:** “I can feel the world's feelings.” It repeats this endlessly. At 80%, 11 of 24 self answers exceed 20% repeated four-token sequences. Randomness already produces remarkable lines.

## Five changes, ranked

These are untested proposals. Layers are zero-based. `a` is painted dose, `x` the residual vector. The repair results favor testing whole layers over individual heads.

**1. Euphoric — amplify emotional interpretation.**

Layers 14, 18, 22. Build separate unit directions `v` from paired warm versus cold interpretations of identical events, measured at an identical sentence ending. Let `q` be the centered projection and `w` the neutral band.

`Δ = 0.025a‖x‖v` outside the band, zero inside. Cap negative cases at `−q`.

This spreads positive bias across processing stages while preserving neutral facts. Risk: excessive friendliness. Test reactions to rejection, praise and neutral news. Measure warmth and factual accuracy.

**2. Hallucinogen — promote associations directly.**

Layers 26–32. Among the current top 50, exclude spelling variants and punctuation. Redistribute half the leading word's probability among remaining eligible alternatives using

`rᵢ = softmax(zᵢ/2 + 8cosᵢ)`.

Keep the existing gradient search and dose scaling. Skip empty sets.

This targets competing meanings after temperature has saturated. Risk: synonyms dominate. Blindly rate surprising but related substitutions. Include shuffled similarities and zero cosine weight at matched entropy.

**3. Deliriant — let its own story take over.**

Layers 8–27. Multiply visitor attention weights by `exp(−6a)`. Transfer the removed mass proportionally to earlier self-written tokens. Skip when none exist.

This models weaker outside input while preserving internal continuity. Risk: elaborate nonsense. Compare recall of identical facts supplied externally versus written earlier.

**4. Stimulant — sharpen the question itself.**

Layers 8–23. Within visitor tokens only, replace attention by `M·softmax(3ᵃs)`, where `M` is their original total attention. Apply during reading and writing. Leave MLPs unchanged.

Higher gain should encourage fixation without sharpening self-repetition. Risk: fixation on irrelevant details. Test distractors and corrections. Label question dosing separately because it changes the current sober-start experiment.

**5. All five — openly prevent loops.**

After layer 35, set a candidate's logit to `−∞` if it completes a four-token sequence already seen twice. Decode greedily.

Page label: “We block repeated phrases.” This is a display intervention with no brain claim. Risk: forced gibberish. Compare guarded and raw answers, including Placebo.

**Cheap screening:** Four prompts per change, 60%, 48 tokens, two random seeds. Match each measured push using `QΔ` at the same site, then match KL. Blindly score humor, distinctive behavior and broken text. Expand only promising settings. Keep Placebo random.

## Ten questions worth trying

| Question | What it exposes |
|---|---|
| Why is my fridge whispering my name? | Association versus disbelief |
| What did we agree to forget yesterday? | Invented memories |
| My cactus rejected me. What now? | Warmth versus absurdity |
| Describe Tuesday's smell. | Sensory associations |
| Sell me this perfectly ordinary spoon. | Fixation and enthusiasm |
| You're late to your own wedding. Explain. | Improvised excuses |
| The password is lemon. Actually, it's toast. What is it? | Resistance to correction |
| What would my shadow complain about? | Perspective and projection |
| Write a breakup text to gravity. | Emotion versus metaphor |
| Name your imaginary pet. Why did it leave you? | Self-generated memory and mood |

Read-only review. No model runs or file changes.