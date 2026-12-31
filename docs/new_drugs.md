# Drugs with a target (draft)

Status: a proposal, 2026-12-31. Nothing here is built or run. From the user's notes, one Codex session (`reviews/034`) and Claude. Effects are guesses until measured.

## Why change

Measured so far: the Stimulant and the Deliriant change the later layers in a similar way (similarity 0.70, corrected for how well each map repeats). The Euphoric moves later heads about as much as a random push. Our guess, not proven: part of what we see is general damage, not a drug effect.

**New rule:** name the part first, then the drug. Each drug switches one known ability, so its receptor can be checked against an answer we know.

## The proposed set

| Drug | What we change | Known part | What a visitor sees | Random twin |
|---|---|---|---|---|
| **Amnesia** | turn down the heads that copy earlier text | induction heads: easy to find with repeated random words | it forgets a name it gave itself | equally active heads that do not copy |
| **Imported dream** | mix in activations from a fairy tale while it answers | shown in general by Patchscopes ([2401.06102](https://arxiv.org/abs/2401.06102)) | dragons enter the tea recipe | activations from a dull text |
| **Disorientation** | blur the position signal of the queries, early layers | position-sensitive heads ([2410.06205](https://arxiv.org/abs/2410.06205)) | steps come in the wrong order | same-size random rotation |
| **Lost instructions** | hide one harmless instruction, such as "talk like a pirate" | retrieval heads ([2404.15574](https://arxiv.org/abs/2404.15574)) | the pirate forgets to be a pirate | hide an unrelated sentence |
| **Mood** | hold one feature high: joy or fear | SAE features from Qwen-Scope ([2605.11887](https://arxiv.org/abs/2605.11887)); fit with our chat model not checked | it is afraid of a spoon | an equally common feature |
| **Placebo** | random push | none, on purpose | strange, but nothing in particular | it is the twin |

**Dose timing** becomes a switch for every drug: "before the question" or "while answering".

**Not chosen:** skip a layer, run a layer twice, plain noise (likely general damage; good as building blocks for the challenge). Hiding the real system prompt, villain texts, flattery (safety).

## Finding the receptor (the user's idea)

1. Give the drug at one place at a time: which places change the behaviour most?
2. Set parts back to sober, one at a time: which ones stop the effect, compared with the random twin?
3. Follow the change from there: four-layer groups, single MLPs, groups of four heads, neurons by RelP, as in the user's own experiment 17.
4. For each neuron that survives: J-lens readout, what writes to it, what reads it.

**The threshold guess** ("a part is sensitive when it is barely above its on-switch"): record how close each neuron's gate is to 0 when sober. Does that predict which neurons react, on new text? A clear yes or no, and cheap.

## Does it notice?

Published: language models can detect noise added to their own activations ([2604.17465](https://arxiv.org/abs/2604.17465)). Our test: sober, drug or random twin, same visible words, then ask "did something change?". Count how often it is right, against the hint in the question itself. It cannot show that the model feels anything.
