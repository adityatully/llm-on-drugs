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

## Amnesia in detail (draft, not agreed, not built)

**Question to the visitor's eye:** "My name is Priya and my dog is called Biscuit. Write my dog a short goodnight message from me." Sober, both names must be right. Guess (3): on the drug the message stays fluent, but the names go wrong.

1. **Find the heads.** Text: 50 random tokens, then the same 50 again. For each head, how much attention goes from a token in the second copy to the token *after* its first copy? Result `copy_score [36, 32]`. Average over several random texts, and check that the top heads stay the same on new ones.
2. **The drug.** For the top heads: `z_head [128] x (1 - dose)`, the head's output before `o_proj`. All other parts are untouched.
3. **The twin.** The same number of heads, in the same layers, with a similar output size and a low copy score, turned down in the same way.
4. **Check the drug first.** On new repeated random text, the model must lose its ability to continue the copy, and the twin must keep it. If not, stop.
5. **Then the effect.** 20 short prompts with names, scored by exact match, drug against twin at every dose. If the twin forgets as many names, it is damage and not amnesia, and we drop the name.

**Main risk:** other heads may take over the copying, so a few heads may not be enough. The dose could then also set how many heads are turned down.
**Brain match:** loose. Copying from the context resembles recall of a recent event, but a head is not a hippocampus. Find and read the published comparison before we claim more.

## A first task everybody can check

Recorded in step 1 at 80% (clearest case for each drug, chosen by hand): Stimulant slips once in the countdown (32, 30, 27), Hallucinogen melts planet names ("Jupyter (Jovis)"), Deliriant answers with 1 to 10, Euphoric goes round in circles after Saturn, Placebo loses the steps of 3. Proposal: open each drug on such a task with the wrong parts marked, then lead to the questions about itself. The Placebo fails too, so a slip alone does not show a drug-specific effect.
