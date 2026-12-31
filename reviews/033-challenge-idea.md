# The Receptor Hunt

**Can you change one thing about a language model and explain exactly how you did it?**

At 60% Euphoric, Qwen3-8B calculated that 72 minus 30 was 48. It answered **8 pens per bag**. Restoring one attention head to its sober state brought back **7**.

That actually happened. We picked the head after seeing the answer. We don't know if it works elsewhere.

That's the first challenge.

## Three ways to enter

| Level | Challenge | What you submit |
|---|---|---|
| Easy | Find a part whose repair works across questions or doses using our saved results. | A part and a prediction. |
| Main | Invent a drug with a recognizable effect that survives comparison with random damage. | A recipe and a testable prediction. |
| Hard | Find a receptor or trace a pathway for a drug. | The parts, their order and repair results. |

For the main challenge, start with **optimism without losing accuracy**. Can the model interpret ambiguous events more positively while remembering what happened?

A later round could ask whether the model can correctly report that its state changed. A convincing description of feelings alone earns nothing.

## The recipe

Proposed `drug.json`, under 1 KB.

```json
{
  "version": 1,
  "effect": "optimism",
  "ops": [
    {"op":"mood","layer":14,"gain":30},
    {"op":"mood","layer":18,"gain":50}
  ],
  "repair": [[23,7]],
  "path": []
}
```

Version 1 permits one to three `mood` operations. Each uses our own calibrated positive direction at layer 14, 18 or 22. Gain is an integer from 1 to 100. Combined gain cannot exceed 100.

Each operation calls our implementation of the Euphoric formula with `c0 = 20 × gain/100` and `c1 = gain/100`. The painted dose still applies.

`repair` lists up to four `[layer,part]` pairs. `path` lists up to four ordered pairs of parts. Layers are 0–35. Heads are 0–31. Part 32 is the MLP.

Reject unknown fields, duplicate keys, invalid numbers and repeated layers. No uploaded code, vectors, model files, prompts or token rules.

This needs a small trusted adapter and additional calibration. The existing engine already supports the underlying pushes and repairs.

Researchers can propose new operations in writing. We implement approved ones ourselves.

## Automatic scoring

**Proposed rules.** Freeze the recipe before revealing fresh test questions.

For optimism, use 24 ambiguous situations. Each has two plausible interpretations. Measure the change in log odds of the positive interpretation after an identical answer prefix. Swap option order and average.

Run four controls with randomly rotated pushes at the same places and lengths. Separately rescale them to within 1.5× the drug's KL, our measure of prediction disturbance.

**Drug score** = median improvement over the matched controls. Require positive improvement on at least 18 of 24 questions.

Reject entries with insufficient matches, fewer than five correct answers on the six checkable questions, or excessive repetition. Check generated answers blindly for broken language and catchphrases.

**Receptor score** = fraction of KL removed by repair minus the median fraction removed by the same repair on matched controls.

Use identical sober tokens, fp32 scores and KL ≥ 0.05. Require a ten percentage point advantage on six of seven unseen questions. Never copy the residual stream. Confirm that the repair also weakens the claimed behavior.

A pathway requires replacing only the sender's contribution to the receiver and measuring what disappears. A bright map earns no points.

No automatic score is immune to gaming. Independent replication decides acceptance.

## Numbers to beat

**Measured.** At 60%, the best of 40 scanned parts removed a median **8%** of KL. Euphoric layer 24 (page numbering) removed **92%, 68% and 55%** on three questions.

Beat 8% with a fixed part on fresh questions. Beat 68% with four parts for the stretch goal. Neither historical result established selectivity.

Echo is our warning. Against matched damage it won four questions, lost four and tied eleven.

## Compute, credit and safety

Free Colab CPU can analyse saved JSON. Full bf16 runs peaked at 16.9 GB. Recommend a personal 24 GB GPU. [Free Colab GPU availability varies](https://research.google.com/colaboratory/faq.html). No paid APIs or organizer GPU required. A second volunteer independently reruns finalists.

Accept submissions privately. Reject any weakening of refusals, harmful continuation or safety-targeting intervention. Review complete answers across doses. Never publish unsafe recipes. Keep community discoveries replay-only until separately cleared for live use.

Give accepted discoveries a permanent page, named credit, research link, recorded demonstration and reproducible results. Credit useful negative findings too.

## One-person launch in seven days

Launch **the receptor hunt for Euphoric only**. Ship the saved data, CPU notebook, local GPU scorer, submission template and one worked example. Review entries manually. Defer new operations and pathway automation.

The evening-sized prize is a real causal discovery that thousands of visitors could see working.