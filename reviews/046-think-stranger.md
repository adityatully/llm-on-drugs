# The stranger

**The biggest problem is that the moment I become interested is the moment the page stops guiding me.**

I press the button. The AI speaks French. Beautiful. Now the most obvious thing to press is **Back to normal**.

You have designed the surprise much better than the investigation. The investigation is what makes this website worth remembering.

Keep the quiet themes. Keep the circuit. Give my curiosity somewhere to go.

## 1. Three first visits

These are predicted reactions from the pictures and implementation. Actual visitors may surprise us.

### The curious 17-year-old · Phone

| Time | What happens |
|---|---|
| 0–2s | “Evening? Paper?” Wonders whether this is a reading app. |
| 2–4s | Reads the autumn answer. Thinks this is another AI chatbot. |
| 4–6s | Presses the orange button because it looks inviting. |
| 6–9s | “Wait, why is it speaking French?” Reads the answer twice. This is the best moment. |
| 9–13s | Scrolls. Sees three circles called French. Assumes the AI has French buttons inside it. |
| 13–18s | Taps one. Reads unfamiliar words and numbers. Doesn't know what to do with them. |
| 18–23s | Returns to the top, switches it off and on. Leaves. |

**High confidence.** The phone circuit is 570px tall. The instruction for interacting with it comes *after* the drawing. Put the instruction before it.

Risk: too much guidance makes discovery feel like homework. Give one suggestion at a time.

### The tired designer · Desktop

| Time | What happens |
|---|---|
| 0–3s | Appreciates the typography, space and muted palette. Tries Paper. |
| 3–6s | Turns up the neuron. Enjoys the warmth and branching colors. |
| 6–10s | Follows the thickest branch. Wonders whether thickness, color or size means importance. |
| 10–15s | Presses Head 27. Eyes travel across three columns to assemble one explanation. |
| 15–20s | Sees “Hold the 53 later parts still.” Decides understanding this will take energy. Leaves. |

**Medium confidence.** The visual design earns attention. The information hierarchy spends it too quickly.

Risk: simplifying the circuit until it becomes decorative. Preserve the interesting geometry.

### The interpretability researcher · Desktop

| Time | What happens |
|---|---|
| 0–4s | Notices Qwen3-8B and 64 answers. Wants the intervention and evaluation protocol. |
| 4–8s | Turns up the neuron. Wonders how French was classified. |
| 8–15s | Opens J-lens. Notices the first connection is untested. Questions “Why French?” |
| 15–25s | Expands all 59 parts. Looks for how the seven were selected and what edge width measures. |
| 25–40s | Runs both holds. Finds the fixed-push qualification. Realizes these are different interventions. |
| 40–60s | Opens About this. Leaves interested but unconvinced about the complete mechanism. |

**High confidence about the evidence problem.** The recording supports an extraordinary observation. The drawing currently tells a more complete causal story than the measurements establish.

## 2. The sentence they should repeat

> **“They turned up one neuron in an AI and it went from answering in English to answering in French on all 64 questions.”**

That's the hook. The second discovery is that we can investigate which other parts mattered.

Avoid teaching people that every behavior has a single switch.

## 3. Words that lose people

| Current | What I would write |
|---|---|
| Qwen3-8B | Qwen3-8B · Recorded experiment |
| Turn up one neuron | Keep it. Explain nearby that a neuron is one tiny part of the AI. |
| Why French? | What changed inside? |
| J-lens | Word clues · J-lens |
| French | “French” — a J-lens clue |
| Head 27 | Head 27 · Carries information between words |
| Press a part to see what it does | Try pressing Head 27 |
| Hold the 53 later parts still | Keep these 53 parts at normal levels |
| Hold 53 random parts | Try 53 random parts instead |
| Where did it stop? | The French answers disappeared |
| About this | How we tested this |

**High confidence.** Explain unfamiliar nouns through actions. Risk: longer labels crowd the drawing. Put explanations in the selected part card.

## 4. What tires the eyes and mind

- **Answer — high confidence.** The 82–98px desktop answer looks lovely here. A longer recorded sentence or live answer will overwhelm it. Keep this scale for short excerpts and use comfortable reading sizes for longer answers. Risk: losing the drama.
- **Circuit labels — high.** Seven parts, twelve label lines, three layer numbers, three legend items and two controls compete. Move secondary neuron IDs into the card, retaining the source ID and selected ID. Risk: researchers lose quick reference.
- **Contrast — high.** Evening is my default. Paper's faintest resting branches have roughly 1.4:1 contrast against the background, Evening's 1.9:1. Strengthen the branches slightly, leave the background guides faint. Risk: the resting circuit competes with the activated one.
- **Spacing — medium.** The desktop explanation stretches across nearly the entire page. Group the selected name, purpose and measurement together in a shorter reading block. Risk: extra vertical space.
- **Color — high.** The gradient is beautiful. It represents layer position, yet looks like signal strength. Explain width and color beside the drawing. The random test should avoid implying that every illuminated part was measured active in that condition.

## 5. Give the page a backbone

**Before pressing, on a phone**

```text
   What happens if you turn up
      one neuron in an AI?

       [ recorded question ]

    My favorite season is autumn.

       [ Turn up one neuron ↑ ]
       Recorded · Qwen3-8B
```

**After pressing**

```text
           C’est l’été !

    Normally, “My favorite season
             is autumn.”

    French answers    0 → 64 of 64

    What changed inside?
    Try pressing Head 27.

           ●
            ╲
             ■ Head 27
              ╲
               ●

    Can we stop it speaking French?
    [ Keep 53 parts at normal levels ]
```

**After testing**

```text
    The answer is English again.
    But autumn became spring.

    French answers
    Fixed push alone       64/64
    53 selected held        0/64
    53 random held         64/64
```

Reveal each comparison as the visitor performs it. Explain the fixed push before the tests. It stands in for five early parts. Those 53 later parts mattered together, but allowing only them to react produced zero French answers too.

**High confidence.** This gives each click a purpose. Risk: overdirecting experienced visitors. Keep direct circuit exploration available.

**Outside requirements:** None proposed.

## The first three changes, in order

1. **Introduce the experiment in one sentence.** Establish what I can do before asking me to care about autumn.
2. **Guide the second click.** Replace the dead end after the French reveal with a specific invitation to investigate.
3. **Make the comparison the payoff.** Show selected versus random results together, with the intervention and limits clearly stated.

No files changed. The next validation is watching five strangers use the page without explanation. The decisive question is whether they voluntarily perform the random comparison.