# 010 — A science book that answers back

**The circuit is already the beginning of a distinctive visual identity. The typography is holding it back.** Everything speaks in the same rounded DM Sans voice, from the model’s extraordinary answer to the explanation of a button. Give the answer its own voice. Let the rest of the page behave like a beautifully typeset scientific plate.

## 1. What survives a strict edit

| Keep | Remove or reconsider |
|---|---|
| The long arch over Head 4. Beautiful, recognisable silhouette. | The speech bubble, stacked-layers icon and floating theme tabs. Generic interface furniture. |
| The copper-to-blue progression. Particularly lovely on Paper. | The shiny centres of the nodes. Flat ink would look more deliberate. |
| The 64 tiny marks. A charming miniature illustration of evidence. | The rounded grey inspection tray. It looks borrowed from a dashboard. |
| The vertical composition on the phone. | Three enormous repetitions of “French”. They give away the surprise and overstate the evidence. |

Keep Evening as the default. Paper is the stronger art direction, though. Make Evening feel like the same book printed on dark stock.

**Confidence high.** The danger is polishing away the obvious things to touch. Keep one unmistakable filled button.

## 2. Give the model a voice

Pair **Source Serif 4** with **DM Sans**, both Google Fonts. Use upright serif for everything the model actually wrote, including excerpts in the findings. Reserve serif italics for J-lens words.

Sizes below are pixels, shown as size/line height and weight.

| Element | Desktop | Phone |
|---|---|---|
| Answer, Source Serif 4 | 76/84 · 450 | 38/42 · 450 |
| Short answer, same face | 88/96 · 450 | 48/54 · 450 |
| Question, DM Sans | 19/28 · 400 | 16/24 · 400 |
| Section heading | 27/34 · 550 | 23/29 · 550 |
| Action | 16/22 · 600 | 15/21 · 600 |
| Part name | 16/22 · 550 | 15/20 · 550 |
| J-lens hint, serif italic | 18/23 · 400 | 16/21 · 400 |
| Notes and key | 15/22 · 400 | 14/20 · 400 |

Give the answer −0.025em tracking. Use 23/34 and 20/30 for longer live answers.

**Principle — perceptual grouping.** Readers immediately distinguish model speech from editorial explanation.

**Confidence high on pairing, medium on sizes.** Check actual wrapping at 360px. Excessively large serif type could turn the page into a literary magazine.

## 3. Give it a backbone

At 1440px, use a 1200px plate, twelve columns, 24px gutters and 120px margins. Centre the opening across ten columns. On phones use four columns, 12px gutters and 20px margins.

```text
                  Qwen3-8B · Recorded experiment
                  How would you describe ...?

                 Neuron 400   [ Turn it up ↑ ]

                  My favorite season is autumn.

                       ▦  0 of 64 in French

 ───────────────────────────────────────────────────
 What happens inside?              Show all 59 parts
 Tap Neuron 400 to see what we changed.

 11       12           20       25             31
             ╭───────────────────╮
  ○ ····· ○ ─────── □ ───────── □ ────────── ○
          ╰──────────── ○        ╰───── ○

 Fig. 1   Seven selected parts, in layer order.
 ───────────────────────────────────────────────────
 Test the circuit
```

On the phone, put the instruction **above** the drawing. Currently visitors must pass the entire circuit to discover that it responds.

```text
 Why French?
 Tap a part to inspect it.

 11       ○  Neuron 400
          ·  French
 12        ○
          / \
 20      □   |
```

Use 32px between major groups, 12px within them. Replace the inspection tray with a ruled figure caption, aligned beneath the drawing. Give buttons 6px corners and 46px height.

**Principles — proximity and reading order. Confidence high.** Watch for the first test slipping too far below the fold.

## 4. Draw it like an engraving

Keep the curves. Remove the decorative parallel veins.

- Neurons are 36px circles, heads 32px squares with 6px corners, source 44px. Preserve 44px minimum touch targets.
- Centre each part on its actual layer guide. Keep the generous spacing between neighbouring layers, but label all seven occupied layers. Spacing is ordinal.
- Start branches at **1.25px plus 3px times recorded fractional signal loss**. Taper to 1.25px, disappearing cleanly beneath the receiving shape. Round ends. No arrowheads.
- Use 2px round dots at 7px intervals for untested links. Use short dashes for measured signal dependencies. Reserve solid strokes for confirmed word-changing cuts.
- Put the part name first, then the smaller italic hint. Caption the figure “J-lens words are clues.” Neuron 400’s “French” is actually its third recorded entry.
- Selection gets a 2px ink ring, 4px clearance. Keep the surrounding labels readable.

**Principles — good continuation, visual hierarchy and honest encoding. Confidence high.** Dashes could become busy in the 59-part drawing. The seven-part plate deserves the most care.

## 5. Two papers, six inks

Keep the background stationary. The current warming of the entire page competes with the very change we want people to notice.

Contrast ratios below are calculated against each background.

| Ink | Paper `#EFEAE0` | Evening `#20262F` |
|---|---|---|
| Text | `#2D3340` 10.56:1 | `#DEDAD1` 10.91:1 |
| Notes | `#525B6B` 5.71:1 | `#B9BDC2` 8.06:1 |
| Resting circuit | `#847E74` 3.36:1 | `#6C7887` 3.39:1 |
| Copper | `#824F30` 5.63:1 | `#DAA88A` 7.21:1 |
| Rose | `#824960` 5.70:1 | `#DBA1B6` 7.09:1 |
| Blue | `#37618A` 5.41:1 | `#91B8E2` 7.36:1 |
| Jade | `#0F6C61` 5.25:1 | `#7EC4B8` 7.59:1 |
| Violet | `#685183` 5.66:1 | `#BFA9DA` 7.18:1 |
| Slate | `#595E66` 5.44:1 | `#AFB5BD` 7.37:1 |

The current Paper resting branch falls to **1.39:1** midway. That softness costs legibility.

Use matched OKLCH lightness and chroma within each theme. Assign each drug a family, interpolating by measured layer position.

- French — copper → rose → blue
- Stimulant — blue → jade
- Hallucinogen — violet → blue
- Deliriant — jade → violet
- Euphoric — rose → copper
- Placebo — slate

**Principle — similarity and colour constancy. Confidence medium.** Hue identifies the experiment. Never imply that a particular hue means stronger damage.

## 6. The one memorable moment

Press the button. The source fills immediately. Over 600ms the measured branches acquire ink in layer order. At 350ms the old answer fades into its comparison position. The French sentence settles into the same space over 250ms. The 64 marks fill together.

Then absolutely nothing moves.

Keep the untested link dotted and neutral. On subsequent presses use a 180ms change. Reduced motion is instantaneous. Live results appear as received, without simulated progress.

**Principle — temporal grouping. Confidence medium.** A travelling wave can imply causality. Never animate an unverified path as established fact.

## Outside the requirements

Custom drug illustrations, ornamental paper textures and collectible engraved plates. I would leave all three out.

## The first three changes, in order

1. Give the answer Source Serif 4 and remove the generic interface furniture.
2. Redraw the circuit with honest linework, quieter captions and stronger resting contrast.
3. Freeze the background and choreograph one restrained, measured change.

Read-only review. No files changed. The contrast calculations are verified, but the proposed typography and motion still need visual testing.