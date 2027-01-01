# Task 007 (worker: page): design research, then one working screen

Attached pictures: (1) drowse.ai, (2) standardlogits.com, (3) two topic pages of standardlogits.com, (4) our page now. The user gave 1 to 3 as "I want cool stuff like this". The user called 4 "really, really poor". Read `docs/design_references.md`, `docs/vision.md`, `docs/requirements.md` (short), `AGENTS.md` and `web/lab/french.json`. You may reuse `web/lab/data.js` by copying what you need.

**Study the pictures closely first.** Ask of every screen why it is beautiful: scale, emptiness, how dense the light is, where it is brightest, how type and light touch, how few things are there. Then design something of that quality with its own identity. Do not copy their texts, logo, code or exact compositions.

## Product in one sentence
People give an AI a drug (a change inside the model), see where its answer breaks, and trace which parts did it. The case here is real: one neuron was turned up, and the AI answered in French.

## Build
Exactly one direction, described at the end, in your own folder only. A working page with real interaction, on the real data of `../french.json` (fetch it, do not change it). It must look finished at 1440 x 900 and work at 390 x 800.
- **Light is the material.** WebGL (1 or 2, hand-written shaders, no libraries). Tens of thousands of fine particles with size, brightness and speed variation, additive blending, a bright core and a soft edge, flowing along smooth paths. Never thin SVG lines with a blur. If WebGL is missing: a still picture on canvas 2D.
- **Color has a meaning** and a rich gradient. Near-black background. One accent for what the visitor can press.
- **One font family**, a clean modern sans from Google Fonts (preconnect, `display=swap`, system fallback). Very large and tight for the one title, 17-20 px for text. Nothing below 14 px.
- **One idea per screen.** At most one title, one sentence, one picture, one main action. All else appears when asked for.
- Parts are solid and clear: neuron = filled circle, attention head = filled rounded square. Size or brightness by a measured number.
- J-lens words name the neurons, with a visible "J-lens" label that opens a short explanation: it translates what a neuron writes into words. A hint, not proof.
- Motion is part of the design: slow, smooth, with weight. The moment when the drug starts must give goosebumps. Interruptible. With "reduce motion" everything stands still in its end state.
- 60 frames a second on a normal laptop: particles move in the vertex shader, buffers are built once, pixel ratio at most 2, pause when the tab is hidden. At most 12,000 particles on a phone unless stated otherwise.

## Honest data
Every number, word and answer comes from `french.json`. A stream of light follows a tested link, and its density follows `needed` (capped at 1). Links with `tested: false` look clearly different and are called "not tested". Faint dust stands for the neurons of a layer and must not look active. Say in the details that the hold tests used a fixed push that stands for the first five parts, and that these parts are needed but not the complete circuit (`tests.only`). `layer` is 0-based: show `layer + 1`. Texts with `textContent` only.

## Files
Your folder: `index.html`, `style.css`, one or more `.js`, and `NOTES.md` (under 60 lines): what you learned from the references, the idea, three things you would do next, what you are unsure about. No edits elsewhere, no commits, installs or downloads. If you can run a browser with WebGL, look at your screen and improve it at least three times. If not, say so and reread your shader code for errors. End with a short report.

## Your direction
