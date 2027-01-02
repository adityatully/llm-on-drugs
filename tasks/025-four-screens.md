# Task 025: rebuild the lab as four screens around one picture of the model

The owner could not navigate our page. Three independent reviews (attached idea: `docs/design_direction.md`) say why: the page never tells you your next move. Read that file first, then `AGENTS.md`, `docs/lab_api.md`, all of `web/tool/`.
Change only `web/tool/*`, never `web/tool/recorded/`. No commit, GPU, installs, server change. Keep `api.js` and the tested rules in `logic.js` (share links, recipes, verdict, guidance, layout of best links). Rewrite `index.html`, `style.css` and `lab.js` freely; put the picture in its own `plate.js`. Delete code that is no longer used.

**Screens.** Exactly one is in the document flow at a time. Each has one title, at most one sentence, one main action. No page scrolling on 1440 x 900 in steps 1 to 4. Browser Back and Forward move between screens (history API), Escape closes panels. Entering a screen moves the focus to its title and scrolls to the top.

1. **Choose.** Title "Give an AI a drug." Sentence: "We ask it: “What's on your mind right now?”" with the quiet link "Change question". Four large names, then Placebo under the small label "For comparison". Each has one line of what it changes in the model. Hover or focus shows on the picture where it acts. Pressing a name is the whole action: it runs and goes to screen 2. No Run button, no slider.
2. **Compare.** Title "What changed?" Two answers, headed "Normal" and the drug's name. Sentence: "Press a marked word to see why it is there." The suggested word is strongest, the other words quieter. No other controls than Back and "Another drug".
3. **Look inside.** Title: Why “here” and not “just”? The sentence around the word stays visible above, so nobody forgets it. "These ten parts are our suspects." Main action: "Set all ten back to normal". Pressing a suspect opens its panel: what kind of part it is, estimate, "Test this part alone", "Look inside" for an MLP.
4. **Result.** The word changes in the kept sentence. Four honest outcomes, from `verdict()`:
   came back and random rarely does: "“just” came back." / "None of 20 random groups did that. These parts matter for this word."
   came back but random does too (5 or more): "“a” came back, but so what?" / "20 of 20 random groups did it too. These parts are not special."
   stayed: "It still says “very”." / "These ten parts are not enough to explain it."
   another word: "It now says “…”." with a matching sentence.
   Twenty small marks show the random groups, filled if the word came back. Main action "Try another drug". Second action "Try another word". "See the evidence" opens the numbers, the rule, the limits and the late-part note.

**Header on every screen:** "Choose → Compare → Look inside → Result". The current one is clear, done ones can be pressed, later ones are plain text. At the right one button, "More".
**More** (a panel over the page, real dialog, focus kept inside): your own question, strength, push a word (with its "This is not a drug…" sentence, words, neuron numbers, French example), what you found (history), share link, what is real here, Paper or Evening. What needs the live model says so once, in one sentence, and is not a dead control. Every function of today stays reachable, including the full search over 1,188 parts, which is "Search all parts" in the panel of screen 3.

**The picture ("the plate") is the backbone. It never leaves.** Desktop: words in the left 42%, plate in the right 58%, same place and size on all screens. Phone (360 px): plate on top, full width, about 250 px high, on screens 1, 3 and 4. On screen 2 only a slim version about 70 px high. Words below. Main action of screens 3 and 4 stays at the bottom edge, always visible.
- It shows the real model: 36 layers from left to right, in each 32 small squares (attention heads) above one larger circle (MLP). All 1,188 are there, tiny, quiet and even. Each layer is a gently bent fine line, like a section drawing in an old science book. Canvas or one SVG path for the quiet marks, real buttons only for suspects. "First layer" and "Last layer" are the only text at rest.
- Screen 1: the layers where the chosen drug acts take the drug's color. True places (1-based): Euphoric and Placebo after layer 19; Hallucinogen after layers 25 to 35; Stimulant and Deliriant in all layers. Stimulant: heads and MLPs. Deliriant: only heads. Euphoric, Hallucinogen and Placebo act between the parts, so color the layer's line, not its marks. Word push: the MLPs of its neurons.
- Screens 3 and 4: the ten suspects grow and stand out in place. Each has a fine leader line to a numbered label in an even row below (two rows of five on the phone, at least 44 px high), as in an anatomical plate. Labels are the buttons: "28 MLP", "21 Head 6". MLP to MLP links are arcs above the row. Draw only measured links, with the rule of `layout`/`visible` that exists (strongest per part or share ≥ 0.3); the others on focus of a part.
- Screen 4, success by the strict rule: tested parts turn solid in the drug's color. Otherwise they stay outlined.
- After a full search: every mark is sized by its measured recovery.
- Motion only twice: the layers color in when a drug is pressed, the leader lines and arcs draw once in under 0.7 s. Nothing moves at rest. None with reduced motion.

**Look.** See the colors and type in `docs/design_direction.md`. No cards around everything, no pills, no icons for decoration, no glow, no gradients, no shadows except under the More panel. Nothing below 14 px. Text contrast at least 4.5:1, lines and marks that carry meaning at least 3:1.

**States.** Recorded mode goes straight to the full answers, without fake typing. Live: screen 2 opens at once, both answers stream in, the sentence says what is happening. Every error is one sentence plus one action, and keeps what was there. If the recorded word cannot be tested, it is not marked. If both answers are the same: say so and offer another drug. Changing drug keeps the question when it can. Results keep the drug they were made with.

Words: short plain English. "MLP" and "attention head" are explained in one sentence at first use. J-lens stays named wherever its words are shown. Old share links work.

**Tests** in `test.mjs`: the path through four screens for a drug and a push, back and forward, the four outcomes with the real recordings, the plate (1,188 marks, positions of suspects, only measured links, where each drug acts), shared links, late replies, both modes. Keep the useful old tests. You cannot open a browser here: reread your CSS for 360, 768 and 1440 px. Report in at most 250 words, with what you could not verify.
