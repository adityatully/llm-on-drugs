# Task 008 (worker: page): the middle ground

Attached pictures, in order: (1) drowse.ai and (2) standardlogits.com, which the user likes. (3) River and (4) Dust, our last try, which the user rejected. Read `AGENTS.md`, `web/lab/french.json` and `docs/design_references.md`. Where that file praises flowing particles, this task wins.

**What the user said.** About 3 and 4: "really hard to even look at them and understand stuff", "trying too hard with the cool animation stuff", "I see no backbone of the website". About the next try, a plain sketch with grey outlines, small text, seven dots and a flat violet: "too vanilla now, I need a middle ground". Also: "we can have the visual of a circuit but not so much animation slop, connections lighting up is fine and movement for the initial buildup is good, but it needs to be pleasing for the eyes, remember the psychology principles".

So: **clear as the sketch, beautiful as a still picture.** The beauty comes from composition, type, color, depth and light in the finished still frame, not from movement. Test: a screenshot of the resting page must look like something a person would hang on a wall, and a stranger must be able to say after 5 seconds what happened.

## The structure is fixed. Do not change it
One page, one case. It must read in this order:
1. **Question**, as a quiet line.
2. **Drug**: "Neuron 400" with the one main action "Turn up one neuron". Afterwards "Back to normal".
3. **Answer**, the largest text on the page. Before: the normal one. After: the French one is large, and the normal one stays readable and smaller, so people can compare. Show the count (0 or 64 of 64 answers in French).
4. **Circuit**, titled "Why French?". Exactly these 7 parts and 8 links at first: n400 (layer 11), n7347 (12), head 4 (20), n1112 (21), head 27 (25), n3381 (27), n12111 (31). Links: 400-7347 (not tested, dotted), 7347-head 4, 7347-1112, head 4-1112, 7347-head 27, head 4-head 27, head 27-3381, head 27-12111. Read words and `needed` from the file. Circle = neuron, rounded square = attention head. The position follows the layer. Before the drug the parts are there, asleep. One quiet text button, "Show all 59 parts", adds the others faintly behind, and takes them away again.
5. **Press a part**: its own links light up, the others step back, and a short card says in plain words what it is: layer, J-lens words with a "J-lens" label that opens an explanation (it translates what a neuron writes into words, a hint and not proof), and how much signal it loses without the part before it. Heads have no readout: "moves information between words".
6. **Test**: "Hold the 53 later parts still" and "Hold 53 random parts". The circuit and the answer show the result. n400 and the five parts in layer 12 stay on, because they were not held.
7. **What you found**: one line for each test the visitor has run, with its count. Empty until then.

## Limits for the eyes
- **Motion:** the circuit builds up once in the order of the layers, at most 2.5 seconds, then the page is completely still. No loops, no flowing particles, no drift, no camera, no parallax. After a press, light may travel once along the links of that part (under 0.7 s). Answers cross-fade under 0.4 s. Everything can be interrupted. With "reduce motion" all is there at once. No animation frame requests while resting.
- **Richness is allowed in the still picture:** soft light around active parts, gradients along links, fine static grain or dust for the layers, depth, large beautiful type. Light only where something is active. Keep contrast and the edges of shapes crisp.
- At most two hues plus neutrals, and every color has one meaning. Near-black, slightly warm or cool background. Comfortable contrast: text off-white, never pure white on pure black.
- One sans family from Google Fonts (a second family for the answer only if it clearly helps). No text under 14 px. No pill logos, no row of pill-shaped tags, no cards inside cards.
- Psychology: few things at once, one odd one out (the drug's color), proximity groups what belongs together, generous and even spacing, the eye gets one clear path, details only on demand, every press answers at once.
- SVG or a canvas drawn once. Plain HTML, CSS and JavaScript, no libraries.
- 1440 x 900: items 1 to 5 fit without scrolling. 390 x 800 and 360 wide: the circuit runs from top to bottom, no sideways scrolling, touch targets of 44 px. Keyboard and screen reader work.

## Honest data
All numbers, words and answers come from `../french.json` (fetch it, do not change it). `layer` is 0-based: show `layer + 1`. Use `textContent` only. `needed` above 1 means "all of its signal". The turned-up answer is `tests.neuron`. Say once, in a small visible note near the test, that the hold tests used a fixed push that stands for the first five parts, and under "About this" that these parts are needed but not the complete circuit (`tests.only`) and that the 7 parts were chosen by hand from 59.

## Files
Only your own folder: `index.html`, `style.css`, `app.js`, `NOTES.md` (under 40 lines: the idea, what you left out and why, what you are unsure about). No other edits, commits, installs or downloads. You probably cannot open a browser here: then render your layout another way or compute it carefully, and say so. End with a short report.

## Your direction
