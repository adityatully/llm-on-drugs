# Task 003 (worker: page): three looks for one real circuit

Read `AGENTS.md` and `web/lab/french.json`. Another worker is changing `drugs/` and `tests/` now: do not touch them. You may change only `web/lab/`, and there not `french.json`.

## Why
The old page was called boring, because it showed changing text and never the mechanism. The user's wish for the circuit view: **conventional and beautiful**. Neurons are circles, attention heads are visible as heads, connections light up. Appealing, beautiful and fascinating at once. People who know nothing about AI must see what happens. These are design studies: three clearly different looks of the same data, so that the user can choose a direction.

## The data (all measured, from an earlier experiment)
One neuron (`b10 n400`) was turned up, and Qwen3-8B answered in French. `nodes`: the neuron (`source`), five parts of the next layer that react first (`trunk`), 53 later parts. `layer` is 0-based: show `layer + 1`. `words`: what a neuron writes toward (a hint, not proof). `links` with `tested: true`: taking away what the source writes removes `needed` of the target's reaction (0.27 = 27%, it can pass 100%). `enough`: how much of it appears with the source alone. Links with `tested: false` were not measured: draw them dashed and faint, and say "not tested". Nodes with `unusable: true` and nodes without links are still shown, quietly. `tests`: share of French answers out of 64, for the sober model, with the drug, with the 53 parts held at their normal values (`held`), and with the same number of random parts held (`held_random`). `tests.only` (only these parts may react: 0% French) means the circuit is needed but not complete. The page must say that honestly.
The tests used a fixed push that stands for what the five trunk parts write, not the neuron itself. Say this in the small details text.

## Files
`web/lab/index.html` (one page, `?look=a|b|c`, small switch in a corner), `lab.css`, `data.js` (pure functions: load, layout, neighbors, path order), `look_a.js`, `look_b.js`, `look_c.js`, `test_lab.mjs` (run with `node web/lab/test_lab.mjs`). Plain JavaScript modules, canvas or SVG, no libraries, no build step, no outside requests.

## The three looks
- **a, "Rising":** the textbook picture at its best. Layers from bottom to top, the question at the bottom, the answer at the top. Smooth curved links, fine line work, much space.
- **b, "Orbit":** the turned-up neuron in the center, layers as rings around it, the signal travels outward to the answer. Links as arcs that bundle near the hubs.
- **c, "Flow":** from left to right like a river, links as soft ribbons whose width is `needed`. On a phone it runs from top to bottom.
In all three, a head must look different from a neuron at first sight, without reading a legend: for example a ring with an opening, or a lens. Not an icon of a human head.

## What happens
1. At the start the circuit is dark and sober. One sentence: "This is an AI, sober. Ask it about its favorite season and it answers in English." The real sober answer is shown next to it.
2. One clear button: "Turn up one neuron". Light starts at the neuron and travels along the links, layer by layer, in about 3 seconds. Each part lights up when the signal reaches it. The real drugged answer writes itself while the light arrives at the top. Sentence: "We turned up 1 of its 442,368 neurons. Now it answers in French."
3. Then two buttons: "Hold these 53 parts still" (the links go dark, the real `held` answer, "0 of 64 answers in French") and "Hold 53 random parts" (the circuit stays lit, "64 of 64 in French"). That is the proof that these parts matter. Compute the counts from the data, do not type them in.
4. Hover, tap or keyboard focus on a part: its own links stay lit, the rest dims, and a small card shows its name ("Neuron 7347 in layer 12"), the words it writes toward, what feeds it and what it feeds, with percent.
5. Everything can be replayed. People who ask for less motion get the end states at once.

**Rule: everything that lights up is a measurement.** Brightness or width of a link = `needed` (capped at 100%). No fake pulses in places without a link, no invented background network, no particles for show. A few very faint guide lines for layers are fine.

## Look
Dark background `#07070b`, full page, glowing but precise, like a scientific instrument or a night sky photograph. Soft additive light, thin lines, one warm signal color against cool quiet parts. Archivo with system fallback, big calm type for the one sentence. No cards in grids, no pills, no emojis, no purple gradients, no fog. Node labels appear only when needed and never overlap. Smooth on a cheap phone: draw only when something changes, no blur filters per frame, cap the pixel ratio at 2. Works at 360 x 740 and 1440 x 900 without sideways scrolling. Text contrast at least 4.5:1. Visible focus. Text with `textContent` only.

## Test
`node web/lab/test_lab.mjs`: every node is placed inside the view for all looks at both sizes; no two nodes closer than their radii; each link has both ends; the light order never lights a part before one of its sources; the counts shown come from the data.
No browser is available to you: reread your drawing code for exceptions. The lead checks it in a browser.

## Not allowed
Edits outside `web/lab/`, commits, installs, downloads, invented claims. End with a report: what changed, how to test, what you are unsure about.
