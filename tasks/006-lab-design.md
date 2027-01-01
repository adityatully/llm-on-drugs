# Task 006 (worker: page): redesign the lab. The words are the picture

Read `AGENTS.md`, everything in `web/lab/`, and the new fields in `web/lab/french.json` (`lens`, `english`, `words_hidden`). You may change only `web/lab/`, not `french.json`. Keep the logic of the trail (`trailView`, `navigate`, `sentence`, `hub`) and its tests. This task is about how it looks and feels.

## What the user said
"We should explicitly mention J-lens in the readouts. Also the design could be very better." Before: whole circuits are fascinating as a picture but too much on the eyes to work with. Wishes: dark, glowing, full page, conventional circuit parts (circles, heads, lit connections), appealing, beautiful, fascinating, and clear for people who know nothing about AI. Not gimmicky. No pills or capsules.

## What is weak now
The circuit is a small drawing in the middle of an empty page. A headline that never changes takes the best place. Labels are 14 px grey. Mono capitals with a dash in front, outlined boxes and a two-column hero look like any template. The page does not show the most interesting thing in the data:

**The J-lens words change along the way.** Layers 11-12: "French, France". Layer 27: "una, la, eine". Layer 31: "à, et, pour, avec". The readouts themselves tell the story from an idea to real French words.

## The concept: one climb, from the question to the answer
- The whole window is one stage. The **question** stands at the bottom, the **answer** at the top, in large type. Between them the signal climbs through the layers. A fine scale at the edge shows the layer (1 to 36), and the current layer is marked on it.
- **Two voices.** Everything the model says or a readout shows is set in a serif (`"Iowan Old Style", Palatino, "Book Antiqua", Georgia, serif`), large. Everything we say is in Archivo with system fallback. No third font, no mono, no capitals with letter spacing.
- **The readout words are the heroes.** At the current neuron its strongest J-lens word is set very large (about 56-88 px on a desktop, 36-48 px on a phone), the next ones smaller beside or below it, fading by rank. The name "Neuron 7347, layer 12" is the small line. Next parts show their top word at about 24-30 px. So a visitor can read the climb like a poem: French -> una, la -> à, et, pour.
- Heads have no readout in this trace. Show the lens shape larger and say "Attention head 27, layer 25", plus "moves information between words, no J-lens readout in this trace".
- Keep parts, links and light as precise as now, but larger. Links meet the circles, they do not stop at labels. The link's share is written along or beside the link. The current part glows, the trail below it stays visible as a lit line with its words getting smaller, so the visitor sees the path he made.
- Behind it, extremely faint, may be the real positions of the other parts as tiny points (no links), so that the depth of the model is felt. Real data only. If it disturbs reading, leave it out.
- Our sentence is one line near the current part and changes with every step. The big headline exists only on the first screen: the sober state, one sentence, one button. After "Turn up one neuron" it leaves, and the stage belongs to the circuit.
- The two proofs ("Hold these 53 parts still", "Hold 53 random parts") and Replay sit together in one quiet row at the bottom or edge, as plain text buttons with a clear active state. When the parts are held, the French words on the trail go dark one after the other, from the top down, and the answer changes to English. This must feel like a switch.
- "See the whole circuit" stays: Rising and Flow, full window, the trail highlighted with its top words as labels.

## J-lens, by name
- Each neuron's words have the label "J-lens readout". In the trail: "J-lens: French, France, french". The label is a button that opens a short note.
- The note, in plain words: "The J-lens (Jacobian lens) translates what a neuron writes into words: the words it makes the model lean toward later on. It is a hint about the neuron, not proof of what it does." Then small: the text of `lens`, and "We read the neuron's output weights, not this answer."
- In the details of a part, list all its words in order, numbered.
- Words in other scripts get the English from `english` in small type next to them, for example 法国 (France). Say in the note that these translations were written by hand.
- If none of the words holds a letter: "J-lens readout: mostly punctuation". If a neuron has no words: "no J-lens readout". If `words_hidden`: "J-lens readout: adult words, left out". For the large word, prefer the first one with at least two letters of the Latin script, else the first with any letter. Never change the order in the details list. Merge words that differ only in spaces or capitals in the large display, not in the list.

## Motion
The climb is the one big movement: on each step the stage moves, the chosen part travels to the place of the current part (400-600 ms, ease out), its word grows, the former one shrinks into the trail. Light runs once along the chosen link. Nothing loops, nothing floats. Interruptible. None for people who ask for less motion.

## Must hold
360 x 740, 390 x 800, 1440 x 900 and 1920 x 1080 without sideways scrolling. On desktop sizes all of the trail fits in the window without scrolling. Text contrast 4.5:1, touch targets 44 px, keyboard as before, visible focus. Labels and words never overlap: test it with estimated sizes for every part as the current one, both directions, all four sizes. Everything lit is a tested link. `textContent` only. No libraries, no outside requests. Smooth on a cheap phone: no filters per frame, animate only transform, opacity and dash offset.

## Test
Keep and extend `node web/lab/test_lab.mjs` (all must pass), with the word rules above. No browser is available to you: reread your code for exceptions and estimate sizes carefully. The lead judges it in a browser.

## Not allowed
Edits outside `web/lab/`, commits, installs, downloads, invented claims. End with a report: what changed, how to test, what you are unsure about.
