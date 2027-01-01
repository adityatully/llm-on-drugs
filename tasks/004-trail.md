# Task 004 (worker: page): follow the circuit one part at a time

Read `AGENTS.md` and everything in `web/lab/`. Another worker is changing `drugs/` and `tests/`: do not touch them. You may change only `web/lab/`, and there not `french.json`.

## Why
The user on the three looks: Orbit is bad. The complete circuits look fascinating and cool, "but too much on the eyes" to actually work on a problem. So the whole circuit becomes a picture you can open. The main view shows few parts, large and readable, and grows while you follow the signal.

## Remove
Orbit: `look_b.js`, its tests, its switch. Rising and Flow stay as the two drawings of the whole circuit.

## Build: the trail (the default view, `web/lab/trail.js`)
The same page, story and buttons as now. Only the circuit area is different.
1. Sober: only the one neuron, dark, in the middle of the space. After "Turn up one neuron": it lights up, and the five parts that react first appear above it (dashed, "not tested"). The strongest hub is marked with the sentence "Start here: this part feeds the most others." Compute it from the tested links, do not type it in.
2. Click a part: it becomes the current one. It moves smoothly to a calm place in the middle. Above it appear the parts it feeds, **at most 4, strongest first** by `needed`, with "+ 28 more" as a button that shows the next 4. The link lights up from the current part to them. Below it stays the trail: the parts you came through, one line, each still clickable to go back. Everything else disappears. So there are never more than about 10 parts on screen.
3. Labels are on the picture, next to each part, not hidden in a card: the name ("Neuron 7347, layer 12"), up to 3 words it writes toward, and on the link the share in plain words, for example "needs 65% of its signal from here" (this is `needed`, capped words: over 100% say "needs all of it from here"). Labels never overlap, also at 360 px.
4. A switch "What it feeds / What feeds it" turns the direction. In the second one the parts that feed the current one appear below it.
5. One sentence says what you see now, in plain words, made from the data: "Attention head 27 in layer 25 gets most of its signal from neuron 7347, and passes it on to 4 neurons." If a trail ends: "In this trace nothing we measured goes further from here." Never a dead end without a next step: offer to go back or to take the strongest other branch.
6. "See the whole circuit" opens the picture (Rising, with a small switch to Flow). Your trail is highlighted in it, the rest is quiet. "Back to the trail" returns to the same place.
7. Holding the 53 parts still: in the trail, everything after the first five parts goes dark. Holding random parts: nothing changes.
8. The side card is no longer needed in the trail. "Details" under the current part opens the exact numbers (needed and enough, all its links).
Use plain words for `needed`, and explain in Details that shares do not add up to 100%.

## Look and behavior
Keep the style of the page. Much empty space, few things, large. Movements of 300 to 500 ms, interruptible, none for people who ask for less motion. Keyboard: arrows between parts, Enter to follow, Backspace to go back. Touch targets of at least 44 px. Works at 360 x 740 and 1440 x 900, with no sideways scrolling. Nothing lights up without a tested link behind it. `textContent` only.

## Test
Extend `node web/lab/test_lab.mjs`, pure functions first: the hub comes from the data; never more than 4 new parts at once; strongest first; "more" shows every link once; going back restores the earlier state; direction switch; a trail that ends has a next step; label boxes (estimate their size) do not overlap at both sizes for every part as the current one in both directions; the sentence is right for a part with 0, 1 and many links.

## Not allowed
Edits outside `web/lab/`, commits, installs, downloads, invented claims. End with a report: what changed, how to test, what you are unsure about.
