# Task 014: the lab page, working

Goal: one page where a person makes an AI drug, sees two answers, presses a wrong word, tests suspects beside random parts, and keeps what they found. It talks to the calls in `docs/lab_api.md`. Read that, `docs/requirements.md`, `docs/design_proposal.md`, and the clickable sketch `web/lab/story/index.html`: **take its look and layout** (Evening and Paper colors, Source Serif 4 for everything the model wrote, DM Sans for our words, flat circuit with tapering links). Attached: pictures of that sketch.

Files: only new files in `web/tool/` and `tests/fake_lab_server.py`. Plain HTML, CSS, JavaScript modules, no framework, no build. No commit, no installs. You cannot open a browser; the supervisor will, on a desktop and at 360 px.

**What the user said before, and still holds:** no animation slop, pleasing for the eyes, no glow, no strong colors, not vanilla either, no capsule shapes or drug symbols, people must understand it and be guided. One next step at a time.

## The page, top to bottom
1. **First visit: the recorded French case** from `/tool/french.json` (`../lab/french.json` when opened from files), steps 0 to 3 exactly as in the sketch. It works without the model. Skip link: "Go to the lab". The last step opens the lab below.
2. **The lab.** A question line. A drug line: our drugs (names and one plain line each, from `docs/drugs.md` and `web/core.js`), or "Make your own": type a word, `find` gives neurons with their J-lens words, tick one or several (up to 10), and a size slider 0 to 1.5 (start 0.6). Or type a layer and neuron number. Strength slider for our drugs. "Run".
   Show starters, never an empty bench: French neuron (layer 10, n400, size 0.6), and two words to try.
3. **Two answers** side by side (under each other on a phone), streaming. After `done`: surprising words underlined, the more surprising the stronger, the `pick` outlined. Same answer: say so and suggest more strength. Broken: say "This only broke the text" and suggest less.
4. **Press a word.** Sentence: "The normal model would have written X here." Then the circuit: suspects in layer order from left to right, heads as rounded squares, MLPs as circles, links from `links` with width = share. Nothing lights up before it was tested. The list of suspects is also readable as text, and everything works by keyboard. At most 10 parts, no overlaps, labels readable at 360 px (there the circuit runs from top to bottom).
5. **Test.** Press a part: its card (what it is in one sentence, how much it changed; for an MLP "Look inside" with its neurons and J-lens words). Button "Set it back to normal", and "Set all ten back". The result stands beside the random result, in words first: "The right word came back" / "Nothing changed" / "Random parts did this too". A tested part gets its color only if it beat at least 19 of 20 random sets. "Search all 1,188 parts" runs `scan` with real progress and shows the best ten, marked as chosen after looking.
6. **What you found.** Every test adds one line, also failures. Kept in this browser only (localStorage, without the question unless the visitor ticks it). Copy link: the recipe and strength in the address after `#`, nothing else. Opening such a link fills the bench, never runs by itself, and the recipe is checked and shown as text only.
7. **What is real here?** Short: measured on Qwen3-8B, the test changes one word only, J-lens words are hints, one drug and one question prove nothing general.

## Rules
- Every number on the page comes from a call or from french.json. Layers are 1-based for the reader. Never say "the cause". "J-lens" is named wherever its words stand.
- All model text and recipe text goes in with `textContent`. Never `innerHTML` with data.
- No model running: the lab says so in one sentence, the French case still works. `tiny: true` in `/live`: a clear line "Test mode: random text".
- Waiting: say what is happening, no fake progress. Every call can fail: show the sentence, keep what is on the screen. A late reply of an old run must never overwrite a new one.
- One motion only: links draw once, under 0.6 s, off with `prefers-reduced-motion`.
- Numbers and words at least 14 px, contrast at least 4.5:1, touch targets 44 px.
- Put pure logic (recipe building, link codec, layout of the circuit, sentences for results) in `web/tool/logic.js` with tests in `web/tool/test.mjs` (`node web/tool/test.mjs`).
- `tests/fake_lab_server.py`: standard library only, serves the page at `/tool/` and plausible answers in the exact format for every call, including slow streams, an error, a broken answer and an unchanged one (chosen by words in the question). Everything in it is labelled as fake. Listen on 127.0.0.1 only.

End with a report of at most 300 words: what works, what you could not check, what you are unsure about.
