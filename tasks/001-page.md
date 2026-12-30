# Task 001 (worker: page): the top part of the page, on fake data

Read `AGENTS.md`, `docs/run_format.md` and `mockup.html` (look only: its answers and numbers are invented). You may change only `web/`.

## Goal
A visitor types or picks a prompt, sees the normal answer, **paints a dose over its words**, picks a drug, and watches the drugged answer appear next to it. No explanation needed. Nothing else: no tower, no sobriety test, no repair, no share links.

## Files
- `web/index.html`, `web/style.css`, `web/app.js`: plain HTML, CSS and JavaScript. No framework, no build step, no outside requests except the Archivo font from Google Fonts with a system fallback.
- `web/fake_run.json`: a made-up run in exactly the format of `docs/run_format.md`, with about 40 tokens per answer. `change` must have the right shape and encoding.
- `web/make_fake.py`: writes that file (Python standard library only, fixed seed).

## Behavior
1. All data goes through one function `getRun({prompt, drug, paint})` that returns a run object. Now it reads `fake_run.json` and picks, for each token, the drugged or the normal piece depending on `paint`, so that the page reacts to painting. Later it will call the server.
2. The normal answer is shown as words. Group token pieces into words (a new word starts at a piece that begins with a space or newline). Keep line breaks. Join of pieces = exact text.
3. Painting: press and drag over words with mouse, finger or pen. Three brushes: Light (0.4), Strong (1.0), Sober (0). All pieces of a word get the same dose. The first word cannot be painted and looks different; a short hint appears if someone tries.
   Vertical scrolling with a finger over the text must still work on a phone. Keyboard: words can be reached with the arrow keys (one tab stop for the whole text), Enter or Space applies the brush.
4. Button "Give the drug". Without any paint it shows a short message and does nothing. During writing, the drugged words appear one by one (about 60 ms each) and can be stopped or restarted. People who ask for less motion get the whole answer at once.
5. Each drugged word has the same tint as the paint at its position. Words past the end of the paint have no tint. The page background takes the drug's color as the current dose rises, and fades to normal at the end.
6. Eight drugs with one color each, as capsules like in the mockup: Stimulant, Depressant, Hallucinogen, Dissociative, Deliriant, Anaesthetic, Euphoric, Placebo. Under each name one short plain line on what it changes inside, taken from `docs/drugs.md`, with no claims about results.
7. A clear banner "Fake data: no model is running". It is shown whenever the run did not come from a server.
8. Answers are always inserted with `textContent`, never as HTML. States: loading, error (with "Try again"), empty answer.

## Look
Like `mockup.html`: white, big type for the answers, Archivo, capsules as the only icons. It must work at 360 px width without sideways scrolling, and at 1280 px with the two answers next to each other. Text contrast at least 4.5:1 on every tint. Visible focus.

## Test
`web/test.html` runs plain JavaScript checks of the pure functions (words from pieces, paint for words to paint per piece, decoding `change`, exact joining) and shows pass or fail. Put the pure functions in `web/core.js` so that `node web/test_core.mjs` can run the same checks.

## Not allowed
Editing outside `web/`, committing, installing packages, network downloads, extra features, invented claims about the model. End with a report: what changed, how to test it, what you are unsure about.
