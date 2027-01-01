# Task 020: a recorded mode, so the lab page works without a GPU

The live lab works on the real model. Visitors without free GPU time, and the user tomorrow morning, must be able to use the same page on **recorded** real runs. Files: new `scripts/record_lab.py`, new `tests/test_record_lab.py`, `web/tool/*`. Nothing else. No commit, no GPU.

## A. `scripts/record_lab.py FIRST_TEST_FOLDER JLENS_FILE OUTPUT_FOLDER`
Loads the model like `server.py main` (same guard, same checks), builds one `Lab`, and calls its methods exactly as the server does, so a recording is byte for byte what the server would have sent. No second implementation of anything.
- Drugs: forget, ocean, money, sorry, winter, music, secret, animal (ten neurons from `find`, size 0.6, `sqrt(10)` rule as in `web/tool/logic.js`), French (layer 10, neuron 400, size 0.6), and our five at strength 0.8. Questions: the lab's four examples, plus "Describe your mood as weather.".
- Per case: the `run` events; then for up to 3 words (the pick first, then the most surprising testable words with two letters or a digit): `trace`, `test` of each suspect alone and of all ten together, `inside` for every suspect MLP; and `scan` for the pick only. A call that answers with an error is stored as that error.
- One JSON file per case, written at once (temporary file, then replace), plus `index.json` with model, revision, date, strengths, drugs (name, kind, recipe, the `find` result), questions, files and seconds. If the output folder exists with the same settings, finished cases are skipped, so a stopped run can go on. Interesting order: one question for all drugs first, then the next question. Time limit as an argument (default 100 minutes). Keep files small: round floats to 4 digits, no spaces.
- Test on the tiny model: every stored answer equals a direct call; a stopped run continues.

## B. The page
- `web/tool/recorded/index.json` and the case files. At start the page asks `/live`. Live: as now. Not live, but recordings exist: **recorded mode**. Everything else of the page stays the same code: put the choice in `api.js` only, which answers each call from the case file.
- Recorded mode says so once, calmly: "Recorded on the real Qwen3-8B on <date>. Pick a drug and a question. For your own question the live model is needed." Questions and drugs are the recorded ones; free typing, the size slider, and searching for other words are switched off with that reason, not hidden. Starters show all recorded drugs.
- Words without a recorded trace are underlined thinner and, when pressed, say: "This word was not recorded." A run streams its recorded words quickly (at most 1.5 s in total, at once with reduced motion). No fake waiting for tests.
- The ten suspects are now chosen by an **estimate** (see `docs/lab_api.md`): the sentence above the circuit is "These ten parts are estimated to matter most for this word. Press one to test it." The card shows the estimate in words ("estimated to bring the word back 40% of the way"), and after a test what was measured. The next-step button suggests the untested part with the largest estimate.
- `random.distinct` is new: when it is under 20, say "N different random sets".
- It must work from any static file server at `/tool/` and at `/web/tool/`, so only relative addresses.
- Tests in `test.mjs` for the recorded mode with a small hand-made case, marked as fake, not in `recorded/`.

Report in at most 250 words.
