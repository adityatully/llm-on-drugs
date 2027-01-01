# Task 013: the lab server

Goal: the calls of `docs/lab_api.md` on top of the existing engine, so a visitor can make a drug, run it, and trace one wrong word. Read `AGENTS.md`, `docs/lab_api.md`, `drugs/engine.py`, `drugs/recipe.py`, `drugs/part_test.py`, `drugs/stream.py`, `server.py`, `tests/test_server.py`, `scripts/make_trace_test.py` (the J-lens maths; another worker is editing that file now, so copy the maths, do not import it).

Files you may change: new `drugs/lab.py` (all model work), new `tests/test_lab.py`, and `server.py`. Nothing else. No commit, no GPU, no installs. Do not change the behaviour of the old page and `/run`; `tests/test_server.py` must pass untouched.

- `drugs/lab.py`: class `Lab(engine, tok, eos, drugs, lens, residual_norm)`, with `run` (generator of (event, body)), `trace`, `test`, `scan` (generator), `inside`, `find`, `neuron`. Use `test_parts` for tests and scans. Use three rows for a run (normal, drugged, shadow), like `stream`. Batch of 32 in tests.
- The J-lens is a dict `{layer: [4096, 4096] fp16 on the CPU}` for layers 0 to 34, `h_final ~ J_l @ h`, h = output of block l. Layer 35 uses the identity. Move one layer at a time to the GPU. `lens=None` must work: then find, neuron and inside say "The word clues are not loaded." (inside still returns the neurons with empty `reads`).
- `residual_norm [L]`: mean length after each layer over the prompts in `drugs/calibration_texts.json`, measured at start.
- `inside`: activations are the input of `mlp.down_proj`. Capture them with a hook during one replayed step, drugged and sober on the same words.
- Links: one `engine.step` with one repaired row per `from` part is enough. Mind traps: compare with the change of the unrepaired drugged row in the same batch; rounding; a part whose change is tiny.
- All input is from strangers: validate types, sizes and ranges, refuse bool as int, NaN, unknown keys. Never echo input in an error. Errors from `test_parts` become one plain sentence for a visitor.
- `server.py`: the routes, the same checks as `/run`, one lock for the GPU, usage `python server.py FIRST_TEST_FOLDER [PORT] [JLENS_FILE]`. Serve the new page: every `.html .css .js .json .woff2` file in `web/tool/` under `/tool/`, `/tool/` itself gives `index.html`, plus `/tool/french.json` from `web/lab/french.json`. No path tricks. The key address must work for `/tool/?key=...` too.
- Also `python server.py --tiny [PORT]`: a tiny random model on the CPU with the byte tokenizer of `tests/test_server.py`, so the page can be tested against the real code without a GPU. `/live` then has `"tiny": true`, so the page can say that the text means nothing. Put the tiny model into `drugs/tiny.py` (you may add this file).
- Tests, on the CPU: each call against a slow, independent reference (surprise, suspects with the right index, links, inside, find with a planted neuron, test against a hand-made repair with `compare_run`), strength 0 gives the same answer, expired and unknown runs, bad input, a visitor who leaves frees the model, two visitors.

Run `.venv/bin/python -m pytest -q tests`. End with a report of at most 300 words: what you built, test output, what you are unsure about.
