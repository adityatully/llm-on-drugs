# Task 017: fix the lab server

Files you may change: `drugs/lab.py`, `tests/test_lab.py`, `server.py` (only for point 6). Another session writes `drugs/suspects.py` at the same time. No commit, no GPU.

1. Fix all seven findings in `reviews/050-lab-server.md`, each with a test that fails on the old code. Random sets: copy the sampler of `random_sets` in `scripts/make_trace_test.py` (nearest 8 eligible layers), independent of the order of the parts. If there are fewer than 20 different sets, still return 20 draws, and add `"distinct": n` inside `random` (also add it to `docs/lab_api.md`, the only change there).
2. Links only between parts with a real change: `before` at least 0.05 and at least 5 times what an unrepaired drugged row differs from its twin row in the same batch.
3. Suspects now come from `estimate` (see `docs/lab_api.md`). Use `from .suspects import estimate`, with this signature:
   `estimate(engine, prompt_ids, kinds, drug, tokens, i, dose, read_dose=None, points=(0.0, 0.5, 1.0)) -> {"score": tensor [L, H+1] on the CPU, "sober_word": int, "drugged_word": int}`, score = estimated `back` of `test_parts` for every part alone. It raises ValueError for a word that cannot be measured. Until the file exists, test with a fake put in by monkeypatch, and import it inside the function.
4. Every call must free what it allocated, also after an error: no cache of a past call may stay alive except the engine's own last one.

Run `.venv/bin/python -m pytest -q tests/test_lab.py tests/test_recipe.py tests/test_part_test.py`. Report in at most 200 words.
