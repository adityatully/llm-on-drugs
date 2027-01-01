# Task 002 (worker: model): drugs made of neurons, and a test for one part at one word

Read `AGENTS.md`, `drugs/engine.py`, `drugs/mechanisms.py`, `drugs/amnesia.py`, `tests/conftest.py`, `tests/test_engine.py`. Another worker is changing `web/` now: do not touch it.

You may change: new `drugs/recipe.py`, new `drugs/part_test.py`, small additions in `drugs/engine.py` and `drugs/__init__.py`, new `tests/test_recipe.py`, new `tests/test_part_test.py`. Nothing else. Everything that exists must behave exactly as before.

## A. `drugs/recipe.py`: a drug as data, never as code
A recipe is a JSON object from a stranger. Treat it as hostile input.
```json
{"format": 1, "name": "Paris", "when": "both", "blocks": [
  {"kind": "neurons", "layer": 10, "neurons": [400], "mode": "add", "amount": 12.5},
  {"kind": "neurons", "layer": 20, "neurons": [5, 77], "mode": "scale", "amount": 4.0},
  {"kind": "heads", "layer": 24, "heads": [27, 3], "amount": 0.0}]}
```
- `check_recipe(recipe, n_layers, n_heads, n_neurons) -> recipe`: raises `ValueError` with one plain sentence. Unknown or missing keys, wrong types (`True` is not a number), NaN, infinity, duplicates, out-of-range numbers, more than 10 blocks, more than 64 neurons per block, a name that is empty or longer than 60 characters, `when` not in `reading | answering | both`. Limits: `add` amount in [-400, 400], `scale` amount in [-10, 20], heads amount in [0, 1]. The same neuron or head may appear in one block only.
- `class RecipeDrug(Drug)`. With dose `a` (0..1), for one row at one token, `h [M]` = sober neurons (M = 12288):
  - `scale`: `h_i * (1 + a * (amount - 1))`. It acts only where the neuron fires by itself.
  - `add`: `h_i + a * amount`. This adds `a * amount * w_i` to the MLP output, `w_i = down_proj.weight[:, i] [4096]`: a plain steering vector.
  - heads: `z[h] * (1 + a * (amount - 1))`, through the `heads` hook.
  - Compute in fp32, round once. All other neurons and heads keep exactly their values. Return None in layers that the recipe does not touch.
- `push_amount(model, layer, neuron, length) -> float`: the `add` amount whose push has that length, `length / norm(w_i)` in fp32.
- `other_neurons(recipe, model, seed) -> recipe`: the control. Each neuron is replaced by a random other neuron of the same layer that the recipe does not use, without repeats. For `add`, the amount is divided so that each single push `amount * w_i` keeps its length. A block with several neurons must then be split into blocks with one neuron each, so the control may have more than 10 blocks: give `check_recipe` a `limit=10` argument for that. Blocks with `scale` keep the amount. Heads: random other heads of the same layer, same amount. If a layer has too few other heads, raise ValueError. Seeded with `seeded(...)`, never the global generator.
- `doses(recipe, kinds, max_new, level) -> (read_dose or None, dose)`: `reading` = `reading_dose(kinds, level)` and zeros for the answer; `answering` = None and `[level] * max_new`; `both` = both.

## B. Neuron repair in `drugs/engine.py`
New field `Row.repair_neurons: frozenset` of `(layer, neuron)`. In that layer the neuron gets the value of the shadow row: after the row's MLP output is known, add `W[:, S] @ (h_shadow[S] - h_row[S])`, where `h_row` are the neuron values this row really used (after its drug, if it returned "neurons"; if it returned "out", use the row's own sober neurons). fp32, rounded once. A whole-MLP or whole-layer repair wins over it. Keep `dm` honest: if the drug's own push is partly undone, `dm` must be what the drug still adds after the repair. The same assertions as for other repairs apply (needs a shadow, no placebo of a repaired row). With an empty set nothing changes, bit for bit.

## C. `drugs/part_test.py`: which parts bring the sober word back?
The drugged answer is written and frozen: `tokens [T]`. At one word, `i >= 1`, the drug chose `tokens[i]`. Step `i - 1` reads token `i - 1` and its scores choose word `i` (see the header of `engine.py`).
`test_parts(engine, prompt_ids, kinds, drug, tokens, i, dose, tests, when="here", read_dose=None, batch=32) -> dict`
- `tests`: list of sets. Members: `("part", layer, part)` with part 0..H-1 = head, H = MLP; `("neuron", layer, neuron)`; `("layer", layer)`.
- Every run reads the same frozen tokens. `when="here"`: the set is sober only at step `i - 1`. `when="always"`: at every step of the answer up to there, and also while the prompt is read if `read_dose` is given.
- For "here", do not replay per test: run sober and drugged rows once up to step `i - 2`, then copy their caches into one batch for the last step. Do not change the saved caches, so the next batch starts from the same state.
- Returns: `sober_word` (the sober shadow's best token at that step), `drugged_word` (= `tokens[i]`), `gap_sober`, `gap_drugged`, `gap [N]`, `back [N]`, `top [N]` (the best token with that repair).
  `gap = score[drugged_word] - score[sober_word]`, in fp32. `back = (gap_drugged - gap) / (gap_drugged - gap_sober)`: 0 = nothing, 1 = fully back.
- Raise ValueError with a plain sentence if both words are the same, if `i` is out of range, if the drug keeps a memory (`stateful`), or if the drugged model does not choose `tokens[i]` there (the frozen text does not belong to this drug).
- `random_like(tests, n_layers, n_heads, n_neurons, seed)`: for each set, a random set with the same number of members of each kind. Heads: same layer, another head. Neurons: same layer, another neuron. MLPs and layers: another layer. Never a member of the original set.

## Tests (CPU, tiny model of `conftest.py`, greedy)
1. Dose 0: same as no drug, bit for bit. Rows 0 and 2 stay sober with the drug on.
2. `add` on one neuron equals adding `a * amount * w_i` to the MLP output (fp32, tolerance 1e-4), and `scale` with amount 1 changes nothing.
3. Repairing all neurons of a layer equals repairing its MLP. Repairing every neuron that an `add` recipe touches gives the sober scores. `repair_neurons=frozenset()` is bit-identical to before, for all existing drugs.
4. `other_neurons`: same lengths, no original neuron, same seed twice is identical.
5. `check_recipe`: every rule above has a failing example.
6. `test_parts`: "here" gives the same scores as a slow reference that replays the whole text with `compare_run`-style rows; "always" the same; batch size 1 and 32 agree; order of tests does not matter; repairing all parts of all layers gives `back` = 1 for a RecipeDrug; an empty set gives 0.
7. bf16: the drug still acts, and dose 0 is still exact.
Run the whole suite: `.venv/bin/python -m pytest -q -x tests`. It must pass.

## Not allowed
GPU, downloads, installs, commits, edits outside the files above, extra features. End with a report: what changed, how to test, what you are unsure about.
