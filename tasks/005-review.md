# Task 005 (worker: review): break the neuron drugs and the one-word part test

Read-only. Read `AGENTS.md`, `tasks/002-recipes.md`, then the uncommitted changes: `git diff drugs/`, `drugs/recipe.py`, `drugs/part_test.py`, `tests/test_recipe.py`, `tests/test_part_test.py`. Ignore `web/`.
This code will run on Qwen3-8B in bf16 (36 layers, 4096, 32 heads, 12,288 neurons, 24 GB GPU, model 16.4 GB). Its numbers will be shown to the public as evidence. Look for errors that the tiny fp32 tests cannot show. In particular:
1. Does a repaired row in bf16 differ from the drugged row only by the repair? The repaired path projects in fp32, the normal path in bf16. Can that alone give a wrong `back`, and how large? Propose the smallest fix.
2. Is "here" really the same state as a full replay, for K/V, positions, the reading dose and the shadow row?
3. Memory and time with 32 rows, prompts of 200 tokens and answers of 100 tokens: does it fit, is anything needlessly slow?
4. `back` when the gaps are close together, and words that differ only because of rounding.
5. Are the controls fair: same number, same push length, never an original part? For `scale` the random neuron may hardly fire. Is that a fair control, or does it need the engine's twin with equal length?
6. Hostile recipes: anything that passes `check_recipe` and then crashes, hangs or explodes (NaN) the engine?
7. Off-by-one of step, word and dose. Rows 0 and 2 stay sober. Batch rows do not mix.
Report each finding with severity (serious, medium, small), file and line, a concrete failing case, and the smallest fix. Say clearly what you checked and found right. Do not suggest new features.
