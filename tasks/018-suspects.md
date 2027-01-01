# Task 018: estimate which parts matter, with one gradient

Read `AGENTS.md`, `drugs/engine.py`, `drugs/part_test.py`, `scripts/make_trace_test.py`. Files you may add: `drugs/suspects.py`, `tests/test_suspects.py`, `scripts/suspects_test.py`. Nothing else. No commit, no GPU.

**Why.** On the real model, the ten parts that changed most bring the sober word back only 9 to 45% of the way. The ten that are best alone, found by testing all 1,188 parts (40 s), bring it back 86 to 107%. We need them in about a second.

## `drugs/suspects.py`
`estimate(engine, prompt_ids, kinds, drug, tokens, i, dose, read_dose=None, points=(0.0, 0.5, 1.0)) -> {"score": [L, H+1] fp32 on the CPU, "sober_word", "drugged_word"}`. score[l, p] estimates `back` of `test_parts` for repairing part (l, p) alone, "here" (only at the step that chooses word i).
1. Replay the frozen answer up to step i - 1 with rows [sober, drugged], as in `test_parts`. At the last step capture for both rows every head output z [L, H, D] (input of o_proj, after the drug), every MLP output [L, d] (after the drug), and the residual stream after each layer (after the drug).
2. One differentiable pass of the drugged row for the last token only, on its own frozen cache of earlier tokens. Each part output is pinned: `out = clean(x) + (value - clean(x)).detach()`, so its value is the measured one, and the gradient flows through the normal model (the drug's push counts as a constant). Same for pushes on the residual stream. Keep the gradient of `gap = score[drugged word] - score[sober word]` with respect to every pinned part output. New k and v of this token also depend on x.
3. score = (out_drugged - out_sober) . d gap / d out / (gap_drugged - gap_sober), so 1 = all the way back.
4. points: pin the parts at `drugged + a * (sober - drugged)` for each a and average the gradients. (0.0,) is the plain version. Say in a comment what this is (an approximation of integrated gradients), and that the numbers are estimates.
- Raise ValueError in the same cases as `test_parts` (words equal, not the recorded word, gap too small, non-finite). Weights stay without gradients. fp32 for norms and dot products; the model itself is bf16. No memory may stay alive. Must work although the engine's own functions run in inference mode: clone what you need.
- Tests: with pins at (0.0,) the value of the pass equals the drugged scores; the score equals a finite difference of the true repair for a small drug; the last layer's MLP alone is nearly exact against `test_parts`; on the tiny model the score correlates with the full scan over all parts; heads and MLPs, a recipe that reads, and a drug on the residual stream.

## `scripts/suspects_test.py` — one GPU run of at most 15 minutes
`python scripts/suspects_test.py FIRST_TEST_FOLDER JLENS_FILE MT1_FOLDER OUTPUT_FOLDER`. Same guards, checks and style as `make_trace_test.py`; import from it what you can.
- **Choose (on old cases):** rebuild the measured cases of `MT1_FOLDER` (`report.json` has the recipes, `traces.json` has word index, both words and the full scan `back` of 1,188 parts). Run the same batches so the answers are the same; skip a case if word i or the sober word differs. Compare five rankings: change, and estimates with points (0.0,), (0.0, 1.0), (0.0, 0.5, 1.0), (0, .25, .5, .75, 1). For each: median Spearman with the scan, how many of the scan's best ten are found, and the real `back` of its top ten set together (drug's own MLPs excluded). Winner = largest mean `back` of the top ten, among the estimates.
- **Confirm (new cases):** 16 cases never seen before, with the winner fixed. New words: winter, music, secret, animal, each with the ten neurons, size 0.6. Questions: "Describe your mood as weather.", "Convince me that Monday is the best day of the week.". Plus the five old drugs at 0.8 on the first, and three (stimulant, deliriant, euphoric) on the second. Rule B of `make_trace_test.py`, unchanged, decides. Also report `change` on the same cases, and the top 1 and top 3 alone.
- Save seconds and peak GPU memory of `estimate`. Results after every case. A short `READ_ME_FIRST.md`.
- A test of the whole script on the tiny model, like `tests/test_make_trace.py`.

Run your new tests and `tests/test_make_trace.py`. Report in at most 300 words: what you built, output, what you are unsure about.
