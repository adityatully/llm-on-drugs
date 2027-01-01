# Task 015 (read only): review the lab server

Another worker wrote `drugs/lab.py`, `drugs/tiny.py`, `tests/test_lab.py` and changed `server.py`. The contract is `docs/lab_api.md`. Read the traps in `AGENTS.md`, `drugs/engine.py`, `drugs/part_test.py`. Another session is writing `web/tool/` now: ignore it.

Look for real bugs, worst first, with file, line, a concrete failing case and the smallest fix:
1. Wrong numbers: the index of the word and of `change`, surprise, links (are they compared inside one batch, can a link be an artefact of rounding or of a tiny change?), the sober row, `inside` (sign, sober values, norm), the J-lens orientation and layer, `amount_at_1`, random sets and their fairness, a recipe that acts while reading.
2. Claims: does any output say more than was measured?
3. Strangers: bad or huge input, NaN, memory growth, a visitor who leaves during a stream or a scan, two visitors, deadlocks, locks held for ever, prompts in logs or errors, path tricks, the key cookie for `/tool/`.
4. Real model: GPU memory beside a 16.4 GB model with 24 GB in total, bf16, how long `trace`, `test`, `scan`, `find` take, moving lens layers.
5. Tests that would pass although the code is wrong.
Write small throwaway checks if that helps, in a temporary folder. Do not edit the repo. At most 600 words.
