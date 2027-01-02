# Task 029: fix the drug test after its review

Read `docs/drug_test.md` (changed: letter preference control, averages, closest temperature, missing head twins, null simulations) and `reviews/056-drug-test-code.md`. Fix all seven points in the four files of task 028. Same limits as task 028: no GPU, no ssh, no download, no commit, no other files, no new features.

Details:
- Letter preference is computed in `scripts/drug_test_score.py` from the saved probabilities (the rest of the vocabulary is one class, `1 - sum(p)`), leaving the question itself out. Protect the log against 0. Test: a drug that only shifts letters is equal to this control and never passes, also with the exact case of point 1. A made-up drug that truly finds the record better still passes.
- Null simulations run through the whole `verdict()` with the real parts and layouts. Keep the self check under 30 seconds. Say how many trials you ran and the upper 95% limit of the pass rate. If a null passes more than 1%, do not tune the simulation: report it.
- Head twins: sample eligible sets at random with the existing size limits. Not one fixed nearest match.
- Copying check: at most 10 rows in one batch.
- Question 38: change the clue and the related word so that only one word fits. Keep the key first and a related, a similarly spelled and an unrelated word.
- Add the test for the scored position that the review asks for.

Run the new tests and the full suite with `.venv/bin/python -m pytest`. End with: what changed, test output, anything unsure.
