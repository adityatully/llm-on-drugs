OK TO RUN

Verified the documented invocation parses 14 questions × 3 doses × 8 drugs = 336 answers. Locked defaults remain unchanged.

- `scripts/step1_answers.py:121` silently discards extra arguments. Space-separated doses would run only the first dose. Reject excess arguments.
- `scripts/sober_check.py:64` still rejects `self_questions.md` when invoked directly. Pass the appropriate `locked` flag if standalone sober runs are intended.

Neither issue blocks the documented Step 1 command. No late-crash or settings-mixing regression found.