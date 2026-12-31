1. **False positive verdict — `scripts/reading_test.py:72–73`.** “It is the drug, not just any push” can pass even when reading fails every quality check. I reproduced this with all 28 new answers broken. Require `helps and twin["stock"] - new["stock"] >= 5`. Add a regression assertion at `tests/test_reading.py:103`.

2. **Unfair twin comparison — `scripts/reading_test.py:93,124,73`.** Equal dose does not ensure equal disturbance. Existing measurements in `notes/2026-12-30_log.md:47–55` show a 379× Hallucinogen KL difference. Twins also compute pushes from their own states (`drugs/engine.py:175–179`), so lengths can diverge. Keep the same-dose screening result, but withhold the drug-specific verdict unless controls are KL-matched.

3. **Late failure from rounding — `scripts/reading_test.py:52,128–133`.** Answer-only uses full-prompt prefill, while both other conditions use token-by-token reading. Different bf16 rounding can change greedy sober answers despite passing the initial KL check. Exact equality is checked only after all 35 batches. Use the same token-by-token reading path with zero prompt dose for the answer-only control.

4. **First-token effect missing from KL — `drugs/engine.py:272–275,287–294`.** The first choice can now be drugged, but recorded KL starts with the distribution choosing token 1 and includes the distribution after the last generated token. For screening, compute KL from the distributions that actually chose each emitted token.

5. **30% boundary — `scripts/reading_test.py:124`, `scripts/tune_strengths.py:19`.** Exactly three repeated groups out of ten produces `0.30000000000000004`, incorrectly counting as broken. Compare integer counts directly.

No row, shadow, cache-position, token-kind, first-word selection, GPU watchdog or deadline defect found. All 29 CPU tests passed, plus the whole-screen test with in-memory output. No GPU used.

**NOT OK**