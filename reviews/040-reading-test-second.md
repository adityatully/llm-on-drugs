All five findings are fixed. No new correctness bugs found.

- `drugs/engine.py:67–97,274–305` — Zero-dose reading follows the same path. Rows, shadows, cache positions and `kl_choice` align correctly, including the first emitted token.
- `scripts/reading_test.py:51–84,124–135` — All conditions share the reading path. Verdict thresholds, completeness checks and counts are correct. Twins provide descriptive comparisons only. The 30% boundary passes for every possible answer length.
- `tests/test_reading.py:21–125` — All 30 focused CPU tests passed, plus the whole-screen test with in-memory output.

No files changed. No GPU used.

**OK**