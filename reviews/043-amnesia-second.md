Four of six fixes are complete. Two remain incomplete, and one test is flaky.

- `scripts/amnesia_test.py:70,178–180` — A positive verdict is still saved before all checks pass. Reproduced a positive verdict with only 105 of 140 answers. A failed probe check also cannot suppress it. Compute checks first and require `all(checks.values())` before issuing a verdict.
- `scripts/amnesia_test.py:81` — `missing()` accepts uppercase `PRIYA`, but `places()` misses it. The attention diagnostic silently excludes valid matches. Add `re.I` to `finditer`.
- `tests/test_amnesia.py:189,199` — The tiny-model test failed once with `KeyError: 'heads_that_look_at_the_name'`, then passed on rerun. Its fallback name need not occur in the answer. Use a fixture guaranteeing a matching name after token zero.

CPU tests with in-memory output yielded 19/20, then 20/20. No GPU used or files changed.

**NOT OK**