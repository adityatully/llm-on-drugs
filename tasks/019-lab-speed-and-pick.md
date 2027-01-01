# Task 019: the lab on the real model: faster, and a better first word

First live try on the real Qwen3-8B worked. Measured: run of 100 words 11.2 s, trace 11.0 s, test 3.8 s, inside 3.5 s, find 1.1 s. A batch of 35 rows for one word takes about 1 s, a step of 3 rows about 0.08 s.

Files you may change: `drugs/lab.py`, `drugs/part_test.py`, `drugs/suspects.py` (written by another session; it may still add tests, so change as little as possible there), `server.py`, `docs/lab_api.md`, `tests/test_lab.py`, `tests/test_part_test.py`. No commit, no GPU.

1. **Replay once.** trace, test, inside and scan of the same (run, word) all replay the same frozen words on the same two rows [sober, drugged]. Keep that state (keys, values, position) for the LAST (run, word) only, and let `test_parts`, `estimate`, links and `inside` start from it through one optional argument (for example `prefix=`). Without the argument nothing changes. The results must be bit for bit the same as without it: test that on the tiny model. The kept state must never be changed by a later step, must be freed when another word is traced, the run expires, or an error occurs, and must not be shared across runs. At most about 0.1 GB for two rows.
2. Look for other waste in the time of `trace`, and say what is left.
3. Lab answers stop at **64** new tokens (the old page keeps 100). Long answers mostly end in loops, and they are slower.
4. **pick:** first the earliest testable word outside repeated text with at least 4 letters, or a digit, and surprise >= 3. If there is none: the most surprising one as now. A broken answer may have a pick too: `broken` is only a notice, because the text before the loop is often good. Update the contract.
5. Add `"done": bool` to nothing and no other features.

Run `tests/test_lab.py tests/test_part_test.py tests/test_suspects.py tests/test_server.py`. Report in at most 200 words.
