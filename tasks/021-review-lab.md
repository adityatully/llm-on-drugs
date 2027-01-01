# Task 021 (read only): review the whole lab before people use it

Written by other sessions tonight: `web/tool/*`, `scripts/record_lab.py`, `drugs/suspects.py`, the prefix reuse in `drugs/part_test.py` and `drugs/lab.py`. Contract: `docs/lab_api.md`. Results: `results/make_trace/`, `results/suspects/`. Rules: `AGENTS.md`, `CLAUDE.md` sections 7, 8 and 11.

Look for, worst first, with file, line, a concrete failing case and the smallest fix:
1. **Sentences on the page that say more than was measured**, or that a visitor will misread (test of one word, estimate against measurement, random sets with few different ones, "J-lens" named, late MLPs, a right word that returned by chance, scan winners chosen after looking).
2. **State bugs:** a late reply of an old run, switching drug or question during a run, a word pressed twice, live and recorded mode, Back, a shared link with a broken or hostile recipe, localStorage full or broken.
3. Any place where data reaches the page other than through `textContent`.
4. Accessibility: keyboard, focus after each step, names of the circuit's parts, contrast, reduced motion, 360 px.
5. `suspects.py`: is the estimate what the comment says? A case where it is badly wrong and the page would not show it?
6. Is the selection of results in `results/suspects` fair, and does the sentence "the better pointer works in 9 of 15 new cases, the old one in 1 of 15" hold?
Run `node web/tool/test.mjs` and small throwaway checks in a temporary folder. Do not edit the repo. At most 700 words.
