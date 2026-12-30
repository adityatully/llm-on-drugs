# Review 022: the three candidate drugs, 2026-12-30

Three rounds by Codex, before any GPU run. Everything under rounds 1 and 2 was fixed. From round 3, "grey" was replaced. An answer of only spaces is not treated as an error, because it can be a real drug effect.

## Round 1

1. **High — `drugs/candidate_texts.json:138–263`, `drugs/candidates.py:191–196`.** Synesthete’s held-out check rewards sentence structure. A nearest-mean classifier using only counts of “was”, “and” and “of” correctly classified **10/15 held-out sentences**, against 3/15 expected by chance. Every held-out sound sentence contains “and”, every sight sentence omits it, and every touch sentence uses “was” twice. Balance grammatical templates across senses in both splits before calibration.

2. **High — `scripts/candidates_test.py:95–99`.** The public shuffle seed and fixed generation order reveal every blind label. I reconstructed **192/192** drug, strength and control assignments without reading the key. Use `random.SystemRandom().shuffle(order)` and retain the mapping exclusively in `key.json`.

3. **High — `scripts/candidates_test.py:62–64,77–84,93–99,115–117`.** The advertised 14-minute hard stop does not exist. Calibration is unrestricted, and the deadline is checked only between batches. Timeout can omit controls and both refusal probes while reporting `ALL DONE`. I reproduced successful completion with zero answers using a simulated clock. Enforce an independent process deadline and exit unsuccessfully whenever batches are missing. Preserve completed checkpoints.

4. **Medium — `scripts/candidates_test.py:81–90`, `docs/candidates.md:34`.** Giving each control the same four strengths does not establish comparable KL. The decoy removes projections with potentially different variance, and twins develop their own activation histories. The blind file contains no KL matching information. Before blind evaluation, pair answers by measured KL within each question and drug, rejecting unmatched comparisons.

5. **Medium — `scripts/candidates_test.py:70–74,84`, `scripts/first_test.py:94–100`.** Dose-zero checks use three rows, and inherited GPU validation covers only three and seventeen. The actual 25-row bf16 configuration has never passed the required sober-score comparison. Repeat the existing rounding check with 25 rows before screening.

6. **Low — `docs/candidates.md:17`, `drugs/candidates.py:62,108`.** Echo thresholds absolute activation magnitude, retaining large negative values too. The document describes an upper percentile of activation. Explicitly specify `|h| > percentile99(|h|)` to match the implementation.

**Verification:** All 21 candidate CPU tests passed. The in-memory tiny-bf16 screening completed all 192 configurations. No GPU timing or peak-memory measurements were made. No files changed.

**DO NOT RUN.**
## Round 2

1. **High — `drugs/candidate_texts.json:138–263`, `tests/test_candidates.py:168–173`.** Synesthete still leaks grammatical cues. A nearest-mean classifier counting only words ending in `ing` and `y` scored **10/15**, exactly the acceptance threshold. Every held-out sound sentence has two `ing` words. Balance these endings across senses in both splits.

2. **High — `scripts/candidates_test.py:141–149`.** The deadline remains unreliable. Closing stdout caused the timeout callback’s `print()` to raise, and the process exited **0** instead of 4. A blocked log or GIL-holding operation can also delay termination. Use an independent watchdog process that terminates the worker without logging first.

3. **Medium — `scripts/candidates_test.py:56–59`.** Negative KL from fp32 rounding crashes `math.log()` against positive KL. I reproduced a KL of −6.83e−8. The 1.5× boundary is asymmetric too: 2 versus 3 fails, while 3 versus 2 passes. Require positive finite KL and compare `max(a,b)/min(a,b) <= limit`.

4. **Medium — `scripts/candidates_test.py:103–125`.** The 25-row rounding calculation is correct, but failure still permits all 192 screening runs. Check the limits immediately after saving the measurement and exit 1 on failure.

5. **Medium — `scripts/candidates_test.py:99,114–130,169`.** Empty answers pass completeness and finiteness checks. Under `python -O`, failed dose-zero checks also become unconditional successes. Require nonempty answers and explicitly check `all(same.values())`.

**Fixed:** unpredictable shuffle, Echo documentation, and nonzero exit for missing batches.

**Verification:** All 21 CPU tests passed. Tiny-bf16 25-row rounding passed. No GPU use or file changes.

**DO NOT RUN**
## Round 3

**No GPU-run blockers found.** Four fixes hold. The grammatical-cue fix has one minor test failure.

- `scripts/candidates_test.py:144–148` — Closed stdout now produces exit 4. The external `timeout -k 5 870` covers a stalled Python timer.
- `scripts/candidates_test.py:54–60` — Invalid KL values are excluded. Both directions of the 1.5× boundary pass.
- `scripts/candidates_test.py:104–107` — Failed rounding saves the measurement and stops before screening.
- `scripts/candidates_test.py:100,117–132` — Empty token sequences fail completeness. Dose-zero failures stop screening even under `python -O`.

**Known limits**

- `drugs/candidate_texts.json:218`, `tests/test_candidates.py:174` — “grey” violates the new ending rule. Replace it with “dim”. Verified this passes the test in memory. The original `ing`/`y` classifier now scores **3/15**. Across word lengths, prefixes, suffixes, character n-grams, vowel counts and spelling patterns, the strongest probe scored **6/15**, below 10/15.
- `scripts/candidates_test.py:132` — Whitespace-only decoded answers can still pass. Add `a["text"].strip()` to the check.

**Verification:** 21 CPU tests passed, one failed as described. Tiny-bf16 25-row rounding passed. No GPU use or file changes.

**OK TO RUN**