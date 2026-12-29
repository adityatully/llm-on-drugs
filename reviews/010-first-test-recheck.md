## Recheck

| Finding | Verdict and evidence |
|---|---|
| 008.1 | **ACCEPTED LIMIT** — `sober_check.py:16,40` polls every 250 ms with a five-second timeout. Manual coordination remains necessary. |
| 008.2 | **FIXED** — `sober_check.py:38–39` exits immediately without logging. |
| 008.3 | **PARTLY** — `first_test.py:17–23,49,145` uses atomic replacement and fresh directories. Calibration lacks fsync. `sober_check.py:80,88` still overwrites directly. |
| 008.4 | **PARTLY** — `first_test.py:81–93` compares live IDs including EOS. Empty historical prefixes still pass. Question 4 remains unverified and ungated. |
| 008.5 | **PARTLY** — `first_test.py:95–131`, `engine.py:265` check effects, repair, placebo differences and zero targets. Missing isolated repairs, repeated seeds and complete zero-dose equality. |
| 008.6 | **PARTLY** — Strict JSON, mood threshold and failure exit added. Reproduced `[0, NaN, 0]` KL reporting zero at `first_test.py:74–76` using finite inputs. `calibrate.py:58–62` leaves band unchecked. |
| 008.7 | **PARTLY** — `engine.py:279–280` offloads incrementally. `first_test.py:69–72,138–139` still stacks reference scores on GPU and omits device-level peak. |
| 009.1 | **PARTLY** — Outcomes matched, but sickness and exhaustion remain polarity-specific (`calibration_texts.json:44,98`). |
| 009.2 | **FIXED** — Recomputed exclusive-word baseline ties all six pairs. |
| 009.3 | **PARTLY** — First-person references match 18/18 across build groups. Numerical imbalance removed. Neutrals remain disproportionately concrete (`:57,75,93`). |
| 009.4 | **FIXED** — `:135` now describes recording weight. |

## NEW bugs

- **High — `first_test.py:95–97`**. Mocked incorrect zero-dose drugged IDs passed every check because `change` stayed identical. Compare both token streams and every recorded tensor.
- **High — `first_test.py:103–108,127–132`**. Mocked completely inactive positive-dose live runs passed because effectiveness uses separate forced runs. Require measurable live effects per drug and dose.
- **Medium — `tests/test_texts.py:13–16,30–33`**. All tests passed after substituting got/lost the job or reversing “happy, never sad” and “sad, never happy.” Validate event identity and affect vocabulary independently of symmetric differences.
- **Medium — `calibration_texts.json:115–147`**. Every held-out neutral is longer than both emotional counterparts, totaling 89 versus 76 words each. Match lengths and test balance.
- **Low — `first_test.py:88–89`**. Strict-prefix mismatch reports `first_difference=None`. Compare with `zip_longest`.

CPU probes only. No files edited, GPU use, installations or downloads.