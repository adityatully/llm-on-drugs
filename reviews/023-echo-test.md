# Review 023: the Echo test, 2026-12-30

Two rounds by Codex, before the run. All points were fixed. The last two concern only the analysis, so they were checked with tests and not sent to a third round. With the final rule, a useless drug passes 2.6 to 2.9% of simulated tests.

## Round 1

**High — `scripts/echo_test.py:70`, `scripts/echo_analysis.py:29–39`, `docs/candidates.md:44–45`.** Nearest-KL matching can reuse one control four times. This makes the sign test asymmetric even when Echo and controls are identically distributed. In 100,000 simulated null experiments with 24 questions, independent log-uniform KL between 1 and 1.5, 20% probability of strangeness 1 and otherwise 0, and no broken answers, **9.59% passed** at nominal 5%. I checked the simulation against the actual matcher and analyser. Require mutually nearest KL pairs, excluding ambiguous ties. Update the rule before running and add a regression test for control reuse.

**Medium — `scripts/echo_analysis.py:29–50`, `docs/candidates.md:42`.** The promised result excluding the six screening questions is missing. Echo was selected partly on those questions. Report the same statistics after excluding `self1` IDs 1, 2, 4, 5, 8 and 13. Keep the second set intact.

**Medium — `scripts/echo_analysis.py:17–20,45`, `tests/test_echo_analysis.py:34–36`.** One reader alone can produce a passing result. Scores outside 0–3 also pass. I reproduced both. Require exactly two reader files and explicitly validate IDs and integer scores in range. Replace the assertion with an unconditional check.

### Known limits

- `scripts/echo_test.py:73–78` — Shuffle looks sound. Existing `results/self*/answers.json` exposes normal answers, and screening results expose earlier Echo texts. Give readers only `blind.json` in isolated sessions.
- `scripts/echo_test.py:22,59–69` — At the supplied throughput, 3,680 generation steps plus loading take about 987 seconds, leaving 213 seconds for rounding and overhead before the internal deadline. Plausible, unverified.
- All three analysis tests passed. A shortened tiny-bf16 CPU run successfully round-tripped 224 answers, 128 pair records and 216 blind IDs through JSON and analysis. No GPU use or file changes.

**DO NOT RUN**
## Round 2

**Medium — `scripts/echo_analysis.py:26–31`, `docs/candidates.md:44`.** Ambiguous ties can still match because reciprocal ratios round differently. Echo KL 0.75 with controls 0.5625 and 1.0 gives equally close controls, yet the matcher selects the first. Repeating this across 12 synthetic questions produced a pass. Compare `max(kl1, kl2) / min(kl1, kl2)` directly, require a unique minimum, document tie exclusion and add a regression test.

**Medium — `scripts/echo_analysis.py:37,44,71`.** Passing the same reader file twice still produces a passing result. I reproduced this through the CLI. Reject duplicate files with `Path.samefile()` before loading. Also require `type(r["id"]) is int` because `false` and `0.0` currently pass as ID 0.

Control reuse is fixed. The screening exclusion correctly removes all six specified questions and retains all ten `self2` questions. Integer score validation works. All five focused tests passed.

No GPU use or file changes.

**DO NOT RUN**