**Four findings remain partially fixed** in `172516b`.

| # | Verdict | CPU bf16 result |
|---|---|---|
| 1 | Fixed | No-op repairs, full undo, twins, `"out"` pushes and repair precedence passed. |
| 2 | **Serious — partial** | Tied winners and infinite gaps still pass. |
| 3 | **Medium — partial** | Batch padding works. Inconsistent baseline gaps still pass. |
| 4 | Fixed by clarification | Scale control remains 2,115× weaker. Documentation correctly directs equal-strength comparisons to twins or placebos. |
| 5 | **Medium — partial** | Overlaps prevented, but feasible controls can be rejected. |
| 6 | Fixed | Repeated fp32 matrix conversions eliminated. |
| 7 | Fixed | 640-neuron control computed norms once. |
| 8 | **Small — partial** | `test_parts` validates indices. Direct engine calls still accept invalid ones. |
| 9 | Fixed | Both reading modes reject prompts without visitor tokens. |

### Remaining failures

- **Serious · `drugs/part_test.py:74–88`** — Layer 0, neuron 35, `add=-4`, dose 1, word 1. Tokens 1 and 117 both score `1.0625` in bf16. Default checks accept the comparison. Synthetic overflow also returns `back=NaN`, `noise=0`. Reject tied compared logits and nonfinite gaps or recovery values.
- **Medium · `drugs/part_test.py:83–93`** — Simulating second-batch baseline drift from `1.1056` to `2.2112` returns both gaps with zero recovery against a single reported baseline. Reject inconsistent baseline gaps across batches.
- **Medium · `drugs/part_test.py:131–137`** — Production dimensions, seed 1, layers 0–8 plus MLPs 9–17. The sampler exhausts 1,000 attempts despite layers 18–35 providing a valid assignment. Sample from eligible layers directly.
- **Small · `drugs/engine.py:76–84,148–155`** — Direct repair of neuron `-1` undoes an `add=10` on neuron 95. Layer 6 is silently ignored. Validate indices in `Engine.start`.

**Regression check passed.** Against `172516b^`, scores, measurements and KV caches were bit-identical in fp32 and bf16 with 1, 3, 18 and 35 rows. Mixed 59-row repairs also passed reordering and independent replay checks.

253 tests passed. One unrelated reading test required writable temporary storage. No files changed. CPU only.

## What was done (lead)
- Nonfinite scores, drifting baselines between batches, random sets that exist but were not found, and wrong indices in the engine: fixed, with tests.
- Tied bf16 winners: not rejected on purpose. The two words are also compared in fp32, where the sober gap must be negative, the drugged gap positive, and both at least 0.5 apart. A tie that passes this is a real difference that bf16 rounds away.
