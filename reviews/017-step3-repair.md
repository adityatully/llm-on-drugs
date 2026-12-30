# OK TO RUN

For an exploratory repair experiment. The implementation looks sound, but several issues limit what the results establish.

- **High — `scripts/step3_repair.py:48–56`**. Only the 40 most changed parts are tested. A valuable repair can have modest change. Selecting and scoring winners on the same text also inflates apparent effectiveness. **Fix:** Call it “best of 40 screened” and validate winners on held-out questions.

- **High — `scripts/step3_repair.py:21,24–26,67`**. Positional agreement penalizes every subsequent token after an insertion, rewards the guaranteed sober first token, and confuses identical wording with recovery. The 60-token cap truncates Q4’s 65-token sober answer. **Fix:** Use 100 tokens, exclude token zero, report improvement over unrepaired agreement and check answer correctness separately.

- **Medium — `scripts/step3_repair.py:29,52–53`**. Equal dose gives unequal damage. Step 1 Q4 at 0.6 had mean KL 0.025 versus 1.120 for Depressant and Deliriant. Near-zero baseline KL also makes percentage recovery unstable. **Fix:** Match baseline KL for cross-drug comparisons and reject negligible denominators.

- **Medium — `scripts/step3_repair.py:33–47`**. Saved tokens and maps are accepted without verifying Step 1 settings. **Fix:** Check model revision, calibration, strengths, questions, seed and exact dose against saved settings.

- **Low — `scripts/step3_repair.py:55–60`**. Top individual layers need not form the best combination. **Fix:** Label combinations “top individually ranked layers.”

**Engine checks passed by inspection.** Shadow pairing, finished-row isolation, part indices, pre-projection head repair, MLP timing, greedy decoding and next-token KL alignment are correct. Residual injections intentionally survive parts-only repair.

**Memory — `drugs/engine.py:73–74,103–104,308`**. Estimated KV cache is 0.99 GB for 78 rows × 86 positions. With 16.4 GB weights and CPU measurement storage, 24 GB looks sufficient.

Read-only review. No GPU use, downloads or edits.