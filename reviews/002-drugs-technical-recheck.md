1. **Blocker — Placebo, line 98.** `change` is already a scalar normalized norm. Subtracting the injected vector from it is undefined, and subtracting its norm gives the wrong result because norms are nonlinear. **Fix:** compute `norm(out_drug - out_shadow - delta) / typical_norm` before aggregation. For placebo, subtract `Q * delta` instead.

2. **High — Hallucinogen S, line 50.** The proposed direction does not guarantee flatter predictions. Even with a linear decoder, the logit change is proportional to `W_U W_Uᵀ (p_T - p_1)`. Correlated unembedding rows can move individual logits in unintended directions. Final RMSNorm and subsequent layers complicate this further. **Fix:** define both distributions as normalized over the same top 50, decode through final RMSNorm, use the gradient of cross-entropy against the detached flatter target, and skip near-zero gradients. Verify achieved flattening separately from semantic relatedness.

3. **High — Anaesthetic placebo, lines 71 and 90.** At full suppression, an MLP output `h` becomes zero. Its matched placebo becomes `h - Qh` at identical inputs, with expected squared norm `2‖h‖²`. The control systematically amplifies activity while the drug silences it. **Fix:** add a control with identical suppression strength and duration but randomized window timing to isolate the timing mechanism.

4. **Medium — Euphoric, lines 78–79.** For negative `q`, the resulting projection is `(1-a*c1)*q + a*c0`. At full dose with `c1=1`, every negative projection becomes positive when `c0>0`. The stated neutral region is also undefined. **Fix:** specify a deadband and cap the combined shift at `-q` for negative inputs if softening without reversal is intended.

5. **Medium — Depressant, line 43.** Unbounded `b` permits sign reversal when `b*a > 1`. **Fix:** constrain `0 ≤ b ≤ 1`.

6. **Medium — Dissociative, line 56.** The eligible historical set can be empty, making `mean_k` undefined. **Fix:** bypass the transformation when no eligible valid source exists.

7. **Low — Hallucinogen N, line 49.** `r` remains undefined in this draft. **Fix:** specify a seeded, isotropic unit vector per layer and token.