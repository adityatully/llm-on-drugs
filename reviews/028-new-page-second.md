1. **High — Point 4 remains partially broken.** `web/mind.js:83–87,413,440`. At minimum phone quality, Node found two missing heads. Layer 8, head 9 is the strongest change in `be-you`, Deliriant 80%, token 19. Reserve one point per component before shuffling the remainder. Test the minimum rendering share.

2. **High — Point 8 still corrupts answers.** `web/core.js:97–105`. Node reproduced `2**-3` becoming `2-3`, `x**y` becoming `xy`, and `(x+1)*2` becoming `(x+1)2`. Strip only paired emphasis delimiters. Preserve unmatched stars.

3. **Medium — Point 7 leaves stale measurements visible.** `web/app.js:291–294`. A zero map following a nonzero map retains the previous “Now” claim. Remove `on` when `event.top` is null.

4. **Medium — Point 8 misses initial keyboard focus.** `web/app.js:465–470`. With `Intro\n\n### Title`, the initial tab stop is the invisible heading marker. With `### Title`, the marker takes the sober lock. Initialize focus and locking from visible words.

5. **Medium — Point 10 still overlaps with fallback fonts.** `web/style.css:264–276`. At 320px, each trip button gets 60.8px. Arial Bold measures “Hallucinogen” at 72.2px even at 11.5px. Use two rows on narrow screens.

6. **Low — Canceling Paint leaves inactive controls.** `web/app.js:450`. Words retain button roles, dose labels and a tab stop. Call `showSober(question.normal)` after `endPainting()`.

Points 2, 3, 5, 6 and 9 look fixed. Home focus is fixed. `node web/test_core.mjs` passed all 17 checks. Physical-phone rendering remains unverified.

**NOT OK**