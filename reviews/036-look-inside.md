1. **High — Wrong strongest part.** `web/app.js:428,496` picks the first maximum from rounded, clipped brightness. Across the recordings, 7,630 of 13,958 single-piece words disagree with the recorded winner. For “say” in Weather, Stimulant 60%, it reports layer 9 head 10 instead of layer 16 head 11. Preserve `event.top` per piece. Avoid claiming a unique winner for clipped aggregates.

2. **High — False numerical averages.** `web/app.js:314,334,422,484,508` averages square-root brightness, then squares it. The opening “I'm” at Stimulant 80% reports 2.2× where the decoded average is 4.3×. Follow uses the maximum instead. Average squared brightness consistently and qualify clipped measurements.

3. **High — Phone chart misalignment.** `web/style.css:29`, `web/mind.js:522–523` use `100lvh` for the canvas but `innerHeight` for positioning. With browser controls visible, dots shift away from their labels and hit targets. Calculate coordinates from the canvas bounding rectangle.

4. **High — Short screens lose the chart.** `web/style.css:216,220,277` leaves only 156px for the entire panel at 844×390. Fixed content consumes more, collapsing the plot to zero. Apply the scrolling layout at short heights too.

5. **Medium — Interrupted slow motion leaves a frozen line.** `web/app.js:448–451,479,518` skips cleanup after scrubbing. Double-clicking Slow motion also lets the older completion cancel the newer sweep. Reproduced both. Clear both fronts in `read()` and guard completion by sweep identity.

6. **Medium — Stale measurements.** `web/app.js:456–467,637` leaves `#cell` describing the previous drugged word during Hold, Stop or painting. Clear its text in `notReading()`.

7. **Medium — False injection narration.** `web/app.js:444–445,497` announces injection even on sober words and infers timing from zero brightness. Pass actual doses into `sweep()` and distinguish undetectable changes from zero dose.

8. **Medium — Keyboard exclusion.** `web/index.html:49`, `web/app.js:530–537` make following a part pointer-only. Add a focusable chart with arrow navigation and Enter to follow.

All five configured entry ranges match the mechanisms. `node web/test_core.mjs` passed all 17 checks. No files changed.

**NOT OK**