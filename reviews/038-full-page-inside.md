1. **High — `web/mind.js:195,541`** Bright dots overlap neighboring cells. At 390×844, tapping 6px below the center of layer 32, head 17 selects head 18 while visibly inside head 17. Cap dot diameter at the smaller cell dimension.

2. **High — `web/app.js:539–542`** Hallucinogen maps saturate at 0.9, so “no part changed by more than its usual size” is unjustified. The lost-key recording at 100% already has three saturated parts on “a”. When values saturate below the threshold, say the measurement cannot tell.

3. **High — `web/style.css:219–232`** Long answers consume the chart’s space. The lost-key Deliriant recording at 60% renders 16 lines, leaving insufficient room on a 720px-high desktop. Give the chart a minimum height and allow scrolling.

4. **Medium — `web/app.js:327–335`** During the first drugged sweep, “It writes” still shows the preceding sober piece beside the new map for over two seconds. Update the input and clear the output before awaiting `sweep()`.

5. **Medium — `web/app.js:562,618–623`** Arrow keys during playback permanently leave “It writes” showing “…” until another interaction. Restore the current word when interrupting the sweep.

6. **Medium — `web/app.js:495–505,540`** Stop leaves the previous drugged input/output beside a sober map. Reset both sides in `notReading()`. Also remove “starts at the next word” because painting can delay onset arbitrarily.

7. **Medium — `web/style.css:224`** Hiding `#status` suppresses server errors, stopped-run explanations and painting instructions. Keep actionable status messages visible inside.

**NOT OK**