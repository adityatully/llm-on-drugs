1. **High — Recordings violate the dose contract.** `web/app.js:66,270`, `scripts/page_replays.py:48–56`. Of 140 recordings, 40 continue dosing beyond the sober answer, and 74 dose part of the first displayed word. The original runs used constant doses. Regenerate with the live paint rules. Relabeling existing doses would falsify the measurements.

2. **High — Painting can kill a custom question.** `web/app.js:448–453,546`. Click Paint while the sober answer streams. It aborts the request, calls `wordsFromPieces(null)` and leaves Stop displayed. Disable Paint until `question.normal` exists.

3. **High — Home carries paint into another question.** `web/app.js:327–337,379`. Finish a painted run, go Home, choose another pill. `shown?.paint` survives and is submitted against the new question, producing incorrect dosing or a server rejection. Clear `shown` on Home.

4. **High — The brain cannot display every measured head.** `web/mind.js:55–67`. Node found 26 missing heads on phones and 20 on desktop. They account for 129 and 99 strongest-change replay rows respectively. Guarantee at least one visible point per head before thinning.

5. **High — Painting leaves invalid replay doses available.** `web/app.js:214–218,252–254,452`. Paint at 100% on “How are you holding up?”, finish, then select 100% again. Only 60% and 80% exist. `runs[-1].tokens` throws. Restore the question’s stops whenever painting ends.

6. **Medium — Hold can restore obsolete answers.** `web/app.js:413–432`. Hold sober with one finger and start another run with another. Releasing can restore the previous DOM and status over the new run. Clear the saved comparison before every transition. Also suppress the delayed light update at line 301 while holding.

7. **Medium — False strongest-change claims.** `web/core.js:123–129`, `web/app.js:280–287`. An all-zero live row reports layer 1, head 1. Legitimate zero-dose aftereffects are excluded from the summary. Return `null` for zero maps and count every nonzero map.

8. **Medium — Formatting destroys answers.** `web/core.js:97–101`. Node reproduced `2*3=6` becoming `23=6` and `x**2` becoming `x2`. Recognize paired formatting delimiters only. Skip invisible heading markers during keyboard painting.

9. **Medium — Misleading mechanisms.** `web/app.js:20–28`. Euphoric acts at one layer, not several. Hallucinogen’s semantic relatedness remains unverified in the December 30 notes. Describe its intended bias.

10. **Medium — Narrow-screen overlap and invisible focus.** `web/style.css:44,259–265`. At 320px each pill gets 60.8px. Arial Bold measures Hallucinogen at 78.5px, overlapping neighbors. Wrap labels or use two rows. Hide Home from keyboard navigation during intro.

All existing Node checks pass. I found no confirmed injection, file traversal or large-area flashing defect. Physical-phone rendering and context restoration remain unverified.

**NOT OK**