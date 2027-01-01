**I would fix the first five findings before inviting visitors.** The measurements support the ranking improvement, but the page can misrepresent individual experiments.

### Findings, worst first

1. **Public launch and privacy.** `server.py:15–16`, `web/tool/lab.js:484–488`. Prompt and answer filters are absent. Ticking “Include my question” persists prompts in localStorage, contrary to the stated rule. Keep live access private until filtering exists. Remove prompt persistence.

2. **Back can display the wrong circuit.** `lab.js:342–359`, `story.js:192–206`. Reproduced with Ocean. Open “would”, request “ocean”, press Back before completion, then reopen the lab at the same width. The old circuit survives because rendering skipped the hidden graph and its remembered width matches. Clicking an old head now targets the new word. Invalidate `lastWidth` whenever rendering is skipped, or explicitly redraw on reopening.

3. **A successful repair can look much more special than it is.** `logic.js:75–84`, `lab.js:335,430–446`, `drugs/lab.py:110–127`. Recorded Ocean, “would”, layer 33 MLP gets color and “The right word came back”. Yet 17/20 random repairs also returned it, with only eight distinct controls. Say “The normal token returned” and put the random return rate and distinct count beside it. Explain that late MLPs can restore a choice without identifying where the effect began. Color measures score recovery superiority, not unique restoration.

4. **The estimate can miss the strongest repair entirely.** `drugs/suspects.py:96–106`, `lab.js:364,388–401,413–418`. The implementation matches the specified joint-path gradient approximation, with drug pushes treated as constants. It cannot guarantee individual repair effects. Stimulant countdown, layer 12 MLP estimated 9.6%, measured 63%. Layer 4 head 9 measured 73.7% and missed the shortlist (`choose.json:140–195`, `traces.json:87–111`). Preserve scan measurements alongside original estimates, including misses. Keep the existing “chosen after looking” warning.

5. **Different tokens can appear identical.** `lab.js:8,318,438`, `logic.js:79–80`. The countdown compares `Count` with ` Count` (`choose.json:346–347`). Trimming hides the difference. Preserve visible whitespace markers. Replace “Nothing changed” with “The chosen token stayed the same”. Put the one-token, fixed-prefix limitation directly above the result.

6. **Changing settings leaves stale answers.** `lab.js:80,207–214,256–287`. Start question A, switch to B during streaming. A completes beneath B, with only the drug identified. Cancel on edits or display the captured question with each answer. Invalid-link warnings also disappear during default initialization (`:63–65,113–120,168–187`). Preserve the warning.

7. **The diagram omits measured links.** `logic.js:117–121`, `lab.js:346,375–378`. Recorded Forget, “often”, hides 19 of 29 links because directly edited MLPs have no nodes. State how many links are omitted and identify their sources in the list.

8. **Story overclaims and accessibility.** `story.js:77–92,178–180,201–203`. “Loses 65% of its signal” measures loss of the induced change. “Feeds two neurons” implies direct connections. Describe measured reductions instead. Give every story node an accessible name. On 360px screens, scrolling to the top after focusing Head 27 can leave focus offscreen. Scroll the focused control into view. Selected-word backgrounds have only 1.13–1.19:1 contrast. Add a distinct border (`style.css:105`).

### Does 9/15 versus 1/15 hold?

**Yes.** I recalculated both counts from `confirm.json`. The winner was fixed using 12 comparable old cases before confirmation (`scripts/suspects_test.py:264–295`). Both rankings used identical eligible cases. One Deliriant answer broke, leaving 15 across **two questions**. Say “9 of 15 measurable cases versus 1 of 15, across two new questions.” These are paired results with limited generalizability.

### Verification

Node suite passed. CPU tests passed 77, including prefix reuse. Two required writable temporary files and were blocked by sandbox approval. In-memory checks from the temporary directory confirmed the Back bug, guarded duplicate requests, and storage-error handling. No unsafe HTML insertion found. Reduced-motion handling exists. Physical browser accessibility remains unverified. No repository edits.