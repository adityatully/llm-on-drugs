# Task 022: fixes from the review and from the first real data

Read `reviews/051-lab-page.md` and `docs/lab_api.md`. Change only `web/tool/*` (never `web/tool/recorded/`, real recordings are still arriving there). No commit, no GPU, no new features beyond this list. Colors and layout stay as they are: they are a temporary skin.

**From the review**
1. Finding 2: a skipped or hidden drawing must never leave an old circuit on screen. Add a test that fails first.
2. Finding 3: the result says "The normal word returned" or "The chosen word stayed the same", never "right word". Directly beside it: how many of the random sets also returned it, and how many of the sets were different. If at least 5 of 20 random sets also returned the word, say in the main sentence that this part is not special here. Color only if it beats at least 19 of 20, is above the noise, AND fewer than 5 random sets returned the word. Update the legend to this exact rule.
3. For MLPs in the last 8 layers add one sentence: a late part can restore the word without being where the effect began.
4. Finding 4: after a scan, keep the estimated ten visible in the list with estimate and measured value side by side, and name parts the estimate missed. Keep the "chosen after looking" warning.
5. Finding 5: show a leading space or line break when two tokens would otherwise look the same. Put "This tests one word, with the earlier words kept fixed" directly above the result.
6. Finding 6: each answer shows the question and drug it was made with. Editing the question or drug during a run cancels it. The invalid-link warning stays until the visitor acts.
7. Finding 1: remove the "Include my question" checkbox and never store a question. Delete questions already stored in old entries when loading them. Filters are a launch step, not now.
8. Finding 8: correct the story sentences ("loses 65% of the change the drug caused"; no "feeds"), name every story node for screen readers, scroll the focused control into view, give the selected word a border with at least 3:1 contrast.

**From real data**
9. The drug is missing from the circuit. Draw its own changed MLPs (`trace.own`) as ONE first node, "Your drug", with its layers underneath, and draw the measured links from `own` parts as links from it. Where several own parts reach the same part, use the largest share, and say so in the list, which still shows every single measured link with its source. A drug without `own` (our five) gets no such node and one sentence why. Nothing may be drawn that was not measured. This also solves finding 7.
10. Links bundle into one thick tangle at the bottom (29 links on "forget", word "often"). By default draw only the strongest incoming link of each part plus any link with share >= 0.3; focusing or hovering a part shows all of its links. Say "Showing N of M measured links". Curves must spread and not run through nodes. Same on the vertical phone layout.
11. Gaps around underlined words are uneven: a word and the space before it must set like normal text, with the same spacing as the normal answer. Keep a touch target of at least 24 px high without changing the text spacing.
12. Word pieces: when the normal token is a piece (the next text in no word boundary, such as "don"), write it as "don…" and explain once: "The model writes in pieces, so this may be the start of a word."
13. Dates as "2 January 2027". With recordings for a single question do not repeat that question as a link.

Tests in `test.mjs` for 1, 2, 5, 7, 9, 10. Keep files small: remove code that these changes make unnecessary. Report in at most 250 words, with anything you could not verify.
