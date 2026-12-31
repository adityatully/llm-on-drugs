- **web/app.js:448** — Slow motion still reports false ties. In 2,873 single-piece words, an earlier head shares the recorded winner’s brightness despite a smaller actual change. Say “share the highest displayed brightness.”
- **web/app.js:426** — “At least” overstates rounded measurements. Stimulant brightness 15 starts at 8.04×, not 8.6×. Use the lower rounding boundary or say “about …, possibly higher.”
- **web/core.js:139–142** — Live maps select the first tied maximum as the winner. They also miss clipping at 8× for Stimulant and Euphoric. Preserve byte saturation and flag tied winners.
- **web/app.js:497,513,533** — A zero-dose word after painting can say “The drug has not started yet.” An entirely undosed answer still narrates injection in Slow motion. Derive both messages from dose history.
- **web/app.js:553–558** — Pressing Enter immediately after focusing the chart follows layer 19 head 1 regardless of the highlighted part. Initialize `pointed` from the displayed selection.
- **docs/challenge.md:9** — “Best single head” implies an exhaustive search. Say “best of the 40 parts scanned.”
- **docs/new_drugs.md:7** — The 0.70 similarity is corrected for repeatability, unlike 0.44 and 0.65. Label these separately. Remove “They act on everything” and present general damage as an open hypothesis.

The pens repair and spread figures check out. All 18 core tests passed. No files changed.

**NOT OK**