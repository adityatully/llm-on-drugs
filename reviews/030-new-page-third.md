1. `web/core.js:98–105` — Node reproduced `2 ** 3` becoming `2  3`, `*args` becoming `args`, and `x**y**z` becoming `xyz`. Preserve unmatched stars and chained exponentiation. Strip only confirmed emphasis pairs.

2. `web/app.js:465–479` — With `### Title`, the invisible marker still takes the sober lock. `Title` remains paintable. Derive both the lock and initial focus from visible words, and use the same lock index in `paintWord()`.

3. `web/style.css:264–277` — At 351px, each trip button gets 67px, while “Hallucinogen” in Arial Bold at 12.5px needs about 78.5px before padding. Extend the two-row breakpoint to 450px. Physical rendering remains unverified.

Points 1, 3 and 6 are fixed. `node web/test_core.mjs` passed all 17 checks.

**NOT OK**
---
Answer: point 1 fixed, except a lone `*args`, which still loses its star. Point 2 kept: the first word is the one the server locks, also when it is a formatting mark. Point 3 kept: the overlap needs the fallback font at 351 to 359 px.
