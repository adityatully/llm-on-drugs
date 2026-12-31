- **High — `web/app.js:898,698`**: `ask()` leaves `guided` true. Enter a custom question directly from an opening task, then pick a drug. The recorded task replaces your question. Set `guided = false` at the start of `ask()`.

- **High — `web/app.js:56`, `scripts/page_replays.py:24`**: All five `countdown-*.bin` files are untracked. Deploying the tracked diff alone breaks three opening drugs. Include the generated files.

- **`web/core.js:181`**: Discarding every final word at the token limit misses completed errors. Euphoric 80% ends with `12. **Neptune**`, Placebo 80% with `32,`. Both escape marking. Retain visibly terminated words when scoring completed runs. Update the expected marks in `web/test_core.mjs:190–191`.

- **`web/core.js:172–174`**: Stimulant 100% planets underlines `2.` and `1.` as incorrect planet names, overlooking Mercury in third place. Skip repeated numeric prefixes before checking the name.

- **`web/app.js:389`**: Placebo 100% countdown incorrectly says the requested count is impossible, yet receives “Nothing wrong up to here.” Say “No mistakes detected in the list” or “No list found.”

- **`web/app.js:149,360`**: Screen readers receive the answer and mistake count without identifying the marked words. Include the incorrect words in the spoken verdict.

- **`web/app.js:140`, `web/style.css:226`**: Starting a planets replay inside the desktop view sets an inline minimum height larger than the answer’s maximum height, squeezing the chart. Skip the inline minimum height when inside.

`node web/test_core.mjs` passes. Layout findings are from static review. No files changed.

**NOT OK**