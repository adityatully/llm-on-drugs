## Findings

1. **High — Other websites can start GPU runs.** `web/app.js:344–346`, `server.py:69–80`. Loading the page automatically submits the example prompt. Another website can embed the page in an iframe, triggering inference through the page’s own same-origin request. The Host and JSON checks pass. Remove automatic live submission and send `Content-Security-Policy: frame-ancestors 'none'`.

2. **High — Any user on the shared machine can run the model.** `server.py:75–85,105`. Loopback is shared across accounts. There is no authentication, and `ThreadingHTTPServer` creates unbounded request threads. Require a private per-session credential and cap concurrent handlers before creating threads. The 30-second socket timeout only limits inactivity.

3. **High — Paint can continue beyond the normal answer.** `drugs/stream.py:59–64,80–96`. Reproduced on CPU with an early normal EOS. One normal token, nine drugged tokens, and all eight subsequent doses were 1. The server returned `done`. Short paint arrays also violate the finished-run contract. Validate paint length against the normal answer and reject mismatches. Include normal-first EOS in tests.

4. **Medium — Real Qwen tokens receive the wrong paint.** `web/core.js:7–12`, `drugs/stream.py:31–34`. Verified with the cached Qwen3-8B tokenizer and Node.
   - `Tea.\nNext` becomes one locked word because `".\n"` ends with whitespace.
   - `Tea 🌊` produces `["Te","a","",""," 🌊"]`. Painting the emoji gives `[0,0,0,0,1]` instead of `[0,0,1,1,1]`.

   Recognize trailing whitespace boundaries and carry pending empty pieces into the next word when it starts with whitespace.

5. **Medium — Final decoded characters disappear.** `drugs/stream.py:31–34,90–95`. Verified that `Tea�` becomes `Tea`. An unfinished UTF-8 sequence at the token cap also loses its decoded replacement character. Buffer the last event and flush its remaining decoded text at EOS or the cap, preserving token indices.

## Known limits

- `drugs/stream.py:60`, `server.py:82` — Huge integers can raise uncaught `OverflowError` or `ValueError`. Check ranges before float conversion and bound header digit counts.
- `web/app.js:282` — Maximum dose across a drugged word can tint sober pieces as strong. Preserve per-piece tint.

All five CPU alignment checks and Node tests passed. Closing a partially consumed run released the lock, and replay was identical. No confirmed HTML injection, prompt logging, or stale-stream race. No GPU used. No files changed.

**NOT OK**