1. **High — The secret leaks across ports.** `server.py:80,86–89`. Cookies are shared across ports on the same host ([RFC 6265 §8.5](https://www.rfc-editor.org/rfc/rfc6265.html#section-8.5)). Verified that the cookie issued on `127.0.0.1:8000` also goes to port 8001. Another local service the visitor opens can receive the model credential. The reusable secret also remains in the address bar. Use an origin-scoped credential in `sessionStorage`, remove it from the address with `history.replaceState`, and require an authorization header on `/run`.

2. **Medium — Complete letters still disappear or receive the wrong tint.** `drugs/stream.py:29–34`. Cached Qwen token 54699 decodes to `обра�`, yet `Pieces.add` emits nothing. Token 2226 followed by 106 produces `["", "оЮ"]`, assigning both letters the second token’s tint. Literal `Tea�` also becomes `Tea`. Use incremental UTF-8 decoding that retains only unfinished bytes.

3. **Medium — Direct requests can drug the locked first word.** `drugs/stream.py:62,88–95`. Tiny CPU Qwen produced `uuu…` as one normal word. Paint `[0,1,1,…]` changed its third character and returned `done`. Validate equal paint across each normal word, including the entire first word.

**Verified fixed:** frame protection, connection cap and release, paint length including early normal EOS, oversized integers, newline and emoji splitting, and ordinary per-piece tint.

All Node checks and 41 Python tests passed. The sandbox blocked six socket tests and escalation failed, so I checked HTTP handlers and connection limits in memory. No files changed.

**NOT OK**