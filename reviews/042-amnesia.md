**Fix before the GPU run**

- `drugs/amnesia.py:134` — Nearest size has no tolerance. A head with output norm 100 can be matched to one with norm 1. Both controls could therefore cause much less damage. Reject matches outside a predefined size ratio and skip that K.

- `scripts/amnesia_test.py:160` — A one-token answer followed by EOS counts as healthy. Even 20 such answers could produce a positive verdict. Count severely shortened answers as broken relative to their sober counterparts.

- `scripts/amnesia_test.py:168–170` — The positive verdict is saved before validation. Nonfinite answers can contribute to it. Require all checks to pass before issuing a verdict.

- `scripts/amnesia_test.py:50` — Float32 rounding can reject an exactly qualifying control. Reproduced with sober hits `[49,49,46,46]` and control hits `[38,38,38,38]`. Exactly 80%, yet `works()` returns false. Compare integer hit counts or add a small tolerance.

- `scripts/amnesia_test.py:74–75,153–154` — The attention diagnostic matches only the first space-prefixed piece. Confirmed with Qwen’s tokenizer that “ In” matches Ingrid and “ An” matches Anselm. Markdown-formatted names can be missed. Match complete name spans and use their starting positions.

- `docs/amnesia_prompts.json:6,14,134` — Priya and Tomas need not sign their messages. Explicitly require both names. “Kraków” scores as a lost “Krakow”. Replace it with an unambiguous city.

**Verified:** Copy-score indexing, all 49 predictions, dose timing, row isolation, shadow alignment, and the stated 15/20 and worse-control arithmetic look correct. GPU guards are present. Maximum sweep KV cache is approximately 655 MB. No obvious 24 GB memory blocker.

15 CPU tests passed normally, plus two with in-memory output because temporary files were unavailable. No GPU used or files changed.

**NOT OK**