1. **PARTLY** — `scripts/first_test.py:163–169` checks the cached revision after loading, but neither model nor tokenizer is pinned. Tokenizer identity remains unchecked.
2. **FIXED** — `drugs/engine.py:248–268` excludes EOS and returns correctly shaped empty measurements. All three targeted CPU tests passed.
3. **FIXED** — `scripts/step1_answers.py:50,92–101` requires both artifacts and rejects missing or mismatched manifests.
4. **FIXED** — `scripts/step1_answers.py:76–79` compares text and completion status. `scripts/make_reader.py:40–41` displays dose-specific differences.

**New bugs**

- **Medium — `scripts/first_test.py:100–101,115–116,148`** — Immediate EOS makes `.max()` raise on empty tensors. Empty means also produce NaN, and token throughput divides by zero. Fail explicitly before reductions when no tokens were generated.
- **Low — `tests/test_engine.py:138`** — If the normal row also emits the chosen stop token, the expected prefix incorrectly includes EOS. Remove `+ 1`.
- **Low — `scripts/make_reader.py:41`** — Any baseline discrepancy is attributed to rounding without evidence. Report the observed difference without asserting its cause.