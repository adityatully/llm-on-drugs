**Verdict — fix scan memory retention and the misleading measurements before running the lab on the GPU.**

## Findings, worst first

1. **High — Failed scans retain GPU caches.** `drugs/lab.py:296–307`, `drugs/part_test.py:70–87`. The failed Future retains exception frames containing the private engine and its caches. With the test recipe at strength 0.1, word 1, ten failed scans left five caches alive until garbage collection. A 315-token, 35-row Qwen cache costs approximately 1.63 GB. Repeated failures could exhaust 24 GB. Catch exceptions inside the worker and return a sanitized failure value. Clear private caches in `finally`.

2. **High — Links can make negligible changes look decisive.** `drugs/lab.py:219–239`. The before/after comparison correctly uses one batch. However, my tiny-model recipe adding 0.00008 at layer 4 and 200 to ten neurons at layer 5 produced a **100% link** to a head whose change was only 0.00000186. The replay also never checks that its sober and drugged winners still match the recorded words. Check both winners, add an empty repair control and reject changes below a measured rounding floor. Apply the winner check to `inside` too.

3. **High — Twenty random comparisons can be one comparison repeated.** `drugs/lab.py:92–110,274`. Testing MLP 0 always draws MLP 1. Testing MLPs `[1,3,4]` yielded two distinct control sets, reversing their order yielded one. Consequently `beats=20` can overstate the evidence. Canonicalize selection order and sample from the nearest eight eligible layers, as in `scripts/make_trace_test.py:175–185`.

4. **Medium — `find` computes the wrong cosine.** `drugs/lab.py:395–397`. The mean includes padded vocabulary rows. Adding one inaccessible padding row changed my winning neuron from `(0,39)` to `(2,68)`. Slice `W[:len(self.tok)]` before computing the mean.

5. **Medium — Unchanged neurons receive downward interpretations.** `drugs/lab.py:353–363`. With the test recipe at layer 1, inspecting layer 0 returned eight zero changes, all marked down with eight associated words each. Suppress directions and readings for zero changes.

6. **Medium — Disconnect detection is delayed.** `drugs/lab.py:286–307`, `server.py:179–184`. Leaving during prefix replay cannot signal cancellation until another progress write. The GPU lock remains occupied throughout that replay. Emit periodic SSE comments while awaiting progress, closing the generator on write failure.

7. **Low — Token text disagrees across calls.** `drugs/lab.py:183,240,272`. Tiny Euphoric, `Tea?`, strength 1, word 1 streamed `""` but isolated decoding returned `�`. Decode against the frozen prefix using `Pieces`.

## Performance and verification

Existing A5000 measurements (`results/speed_test.json:37–59`) suggest roughly 8–11 seconds for 100 replay steps. Reading recipes add up to 200 prompt steps. Trace and test add one batch, scan adds 38. `find` transfers 19 lens matrices sequentially, approximately 638 MB in fp16. Actual endpoint timings remain unmeasured.

**21 CPU tests passed.** I excluded the file-serving test to leave `web/tool/` alone. Tests at `tests/test_lab.py:180–208,226–239,397–407` miss control diversity, explicitly accept zero-change downward readings, assume no vocabulary padding and miss failed-scan cache retention.

Word indexing, surprise, shadow alignment, J-lens orientation, residual norms and `amount_at_1` look correct. No repository edits or GPU use.