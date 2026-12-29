All 11 mechanism tests passed. I reproduced the following failures on CPU, including synthetic bf16 cases. CUDA performance and memory figures are estimates. No files changed.

1. **Blocker — `drugs/mechanisms.py:137–140`**  
   Hallucinogen’s 65-point search can silently choose zero despite a substantial gradient. **Verified** with a 4096-dimensional bf16 residual of ones and 50 orthogonal unembedding rows of length 4, except the first at 4.5. Gradient norm was 0.0318. The first nonzero step was 0.3, but 0.06 reduced cross-entropy from 3.912145 to 3.911306. The returned push was zero. Refine the best interval, including the interval adjacent to zero, and evaluate the actual rounded residual.

2. **Should fix — `drugs/mechanisms.py:123–128`**  
   Hallucinogen selects candidates in bf16 before rescoring in fp32. **Verified** with 151,936 synthetic rows of width 32. Logits 13.5771 and 13.5447 both rounded to 13.5625. The better candidate was excluded from the top 50. Rescoring cannot recover it. Compute fp32 logits in vocabulary chunks and merge their top candidates.

3. **Should fix — `drugs/mechanisms.py:185–191`, `tests/test_mechanisms.py:50–56`**  
   The shuffled Anaesthetic control does not preserve silence over the actual answer. **Verified** at seed 0, layer 19, positions 37–44. The drug silences four tokens, the control only one. The 320-token aggregate test hides this. Varying doses further change total inhibition. Shuffle the actual answer’s attenuation schedule and test equality of total attenuation.

4. **Should fix — `drugs/mechanisms.py:86–92`, `drugs/calibrate.py:24`**  
   Calibration measures rounded bf16 neurons, while Depressant recomputes them in fp32. **Verified** at dose 0.001 and threshold 0.01. Of 12,288 synthetic neurons, 893 increased in magnitude. Apply inhibition to the actual sober neurons converted to fp32. Also handle cancellation explicitly in `even`. With `g=[1,1]`, `u=[1,2]`, projection `[2,-1]` and threshold 0.2, the drug output was −0.0605 while the control remained zero.

5. **Should fix — `drugs/mechanisms.py:215–227`**  
   Euphoric multiplies the documented constant push by `gap`. **Verified** that `gap=2`, `c0=0.5`, full dose and neutral projection produce 1 instead of 0.5. Its cap also fails after bf16 rounding. A projection of −0.999 became +0.001. Define the strength units explicitly and enforce the cap after rounding.

6. **Should fix — `drugs/calibrate.py:47–54`**  
   **Verified** that a single-token positive calibration text produces NaN direction, gap and band because its only token is skipped. Reject empty retained sequences and zero or nonfinite mood separation.

7. **Minor — `tests/test_mechanisms.py:97–121`**  
   **Verified** both Hallucinogen tests still pass with cosine centring disabled. Independently calculate the centred target and compare every probability.

8. **Minor — `drugs/mechanisms.py:253,87,134`**  
   **Estimated** 2.49 GB temporary allocation for the vocabulary mean. CUDA scalar extraction also forces 36 Depressant or up to 11 Hallucinogen synchronizations per token. Accumulate the mean in chunks, cache it and keep scalar decisions on-device.