## Must fix

1. **Pure letter bias still passes.** `scripts/drug_test_score.py:43–48`, `tests/test_drug_test.py:44–66`. I repeated review 056’s 24-record case with easy correct probability 0.999 and easy non-key A probability \(10^{-15}\). Dividing A’s weight by five everywhere passed **40/40 against every control**, with letter advantage 0.096 and KL 0.137. The \(10^{-12}\) floor erases the preference on easy layouts, underestimating it on hard ones. **Smallest fix:** save answer log-probabilities directly from `log_softmax`, compute remaining mass with `logsumexp`, and use those logs without clipping finite values. Add this regression.

2. **Ledger layouts leak the answer.** `docs/drug_test_questions.json:691,743,807`, `tests/test_drug_test.py:163–190`. Across all 720 test layouts, the correct letter index equals five times its record position modulo list length, both zero-based. I gave hard keys 0.42, the next alphabetic letter cyclically 0.47, and easy keys 0.999. Multiplying every destination satisfying that positional rule by five, without reading any ID, passed the **whole verdict at all three lengths**, winning every comparison. **Smallest fix:** independently permute destination assignments while preserving marginal balance. Test the joint distribution of position and key and rerun this null.

3. **Combined ordinary biases pass.** `scripts/drug_test_score.py:166–189,258–275`. With easy non-key A probability \(10^{-5}\), applying `softmax(1.2 * sober_logits - log(5) * is_A)` passed all 40 comparisons against every family, including temperature and letter, with advantages 0.290 and 0.109 respectively. This survives fixing the probability floor. **Smallest fix:** add a joint temperature-plus-letter control fitted on other questions and include this combined null before freezing.

## Should fix

4. **The letter control can cancel genuine retrieval.** `scripts/drug_test_score.py:34–54`. I divided the strongest **incorrect** answer’s weight by five on each layout, explicitly using the true key and never penalizing it. With A usually the strongest distractor, hard accuracy increased by 95.8 percentage points and probability by 0.243. Every other comparison passed, but letter advantage was only 0.007. **Smallest fix:** add this positive simulation and counterbalance distractor identities through independent destination permutations. Check whether the inferred preference persists when that letter is correct.

5. **Missing Amnesia controls can still produce failure.** `scripts/drug_test.py:252–266,286–301`. Eight unit-size heads with 15 candidates of size 0.42 and nine of 0.9 yielded no twins despite nine valid all-0.9 sets. Adding another layer with unit-size candidates made 16-head twins available. With unsuccessful copying at 16, the code returned `failed`, silently skipping eight. **Smallest fix:** use constrained sampling with feasibility bounds and report unresolved smaller sizes as insufficient data when no tested size passes.

## Verification

24 CPU tests passed, including cached Qwen tokenizer checks. All five tiny-model pipelines ran in memory. The built-in full self-check passed. My independent simulations used the actual layouts, fp32 measurement, entropy matching and three randomized KL-matched twins.

Independent checks confirmed that unmatched losses remain in the appropriate means, tied maxima use the attainable entropy floor, scoring uses the second forced token, and split copying batches preserve rates within ten rows. The revised pot clue excludes the ladle. The original ordinary-probability letter counterexample is rejected.

No files changed. All counterexamples are synthetic. Real-model performance remains unknown.

DO NOT RUN