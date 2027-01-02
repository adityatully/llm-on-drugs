## Must fix

1. **Letter bias can still pass the Stimulant test.** `scripts/drug_test_score.py:115–141`, `tests/test_drug_test.py:29–33`. The simulation uses symmetric three-choice source questions and calls `compare()` directly. It never exercises the Stimulant layouts, temperature control or full verdict. I reproduced review 055’s counterexample using the actual 24-record test layouts. On hard lists with a non-A key, assign A 0.47, the correct letter 0.42 and divide the remainder equally. Make easy and A-key answers nearly certain. Divide A’s weight by five everywhere. **100 of 100 synthetic trials passed**, with independently randomized, KL-matched twin directions. One trial won all 40 comparisons against each control family. No retrieval mechanism changed. **Smallest fix:** run the letter-bias simulation through the actual layouts and complete verdict, including systematic distractor preferences. Resolve the failed null check before freezing the experiment.

2. **Unmatched controls can erase measured losses and manufacture a pass.** `scripts/drug_test_score.py:30–35,74–78`, `tests/test_drug_test.py:39–50`. One unmatched twin drops that question from *every* average, including sober and temperature. I reproduced a Hallucinogen pass with 32 advantages of +0.04 and eight losses of −0.08 against sober, each loss having one unmatched twin. Reported advantage was 0.04. The actual 40-question advantage was **0.016**, below the required 0.03. The promise and safeguards passed. **Smallest fix:** separate win eligibility from mean calculation. Use all 40 measured sober and temperature differences, retain available differences for each other comparator independently, and explicitly freeze the denominator for unavailable comparisons.

## Should fix

3. **Valid Amnesia head sets can be missed and reported as a biological failure.** `scripts/drug_test.py:230–243,259–271,304–305`, `drugs/amnesia.py:126–142`. Random exclusions followed by deterministic nearest-size selection cannot explore all eligible sets. I reproduced this with eight chosen heads of size 1 and 24 low-copy candidates in their layer, 21 of size 0.78 and three of size 1.4. The search returned `None`, although three distinct valid sets exist, each containing seven small heads and one large head. **Smallest fix:** randomly sample eligible assignments subject to the existing size bounds. Report inability to construct controls as insufficient data separately from measured copying failure.

4. **A tied sober maximum can invalidate an entire drug.** `scripts/drug_test.py:112–125,213,364–366`. With sober logits `[4,4,0]` and drug logits `[6,2,0]`, no temperature can reach the drug’s entropy because the sober minimum is log(2). I reproduced the assertion. BF16 makes exact ties plausible. One such question discards the remaining run for that drug. **Smallest fix:** detect unreachable entropy explicitly, preserve the measurements, and predefine whether this counts as an unmatched question or a failed check.

5. **The timing test misses a wrong scoring position.** `tests/test_drug_test.py:201–219`. Changing `evaluate()` from `["scores"][-1]` to `[0]` still executes both interventions and can satisfy every assertion. The implementation currently reads the correct position. **Smallest fix:** independently step through the two forced tokens and assert equality with the second score tensor and inequality with the first.

6. **The copying sweep exceeds the assumed batch width.** `scripts/drug_test.py:264–265,274–275`, `drugs/amnesia.py:82–87`. Five eligible sizes produce 84 rows during selection and 40 during confirmation. The sweep KV cache alone is approximately 1.17 GiB. I found no definite 24 GB overflow, but a ten-row memory estimate misses this workload. **Smallest fix:** budget and verify those actual widths or batch the copying checks separately.

## Minor

7. **Ambiguous related answer.** `docs/drug_test_questions.json:8321–8326`. A wide, two-handled soup kettle also fits the pot description. **Smallest fix:** replace `kettle` with a clearly incompatible related utensil, such as `pan` with a more specific stockpot clue.

## Verification

15 CPU tests passed, including the cached Qwen tokenizer checks. I ran all five tiny-model pipelines in memory instead of running the file-writing end-to-end test. No files changed.

I found no current error in dose timing, row isolation, page-strength multiplication, scored-token KL direction, or the k0, shuffled, source-blind and constant implementations. No definite incorrect capital or ledger key surfaced. Several names and words are multi-token, but their first tokens satisfy version 2.

The 58-minute watchdog is present. Prior A5000 timings suggest completion is plausible, but the full retry workload and peak GPU memory remain unverified.

DO NOT RUN