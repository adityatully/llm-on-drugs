**Version 3 fixes the specific failures in reviews 056 and 057, but I found three new ways to pass without the promised effect and one clear false rejection.**

## Must fix

1. **Stimulant can pass while retrieval gets worse.** `scripts/drug_test_score.py:61–78,157–168`. On the actual six-record layouts, I gave sober correct answers probabilities of 0.25–0.65 on hard lists and 0.97–0.999 on easy lists. Apply one fixed rule everywhere: multiply logits by 0.8, add 1.2 to the leading token and 2 to A. This models weaker gain, reinforcement of the current prediction and a letter preference. It never reads the key. Hard greedy accuracy fell from **100% to 80.6%**, yet correct probability rose 0.115. The whole verdict passed **100/100 trials**. Swapping cancels the A preference in D but misses reinforcement of the leading token. **Smallest fix:** require an actual increase in hard greedy accuracy and add this regression.

2. **Hallucinogen can pass through list adjacency alone.** `docs/drug_test_questions.json:2563–2575`, `scripts/drug_test_score.py:47–52`. Across 80 test layouts, the related word sits beside the correct answer 60 times, the spelling distractor zero times. Reversing preserves adjacency. Starting from probabilities `[.94,.03,.029,.001]`, I added 2.4 logits to immediate list neighbors of the model’s leading choice. This is plausible attention spilling into adjacent options. Related probability rose 0.167, unrelated rose 0.006, and spelling fell. **100/100 whole verdicts passed**, including matched flattening and shuffled controls. **Smallest fix:** counterbalance adjacency of all three distractors to the answer and repeat this null.

3. **Source-blind damage passes Deliriant.** `scripts/drug_test_score.py:53–64,77–78`. With sober visitor confidence 0.70–0.84 and own confidence 0.985–0.999, apply `1.5 * logits - 3.5 * sober_probability` everywhere. This fixed suppression of already-active predictions has no source information. Visitor probability fell 0.298, own fell 0.010. **100/100 verdicts passed**, including a KL-matched uniform-flattening source-blind comparator. **Smallest fix:** add a confidence-dependent control fitted across layouts without source labels, or require comparable sober confidence across sources.

4. **A genuine retrieval improvement can fail.** `scripts/drug_test_score.py:53–58,109–110`, `tests/test_drug_test.py:122–125`. On 24-record layouts, give the next record 0.47 and the correct record 0.42. Suppressing that adjacent-record interference fivefold restores every hard greedy answer and raises correct probability 0.253. The random rival catches it on only four questions. Mean D improvement is 0.080. **All 100 trials failed.** The existing regression explicitly accepts a similar failure. **Smallest fix:** also score against the strongest incorrect option, with the corresponding bias controls.

## Should fix

5. **The deadline remains unverified.** `scripts/drug_test.py:179–195,257–260,366`. Worst case is 8,160 test prefills and approximately 18,255 decoding steps including practice, checks and copying. Historical A5000 timings suggest roughly 38 minutes before additional overhead, but nine-row Hallucinogen retries are substantially heavier than the benchmark. **Smallest fix:** benchmark a full retry-heavy question per drug before committing to the combined run. Memory looks plausible on 24 GB. I found no definite crash or overflow.

## Verification

Read-only `.venv/bin/python` CPU checks completed all five tiny-model pipelines and the built-in self-check. Independent checks covered all 2,200 layouts with the cached Qwen tokenizer. No wrong key, swap, source distance, dose timing, row assignment, score sign or KL direction surfaced.

The counterexamples used synthetic probabilities, the real verdict, randomized matched controls and the six-try scaling rule. They establish scoring vulnerabilities. Actual Qwen behavior and GPU performance remain unknown. No files changed.

DO NOT RUN