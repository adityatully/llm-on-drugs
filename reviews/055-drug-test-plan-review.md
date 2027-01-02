# Pre-run review of `docs/drug_test.md`

**I would fix the following before freezing the plan.** The examples below are mathematical counterexamples, not Qwen measurements.

## Must fix

1. **Stimulant lists longer than six have no valid construction (line 19).** Set S changes only the last digit. At record 10, ID 527 becomes 527 again, potentially with a different destination. The easy construction repeats too. Letters and target positions are defined for six records only. **Edit:** Specify unique IDs, letter assignments and target positions for each length. Assert exactly one matching record.

2. **Letter bias can pass Stimulant (lines 9, 25).** Only three of the 24 test targets are A. Suppose hard questions give the correct non-A letter 0.45, A 0.40 and the remaining letters 0.0375 each. Reducing A's weight fivefold raises the correct probability to 0.662. Entropy-matched sharpening reaches only 0.463. Easy answers near certainty barely change. This gives 21 apparent wins without better retrieval. **Edit:** Repeat each question with permuted destinations, balancing every correct letter within question. Restore the requirement for more correct greedy answers.

3. **Hallucinogen can pass while making equally many spelling mistakes (lines 10, 35–36).** Related and spelling probabilities both rise 0.08, unrelated stays unchanged. The score improves 0.04. The prediction explicitly forbids this. **Edit:** Require separate advantages over spelling and unrelated errors. Define the safeguard in terms of increases in errors, since “drops” has the wrong direction here.

4. **Ordinary flattening can imitate selective forgetting (lines 11–13).** With two dominant choices, doubling temperature changes 0.80 to 0.667 and 0.9999 to 0.9901. That clears both Amnesia thresholds despite identical treatment. The same problem affects Deliriant if visitor facts start weaker. **Edit:** Require both to beat temperature-scaled sober predictions at the drug's decision entropy. Restore Hallucinogen's entropy matching against `k=0` and shuffled cosines.

5. **Matching KL can hide the entire difference (lines 27–30).** Drug KL of 0.29 then 0.01 and control KL of 0.01 then 0.29 both average 0.15. Only the second prediction is scored. Matching each source separately could also erase Deliriant's intended selectivity. **Edit:** Match `KL(sober || changed)` at the scored decision, jointly across each question's variants with one scale per control seed. Report both steps separately.

6. **Missing comparisons can manufacture significance (lines 27, 39).** Sixteen wins out of 24 give p=0.0758. Lose four unfavorable questions to matching failures and 16/20 gives p=0.0059. **Edit:** Require the sign test also to pass counting unmatched questions as non-wins. Report every exclusion. Exclude optional controls from completeness requirements.

7. **Amnesia has no defined valid-answer set (lines 15, 21, 37).** The vessel question is open-ended. If only Berlin is valid, successful forgetting can itself count as broken output. A correct first piece need not complete a name. **Edit:** Define valid name answers independently of correctness, specify exact space-prefixed tokenization and require unambiguous single-token names.

8. **Euphoric has four distinct reaction sets, repeated six times each.** A wording-specific effect can win all 24 observations. With four independent groups, even four unanimous wins give p=0.0625. All four wordings also appear in practice. **Edit:** Use distinct held-out reactions or explicitly limit the conclusion to these four wordings and remove the independence claim.

## Should fix

9. **No room or insufficient exposure becomes failure (lines 19, 30–39).** A sober positive probability of 0.985 cannot improve by 0.03. A genuine 0.025 improvement on every question fails too. Deliriant may already have transferred the fact into sober assistant states before either dosed token. **Edit:** Check held-out headroom before opening drug scores. Define a minimum achieved decision KL. Label smaller effects “below threshold at this dose and timing.” Restrict failure claims accordingly.

10. **The sign test has limited power (line 34).** Even a drug independently winning 75% of questions has only a 42.2% chance of reaching 19 wins, before other requirements. Reviews 052 and 053 disagree about ties. **Edit:** Freeze tie handling, minimum informative pairs and exact cutoff for each sample size. Publish this power calculation.

11. **Several keys are ambiguous.** Set E's “I fought back tears” permits joy, and “do it all over again” permits regret. In Hallucinogen, duck's unrelated word is crow, chair's is bed, and the cheese-trap clue also fits rat. **Edit:** Replace ambiguous reactions and clues. Manually check all generated unrelated pairs.

12. **Checks lack executable limits (lines 36–44).** Neutral and factual losses could be pooled. Broken controls could make a drug look good. Amnesia's existing copying script uses two deterministic controls, while the plan requests three random sets. **Edit:** Specify separate safeguards, control validity limits, copying seeds and controls, numerical tolerances, and simulated null cases including letter bias and temperature changes.

Read-only review completed. I checked the numerical examples on CPU. No files changed or model runs performed. Actual headroom and achievable matching rates remain unknown.