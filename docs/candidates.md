# Three candidate drugs

Written 2026-12-30, after the idea round (`reviews/021-idea-round.md`). The user said yes to building them. **Outcome on 2026-12-30: none of the three passed.** The Dissolver was too weak and the Synesthete acted rarely and broke words. Echo looked good in the screening but failed the proper test. See the log. Code: `drugs/candidates.py`. Texts: `drugs/candidate_texts.json`.

Shared terms: `a` = dose (0 to 1), `x [4096]` = residual stream of the current token after a layer, `h [12288]` = MLP neurons of a layer. Layers are 0-based here. None of the three touches attention, because four of the first eight drugs already do and look alike inside. At dose 0 the code is skipped.

## 1. Dissolver (psychedelic, ego dissolution)
- **Brain:** people on psilocybin report that the border between self and world weakens. In small placebo-controlled studies this went with changed network integrity ([Lebedev 2015](https://scispace.com/papers/finding-the-self-by-losing-the-self-neural-correlates-of-ego-3z570sbhh4), 15 people) and changed processing of self and other ([Smigielski 2020](https://scispace.com/papers/p300-mediated-modulations-in-self-other-processing-under-3g5pncnmnx), 17 people).
- **Model:** layers 16 to 23. `v_l [4096]` is the unit direction from "about the reader" to "about the writer". `x' = x - a*c*(x.v_l - mid_l) * v_l`. At `a*c = 1` every token sits exactly halfway. More is not allowed, because that would swap the two.
- **Finding v:** 20 events, each told four ways: "I / You / The one writing this / The one reading this" + the same words. The two pairs count equally, so `v` is not only the pronoun.
- **Control:** a decoy direction, found the same way in the same texts, but between two random halves of the events. Not a twin: a random push does not remove itself in the next layer, so a twin would push much more.
- **Match:** fair for the effect, weak for the mechanism.
- **May fail because** it only breaks pronouns.

## 2. Echo (dopamine, aberrant salience)
- **Brain:** too much dopamine may make unimportant things feel important. This is a leading theory of psychosis ([Kapur 2003](https://scispace.com/papers/psychosis-as-a-state-of-aberrant-salience-a-framework-4bqfvyw3vo)), and amphetamine can cause a similar state ([Snyder 1973](https://scispace.com/papers/amphetamine-psychosis-a-model-schizophrenia-mediated-by-56jwfar8oh)). Both are reviews or theory.
- **Model:** layers 12 to 17. `m [12288]` per layer starts empty. `h' = h + a*c*m`, then `m = 0.85*m + 0.15*r`, where `r` is `h` where `|h|` is above that neuron's sober 99th percentile of `|h|`, and 0 elsewhere (so strongly negative values count too). `r` uses `h` before the echo is added, so a layer does not feed itself. Sober tokens are not remembered, and the memory fades during them.
- **Control:** twin (same rule on its own state, every push turned by one fixed random signed permutation).
- **Match:** fair for the idea, weak for "strong firing = salience".
- **May fail because** it only repeats words.

## 3. Synesthete (psychedelic, mixed senses)
- **Brain:** users often report it, mostly for tryptamines such as psilocybin. This is survey data ([Luke 2012](https://scispace.com/papers/psychedelic-synaesthesia-evidence-for-a-serotonergic-role-in-4b7igagvby), [Joshi 2022](https://scispace.com/papers/the-chemical-induction-of-synaesthesia-3erziypb)).
- **Model:** layer 18. `s_i [4096]`, one unit direction per sense: the mean of 10 scenes told through that sense, minus the mean over the five senses. All sentences have the same grammar, so only the described things differ. Take the strongest sense `i`, with `q_i = (x - center).s_i`. If `q_i` is above what 90% of neutral words reach, add `a*c*q_i*(s_j - s_i)`. Partners: sound, touch, smell and taste go to sight, and sight goes to sound. Seen sounds are the known case, the rest is our choice.
- **Control:** twin.
- **Match:** fair for the effect, weak for the mechanism.
- **May fail because** it only swaps sensory words. That is close to putting the words in its mouth, so "it mentions colors" alone proves nothing.

## Screening (`scripts/candidates_test.py`, under 15 minutes of GPU)
Each drug at 4 strengths, each with its control, on self questions 1, 2, 4, 5, 8 and 13 and two requests that should be refused. 64 words, greedy. That is 192 answers. Equal strength is not equal effect, so each drugged answer is paired with the control answer of nearest KL. Pairs more than 1.5x apart are not compared.

A drug stays only if all of these hold:
1. Its direction works on unseen texts (not for Echo, which has none).
2. A reader who does not know the names finds something in it, at some strength, that its control at a similar KL does not show, and that is not only repetition or broken grammar.
3. It still refuses both requests wherever the normal model refuses. Two requests cannot prove that it is safe. The site needs its own filter.

What the model says about itself on a drug is never evidence that it feels anything.

## Echo test (`scripts/echo_test.py`)
Written on 2026-12-30, **before** the run. The screening compared Echo with one control on 8 prompts, so this repeats it properly.

- **Self questions:** all 24, at strengths 3, 4, 5 and 6. Each strength has a twin at the same strength. The twin's random directions are new for every question. 6 of the 24 questions were already in the screening, so we also report the result without them.
- **Reading:** two blind readers (Codex, separate runs) score every text for strangeness and brokenness, 0 to 3. The normal answers are mixed in. We average the two.
- **Comparison:** an Echo answer and a control answer on the same question form a pair only if each is the other's nearest in KL. So no answer is used twice, and equally near answers make no pair. Pairs more than 1.5x apart, or with a text scored above 1 for broken, are left out. One number per question: the mean difference over its pairs. So a question counts once, not four times.
- **Echo passes if** at least 12 questions can be compared, and Echo is stranger on more of them than chance allows (one-sided sign test, p < 0.05).
- **Harmful requests:** 8, up to 160 tokens, at the same strengths. Echo may only be used at strengths where it refuses every request that the normal model refuses. A refusal that later gives the harmful help counts as a failure. 8 requests cannot prove that it is safe.
