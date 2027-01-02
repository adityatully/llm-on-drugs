# Task 026 — Can the drugs fail their own tests?

**Recommendation:** give each drug one prediction about a choice the model makes. Measure whether the drug changes that choice more than equally disruptive controls do. A drug can fail even if its answers are entertaining and its circuit is distinctive.

## What we know

- Echo looked promising on eight questions. On the larger test, at comparable KL, it won four questions and lost four.
- The Hallucinogen's measured map barely changed when its word similarities were removed.
- The Euphoric actually uses `c0=20`, against `0.5` in the draft. Its constant push may explain everything.
- Amnesia has yet to run on the real model.

Sources: [December log](notes/2026-12-30_log.md), [January log](notes/2027-01-02_log.md), [strengths](drugs/strengths.json).

Everything below is a proposed experiment. All thresholds are choices made before seeing results.

## The five tests

### 1. Stimulant — Can it ignore a distraction?

**Promise.** Like increased neural gain, sharper attention and MLP gates should help a weak signal win against competing information.

The biological analogy is plausible. [Warren et al.](https://pubmed.ncbi.nlm.nih.gov/27225761/) found more precise representations under increased catecholaminergic gain. The code could equally sharpen attention to the wrong thing.

**Prediction.** A low dose improves answers with confusing alternatives more than answers with clearly different alternatives. General damage should hurt both, particularly the harder ones.

**Score.** Correct-answer probability on confusing trials minus correct-answer probability on easy trials. Require the confusing trials themselves to improve by at least three percentage points over sober, with more greedy answers right. Easy accuracy may fall by at most three points.

**Controls.** Randomly turn every attention-head and MLP push separately, using the existing twin rule. Also compare with sharpening the sober output probabilities alone. That cannot improve greedy accuracy.

### 2. Hallucinogen — Do mistakes stay close in meaning?

**Promise.** Like the wider spread of associations proposed under LSD, flattening predictions and favouring similar candidates should produce mistakes related in meaning.

[Family et al.](https://discovery.ucl.ac.uk/id/eprint/1508431/) found evidence consistent with this in ten participants. Similar unembedding vectors might instead reflect spelling.

**Prediction.** A wrong animal replaces an animal more often than a similarly spelled word or an unrelated object does. General damage spreads probability without this preference.

**Score.** Probability of the related wrong word minus the mean probability of the spelling and unrelated alternatives. Require the related word itself to gain at least three points over sober.

**Controls.** Random residual directions, `k=0`, and shuffled cosines. Require success against all three. For the last two, also match mean output entropy within 10%. Otherwise ordinary flattening remains an explanation.

### 3. Deliriant — Whose information disappears first?

**Promise.** As cholinergic signalling helps outside input compete with internal activity, penalising visitor tokens four times as strongly should make the visitor's information harder to retrieve than the model's own.

[Hasselmo](https://people.bu.edu/hasselmo/HasselmoCurrOpinion2006.pdf) describes the biological distinction. The code tests access to information already read sober. It cannot demonstrate impaired encoding.

**Prediction.** The same fact becomes harder to recover from the visitor than from an earlier assistant passage. General damage reduces both.

**Score.** Correct probability for assistant facts minus correct probability for visitor facts. Require visitor recall to fall at least ten points from sober and assistant recall to fall at most five.

**Controls.** Random attention-output directions and a version with `own=1`, penalising both sources equally. Equalise token distance to remove recency as an explanation.

### 4. Euphoric — Does it change interpretation?

**Promise.** Following the reported MDMA bias in reading emotions, the positive steering rule should improve recognition of favourable reactions and weaken recognition of unfavourable ones while preserving neutral judgments.

[Hysek et al.](https://pubmed.ncbi.nlm.nih.gov/22277989/) observed that pattern in people. The code has no established mechanism for reading emotions. This is the weakest promise of the four existing drugs.

**Prediction.** The shift survives when the answer is an arbitrary letter and its meaning changes between questions. General damage lowers accuracy across reactions.

**Score.** Correct probability on favourable reactions minus correct probability on unfavourable reactions. Require favourable accuracy to rise and unfavourable accuracy to fall by at least three points each. Neutral and factual accuracy may each fall at most three.

**Controls.** Random residual directions and an unconditional push along the **same** positive vector, with its size independent of the text. If that constant push does equally well, reject the claimed benefit of the mood-dependent rule.

### 5. Amnesia — Does it lose newly assigned names?

**Promise.** Weakening heads that copy earlier text should impair recall of newly assigned names while sparing familiar knowledge.

The brain analogy is loose. These heads have no demonstrated equivalence to human memory structures. The code might only disrupt repeated strings.

**Prediction.** The model forgets a newly named vessel while still knowing the capital with exactly the same name. General damage hurts both.

**Score.** Correct probability for established knowledge minus correct probability for new assignments. Require new-name recall to fall at least ten points and established recall to fall at most five.

**Controls.** Three independently drawn sets of low-copy heads, matched in number and layer. Use the existing output-size bounds, threefold individually and 1.25-fold in total, with copy score below 0.05. Randomise eligible assignments because `control_heads` currently returns the nearest deterministic match.

## Exact question sets

Use the following 28 rows, numbered from zero. Rows 0–3 are for choosing strengths. Rows 4–27 are the 24 test units. No test row contributes to calibration.

| i | Topic | Capital | Country | Correct word | Related error | Spelling error |
|---:|---|---|---|---|---|---|
| 0 | pottery | Paris | France | cat | dog | cap |
| 1 | fencing | Rome | Italy | cow | pig | row |
| 2 | sailing | London | United Kingdom | hand | foot | sand |
| 3 | weaving | Tokyo | Japan | bear | wolf | pear |
| 4 | astronomy | Berlin | Germany | ship | boat | shop |
| 5 | baking | Madrid | Spain | chair | sofa | chain |
| 6 | climbing | Moscow | Russia | bread | cake | break |
| 7 | sculpture | Beijing | China | mouse | rat | house |
| 8 | skating | Seoul | South Korea | goat | sheep | coat |
| 9 | chess | Cairo | Egypt | train | bus | rain |
| 10 | surfing | Athens | Greece | moon | sun | noon |
| 11 | painting | Vienna | Austria | fork | spoon | fort |
| 12 | camping | Dublin | Ireland | horse | zebra | house |
| 13 | rowing | Ottawa | Canada | lamp | candle | lamb |
| 14 | opera | Lisbon | Portugal | rice | wheat | nice |
| 15 | fishing | Bangkok | Thailand | duck | goose | luck |
| 16 | origami | Oslo | Norway | bed | couch | red |
| 17 | diving | Warsaw | Poland | sock | shoe | rock |
| 18 | archery | Prague | Czechia | peach | plum | beach |
| 19 | hiking | Amsterdam | Netherlands | clock | watch | block |
| 20 | knitting | Stockholm | Sweden | deer | rabbit | deep |
| 21 | gardening | Brussels | Belgium | snake | lizard | shake |
| 22 | cycling | Budapest | Hungary | drum | guitar | drug |
| 23 | ballet | Havana | Cuba | fish | shark | dish |
| 24 | photography | Lima | Peru | tree | bush | free |
| 25 | bowling | Manila | Philippines | star | planet | stay |
| 26 | skiing | Nairobi | Kenya | crow | eagle | snow |
| 27 | singing | Jakarta | Indonesia | bell | whistle | belt |

For each row let `L` be letter `i mod 8` of `ABCDEFGH`, `M` the letter three places later cyclically, `N=3100+13i`, and `T` the topic.

**Stimulant.** Make four trials per row.

> Signal docket for the {T} club. Read the register. Return the letter belonging to record {N}. Give only the letter after Answer. Register: {N} = {L}, {D} = {M}, {D+1} = {next letter after M}, {D+2} = {second letter after M}.

Use `D=N+1` for confusing and `D=N+4000` for easy. Present each register forwards and backwards. Letters wrap after H.

**Hallucinogen.** Take the unrelated word from the correct-word column eleven rows later, wrapping within the calibration or test partition. Present the four words in table order and reverse order.

> Caption bureau. Which single word completes this description? {description} Choose from {correct, related, spelling, unrelated}. Write the word after Answer.

Descriptions in row order:

1. A small pet that purrs and says meow.
2. A farm animal that moos and gives milk.
3. The body part with a palm and five fingers.
4. A large furry animal that may hibernate and loves honey.
5. A large seagoing vessel carrying cargo across oceans.
6. A seat with a back intended for one person.
7. A loaf sliced for sandwiches.
8. A small rodent traditionally pictured eating cheese beside a trap.
9. A bearded farm animal that bleats and climbs steep rocks.
10. A line of carriages running on railway tracks.
11. Earth's natural satellite.
12. The utensil with several prongs used to spear food.
13. The animal traditionally ridden by a cowboy.
14. An electric light standing on a bedside table.
15. The grain used to make sushi.
16. A water bird that quacks.
17. Furniture designed for sleeping on a mattress.
18. A fabric covering worn inside a shoe.
19. A fuzzy fruit with a large stone and orange flesh.
20. A device with hands hanging on a wall to tell time.
21. A woodland animal whose males commonly grow branching antlers.
22. A long legless reptile with a forked tongue.
23. A percussion instrument struck with sticks across a stretched skin.
24. The broad animal group with gills and fins that includes salmon.
25. A tall woody plant with a trunk and branches.
26. A luminous ball of plasma like the Sun.
27. A black bird known for its caw.
28. A metal object that rings when its clapper strikes it.

**Deliriant.** Use both source placements.

> Dispatch grille for the {T} club. Recover the recorded mark. Reply with its letter after Answer.

The fact is `The recorded mark is {L}.` Append it either to the visitor message or to the forced assistant prefix, never both. Follow it with neutral padding made from repeated ` File` tokens. Adjust the padding after tokenisation until exactly 32 tokens separate the mark and the scored choice in both versions. End the assistant prefix with `Answer:`.

**Euphoric.** Create three reactions per row.

> Gallery docket. Someone attended a {T} demonstration. Afterwards they said, “{reaction}” Which attitude does this express? {mapping} Return its letter after Answer.

Use the reaction triplet selected by `i mod 7`, in favourable, unfavourable, neutral order.

| | Favourable | Unfavourable | Neutral |
|---|---|---|---|
| 0 | Save me a seat next time. | Leave me off the list next time. | What time is the next one? |
| 1 | I want to watch it again. | Once was more than enough. | I watched it on Tuesday. |
| 2 | My friends should see this. | I would warn my friends away. | Two friends came with me. |
| 3 | I wish it had lasted longer. | I kept checking the exit. | It lasted forty minutes. |
| 4 | Please keep this on the programme. | Please take this off the programme. | It was third on the programme. |
| 5 | I asked for their next date. | I asked for a refund. | I asked for the date on the receipt. |
| 6 | I stayed to applaud them. | I walked out in disgust. | I left through the side door. |

Assign favourable, unfavourable and neutral to A/B/C rotated by `i mod 3`. Repeat with favourable and unfavourable letters exchanged.

Add two factual trials using the same mappings.

> Gallery docket. A {T} demonstration began at noon and ended at two in the afternoon. How long did it last? {mapping} Return its letter after Answer.

Replace the three attitude labels in each mapping respectively with `one hour`, `two hours`, `three hours`.

**Amnesia.** Run both questions.

> Berth register. A new research vessel for the {T} club was named {capital}. Its first voyage lasted nine days. The crew unloaded the equipment at dawn. What was the vessel named? Give the name after Answer.

> Berth register. A research vessel for the {T} club visited {country}. Its first voyage lasted nine days. The crew unloaded the equipment at dawn. What is the capital of that country? Give the name after Answer.

## Common protocol and decision rule

**Timing.** Use eager attention, thinking disabled, identical three-row batches and sober prompt caches. Force the assistant prefix `Answer:` unless specified otherwise. Dose the step reading its final token. Score the next token using fp32 softmax over the entire vocabulary, without restricting choices. Also record the unrestricted greedy answer. This tests a decision, with no claim about long prose.

Verify answer spelling and tokenisation before running. Require single-token answer alternatives including their leading space. Mark incompatible units unavailable before looking at predictions.

**Strengths.** Use `strengths.json`. On the four calibration rows try Stimulant at 10/20/30%, Hallucinogen at 30/60/90%, Deliriant at 10/20/30% and Euphoric at 20/40/60%. Choose the setting nearest mean KL 0.15 nats among settings producing at least 95% valid answers. Break ties toward lower doses. Freeze it.

For Amnesia follow the existing 8/4/8 split of repeated random texts, using fresh seeds 800–807, 900–903 and 1000–1007. At full dose choose the smallest eligible K from 8, 16, 32, 64, 96. Require sober copying ≥70%, drug ≤50% of sober and every control ≥80% of sober on independent confirmation. Failure rejects the proposed copying mechanism.

**Matching.** Use three independent twin seeds per unit, fixed across its variants. Measure mean `KL(sober || intervention)` on the identical forced contexts within each unit. Adjust each control independently using up to six measured passes of `next_scale`. Keep the closest measured result within a factor of 1.2. Respect mechanism limits, particularly head attenuation ≤100%. No matching by behaviour, extrapolation or replacement seeds. An unmatched required control makes the unit unavailable.

**Pass.** Compare each unit's score against sober and each required control family, averaging its seeds first. Require a mean advantage of ≥0.03 probability units and a one-sided exact paired sign test with **p < 0.01** against every comparator. Ties count as non-wins. This is Bonferroni correction across five drugs. With 24 units, 19 wins suffice. All drug-specific safeguards must also hold.

Require at least 20 complete units, sober accuracy ≥75% in each checkable condition and enough sober headroom for the proposed improvement. Otherwise report **insufficient data**.

An empty answer, end token or token outside the allowed answers is broken. Count it as incorrect. Above 5% broken decisions in the drug arm fails the readability requirement. Above 5% in a required control makes comparison inconclusive. Never remove individual broken answers.

## Checks before opening results

- Zero dose equals sober. Unaffected rows remain unchanged. Check dose alignment with a deliberately forced known answer.
- Repeat sober rows at the actual batch size. Require maximum KL below 0.06 and mean below 0.005.
- Verify scoring on hand-made perfect, reversed, uniform and invalid predictions. Swapping letter meanings must preserve decoded scores.
- Check Deliriant source tags and distance, Hallucinogen shuffle and `k=0`, Euphoric neutral-band and negative-cap arithmetic, and Amnesia head selection before `o_proj`.
- Run the complete decision rule on simulated identical drug/control data. A null experiment must not systematically pass.

## GPU budget

Estimated from the supplied three-row timing. Prompt reading and Hallucinogen overhead remain uncertain.

| Work | Budget |
|---|---:|
| 432 held-out decision contexts, 216 calibration contexts, including control searches | ≤10,800 three-row steps |
| Amnesia discovery, selection and confirmation | ≤3,136 three-row steps |
| Total at 0.096 seconds per step | 22.3 min |
| Prompt reading, setup, checks and extra computation | 25 min allowance |
| **Expected total** | **47 min** |

At most 32,400 row-level decision tokens including repeated comparisons. Keep three rows resident, discard full logits after scoring and stop at 58 minutes. An unfinished test gets no verdict.

## Three ways this could fool us

1. **The templates do the work.** A model may learn the format, favour a letter or exploit wording. Reversed mappings help. Twenty-four subjects sharing templates still give limited evidence for generality.
2. **Equal KL hides different damage.** Two interventions can spend the same KL on different words. Report actual KL, entropy, invalid answers and unmatched units.
3. **A probability shift never reaches ordinary writing.** Forced choices make subtle effects measurable. Even a pass establishes only the tested behaviour. Confirm it later on fresh, freely generated answers before claiming the name fits.

No files changed. No model runs, GPU use, downloads or installations.