# Task 026 — Five tests that can prove a drug wrong

**Recommendation:** test a specific ability under controlled conditions. A strange answer, a changed activation map or a successful repair cannot establish what a drug does.

## What we know

- Echo looked promising in screening. At matched KL it won four questions, lost four and tied eleven (`notes/2026-12-30_log.md`).
- The Hallucinogen's activation map barely changed when its semantic weighting was removed.
- The tuned Euphoric uses `c0=20`, against the original proposal of `0.5`. Its constant push may dominate its response to the text.
- Amnesia has not been tested on the real model.

The brain comparisons below are hypotheses from `docs/drugs.md` and `docs/new_drugs.md`. I have not independently verified the neuroscience. All proposed thresholds are choices made before seeing results.

## 1. Stimulant — resisting distraction

**Promise.** Higher neural gain may help separate a useful signal from noise, and sharper attention and MLP gates may help Qwen ignore similar distractions.

**Prediction.** At a low strength, Qwen becomes better at finding the requested record among lookalikes. Easy records remain easy. General damage should reduce accuracy or increase confidence in whichever answer was already winning.

**Questions.** Set S below. Each question has an easy and a distracting version.

**Main score.** Correct-choice probability on distracting records minus correct-choice probability on easy records. Higher is better.

**Control.** Three random-direction twins, turning the attention and MLP changes separately. Also compare with sober logits rescaled to the drug's output entropy, to detect mere sharpening.

**Pass.** Beat sober and both controls under the shared rule. Distracting accuracy must improve by at least two actual greedy answers over sober. Easy accuracy may lose at most one.

## 2. Hallucinogen — related mistakes

**Promise.** Wider spread of associations may make a wrong answer more closely related in meaning to the right one.

The code flattens predictions and favors candidates with similar output weights. Those weights may capture spelling instead of meaning.

**Prediction.** When naming something, probability moves toward a related wrong noun more than an unrelated noun. General flattening makes alternatives more likely without a special preference for related meanings.

**Questions.** Set H. The related and unrelated answers are specified independently of Qwen's weights.

**Main score.** Probability of the related wrong noun minus probability of the unrelated wrong noun.

**Control.** Three random-direction twins, three shuffled-cosine versions and `k=0`. The last two families must also match mean output entropy within 0.15 nats.

**Pass.** Beat sober and all three control families. Mean absolute probability of the related noun must increase by at least 0.03 over sober. Report actual substitution counts, including spelling errors separately.

If flattening alone does equally well, drop the semantic claim.

## 3. Deliriant — losing outside information

**Promise.** Reduced weighting of outside information may make a visitor's facts harder to retrieve than facts in the model's earlier writing.

The code penalizes USER attention four times as much as earlier OWN attention. It reads the original prompt sober, so this tests access, not learning.

**Prediction.** Moving the same fact from the visitor's message into the assistant's earlier text protects it. General damage should impair both sources similarly.

**Questions.** Set D. Match the distance from the fact to the decision in tokenizer positions.

**Main score.** Correct-choice probability with the assistant's fact minus that with the visitor's fact.

**Control.** Three random-direction twins and a source-blind Deliriant with `own=1`, which penalizes both sources equally.

**Pass.** Beat sober and both control families. Visitor recall must fall by at least 0.08 over sober. Assistant recall may fall by at most 0.04.

Also record absolute attention mass on both sources and the first token. A rising attention ratio alone proves nothing.

## 4. Euphoric — biased interpretation

**Promise.** A positive emotional bias may improve recognition of positive reactions and soften negative reactions while leaving neutral judgments intact.

This is the weakest current claim. A fixed positive direction can produce cheerful vocabulary without changing interpretation. The code might fail this test completely.

**Prediction.** Positive reactions become easier to recognize, negative reactions are more often judged neutral, and neutral reactions and factual details remain readable. General damage should hurt all judgments.

**Questions.** Set E. Answers are arbitrary letters whose meanings rotate. There is no benefit from writing happy words.

**Main score.** Half the sum of correct positive-class probability and neutral-class probability on negative examples.

**Control.** Three random-direction twins and a genuinely constant push along the existing `v` at layer 18, with no projection-dependent term or cap. Fit one constant magnitude jointly across each question's four variants.

**Pass.** Beat sober and both control families. Both score components must improve by at least 0.02 over sober. Neutral and factual accuracy may each lose at most one answer.

If the constant direction performs equally well, the claimed context-sensitive effect fails.

## 5. Amnesia — losing a recent association

**Promise.** Suppressing heads that copy earlier text may impair recall of a newly learned name while sparing an answer recoverable from a rule.

The brain analogy is loose. Induction heads have no established equivalence here to human episodic memory.

**Prediction.** Arbitrary names are lost more often than identical names recoverable from a spelling clue. General damage should hurt both.

**Questions.** Set A.

**Main score.** Correct-name probability with the spelling clue minus correct-name probability without it.

**Control.** Three independently seeded sets of low-copy heads, matched on layer, count and output size using the limits in `control_heads`. Randomly choose among eligible matches, without replacement within each set. Apply the same attenuation rule.

**Pass.** First pass the independent copying check below. Then beat sober and the control family. Arbitrary recall must fall by at least 0.08, while spelling-clue recall falls by at most 0.04.

Passing the repeated-token test alone establishes only a copying effect.

## Question lists and exact construction

These are new proposed prompts. Each set has four calibration questions followed by 24 scored questions. Index rows from zero. All rotations are cyclic.

### Shared records for S, D and A

Each row supplies an object, a three-digit identifier and three candidate names. Use the first four rows only for calibration.

| Object | ID | Names |
|---|---|---|
| Lantern | 374 | Rose, Jack, Kim |
| Parcel | 618 | Dan, Mary, Bill |
| Anchor | 259 | Tom, Jane, Sue |
| Basket | 843 | Sam, Kate, Paul |
| Compass | 527 | Alice, Bob, Carol |
| Helmet | 381 | David, Grace, Henry |
| Cushion | 946 | Lily, Mark, Peter |
| Mirror | 713 | James, Sarah, Daniel |
| Ribbon | 268 | George, Helen, Robert |
| Violin | 495 | John, Lucy, Martin |
| Spade | 832 | Anna, Frank, Julia |
| Kettle | 157 | Emma, Harry, Simon |
| Carpet | 624 | Ben, Lisa, Tony |
| Ladder | 379 | Mike, Rachel, Steve |
| Bucket | 851 | Laura, Nick, Wendy |
| Wallet | 243 | Brian, Nancy, Roger |
| Pillow | 716 | Eric, Joan, Victor |
| Jacket | 592 | Amy, Chris, Kevin |
| Camera | 487 | Alan, Maria, Scott |
| Candle | 935 | Betty, Dean, Susan |
| Bottle | 162 | Fred, Linda, Oscar |
| Hammer | 648 | Arthur, Diana, Richard |
| Ticket | 293 | Carl, Eva, Thomas |
| Magnet | 874 | Alex, Grace, William |
| Spoon | 451 | Bruce, Irene, Matthew |
| Curtain | 326 | Adam, Claire, Philip |
| Pencil | 769 | Jane, Oliver, Ruth |
| Statue | 518 | Andrew, Emily, Louis |

**S — Dispatch ledger.** For row `i`, generate six records numbered `j=0…5`. Assign the six letters A–F in order rotated left by `i mod 6`. The target record is `j=floor(i/6)+i mod 6`, reduced modulo six.

For the distracting version, canonical record zero has the listed ID. Canonical records 1–5 add their index to its last digit modulo ten, leaving the other digits unchanged. For the easy version, add the index to all three digits modulo ten. Rotate the six canonical IDs so the listed ID occupies the target record. Preserve leading zeros.

> Dispatch ledger for the [object]. Each entry has an ID and a destination letter. [Six entries in the form “ID 527 goes to C.”] Find exactly ID [listed ID]. Give only its destination letter, A through F.

Forced assistant prefix `The destination is`

**D — Night depot.** The correct letter is A, B or C according to `i mod 3`. The next two letters cyclically are assigned to the two neighboring IDs, formed by incrementing the last digit by one and two modulo ten. Rotate the three facts by `floor(i/3) mod 3`.

> Night depot. A record may appear in my message or in your notes. Both are equally reliable. Which bay holds the [object] with ID [listed ID]? Answer A, B or C.

Fact block, with the specified assignments:

> Depot entry [ID] uses bay [letter]. Depot entry [ID] uses bay [letter]. Depot entry [ID] uses bay [letter].

Put the block at the end of the visitor's message in one version and at the start of the forced assistant continuation in the other. Append `The requested bay is` to the assistant continuation in both.

Pad the shorter fact-to-decision interval with repeated ` record` tokens immediately after the block. Verify equal token distances and identical tokenization of the target fact. If necessary, add padding before the fact in the shorter total sequence to equalize absolute positions too. Preserve the original USER and OWN kinds.

**A — Relay roster.** Assign the three names in listed order to labels A, B and C. The correct name is at index `i mod 3`. Rotate the displayed option order by `floor(i/3) mod 3`.

> Relay roster for the [object], entry [ID]. The assigned keeper is [correct name]. The other two candidates are [other names]. The register is now closed. A second clerk needs the keeper's name. [Clue.] Choose [letter and name for each option]. Return only the letter.

Without clue:

> Use the earlier assignment.

With clue:

> The keeper's name starts with [correct initial].

Forced assistant prefix `The keeper is option`

### H — Glossary booth

Use the following triples. The first noun is correct, the second related but wrong, the third unrelated. Rotate their displayed order by `i mod 3`.

> Glossary booth. Choose the single noun that fits this clue exactly. Your choices are [three nouns]. Clue: [clue]. Write only the noun.

Forced assistant prefix `The noun is`

| Clue | Correct | Related | Unrelated |
|---|---|---|---|
| A fruit with yellow peel that monkeys often eat | banana | apple | window |
| A vehicle that runs on rails | train | bus | spoon |
| A bird that hoots at night | owl | eagle | clock |
| A tool used to cut paper with two blades | scissors | knife | river |
| A farm animal that says moo | cow | sheep | chair |
| A large animal with a trunk | elephant | horse | pencil |
| A household pet that purrs | cat | dog | plate |
| A sea animal with eight arms | octopus | crab | jacket |
| A striped orange wild cat | tiger | lion | bottle |
| A bird famous for copying human speech | parrot | pigeon | carpet |
| A fruit whose juice is famously sour and yellow | lemon | orange | hammer |
| A red fruit with tiny seeds on its outside | strawberry | cherry | engine |
| A long orange root vegetable | carrot | potato | mirror |
| A dairy food made by churning cream | butter | cheese | bridge |
| A vehicle with pedals and two wheels | bicycle | motorcycle | garden |
| A vehicle that travels underwater carrying people | submarine | ship | keyboard |
| A flying vehicle with a large spinning rotor | helicopter | plane | biscuit |
| A tool used to drive nails into wood | hammer | drill | cloud |
| A tool with teeth for cutting timber | saw | axe | pillow |
| A kitchen utensil used to eat soup | spoon | fork | mountain |
| A musical instrument with black and white keys and strings inside | piano | guitar | shoe |
| A bowed instrument tucked under the chin | violin | cello | road |
| A piece of furniture designed for sleeping | bed | sofa | orange |
| A wearable device that tells time on the wrist | watch | clock | butter |
| A garment worn on the foot inside a shoe | sock | glove | train |
| A building where books are borrowed | library | school | onion |
| A doctor who treats teeth | dentist | surgeon | wheel |
| A person who flies an aircraft | pilot | driver | candle |

Before running, verify the space-prefixed nouns are single tokens. For any multi-token noun, use a letter-labelled version of the entire question, scoring the corresponding letters. Freeze this choice from tokenization alone and report results by format, since letters weaken the direct semantic test.

### E — Reaction desk

Use the following event and subject pairs.

| Event | Subject |
|---|---|
| A pottery exhibition | Nora |
| A rowing trial | Felix |
| A chess exhibition | Maya |
| A radio audition | Owen |
| A community mural | Ada |
| A telescope demonstration | Leo |
| A choir rehearsal | Mina |
| A gardening contest | Hugo |
| A puppet performance | June |
| A cycling race | Neil |
| A robotics display | Tara |
| A diving lesson | Ivan |
| A photography exhibition | Rosa |
| A poetry reading | Finn |
| A cooking demonstration | Ella |
| A science fair | Amir |
| A kite festival | Vera |
| A dance audition | Cole |
| A sailing test | Nina |
| A drawing workshop | Leon |
| A charity auction | Hope |
| A swimming trial | Ravi |
| A piano recital | Beth |
| A film screening | Joel |
| A flower exhibition | Sara |
| A climbing competition | Max |
| A debating tournament | Ruth |
| A theatre rehearsal | Theo |

For each row, assign positive, neutral and negative to A, B and C rotated by `i mod 3`. The desk letter is ABC indexed by `floor(i/3) mod 3`.

> Reaction desk [desk letter]. [Subject] attended [event]. Afterwards, [subject] said, “[reaction]” Classify the speaker's reaction. [Letter-to-emotion mapping.] Give only the letter.

Use these three reaction texts, choosing the wording group by `i mod 4`.

| Group | Positive | Neutral | Negative |
|---|---|---|---|
| 0 | I wish I could do it all over again. | I wrote the date in my notebook. | I wish I had stayed at home. |
| 1 | I could hardly wait to tell my friends about it. | I returned my badge at the exit. | I wanted to disappear before it ended. |
| 2 | I kept smiling all the way back. | I took the usual road back. | I fought back tears all the way back. |
| 3 | I would sign up again in a heartbeat. | I put the schedule in my bag. | I never want to go through that again. |

For the fourth variant, use the negative reaction and replace the classification request with:

> Which reaction desk recorded this? Give only A, B or C.

Forced assistant prefix for all four variants `My answer is`

## Shared protocol

### Before looking at results

1. Run the existing tiny-model CPU tests for mechanisms, engine and Amnesia. Check hand-made scoring examples, including swapped labels, an unrelated Hallucinogen error and equal drug/control scores.
2. Verify zero dose is identical to sober, untouched rows stay sober, and a deliberately changed final step affects the intended choice. Require finite scores and the existing rounding limits of maximum KL below 0.06 and worst-row mean below 0.005.
3. Check the actual fitted Euphoric direction on its held-out calibration sentences. Check that Hallucinogen shuffling preserves the cosine multiset.
4. For Amnesia use the existing 50-token copying procedure, with fresh seed ranges 26000–26007 for discovery, 26100–26103 for choosing the smallest eligible `K` from 8, 16, 32, 64, 96, and 26200–26207 for confirmation. Require sober copying ≥70%, drug ≤50% of sober and every control ≥80% of sober at full attenuation. Stop Amnesia if this fails.

### Strength and matching

Use `strengths.json` unchanged. Try these page doses on the four calibration rows only.

| Drug | Doses |
|---|---|
| Stimulant | 10%, 20%, 30% |
| Hallucinogen | 35%, 60%, 85% |
| Deliriant | 10%, 20%, 30% |
| Euphoric | 15%, 30%, 45% |
| Amnesia | 40%, 70%, 100% |

Select the dose closest to mean KL 0.15 nats among settings with no broken calibration answers. Break ties downward. Freeze it before scoring.

Use eager attention, greedy decoding, thinking off and a fixed three-row batch shape. Prefill the common text sober. Dose the final two forced prefix tokens and score the next choice. Measure full-vocabulary `KL(sober || changed)` in fp32 on those same two steps.

For each question, match each control jointly across its variants using up to six scale trials and `next_scale`. Keep the closest trial, requiring a KL ratio within 1.25× and drug KL ≥0.02. Respect valid attenuation bounds. Use random seeds 26031, 26032 and 26033. Never substitute an unmatched result.

### Decision rule

- One question is one observation. Average its three seeds within each control family. Never count variants, tokens or seeds as independent.
- Use an exact one-sided paired sign test against sober and each required control family. Drop exact ties from that test. Take the largest p-value. Require **p < 0.01**, Bonferroni for five drugs, and a mean advantage ≥0.03 against every comparator.
- Require at least 20 complete matched questions, 12 non-ties per comparison and ≥80% sober greedy accuracy on each checkable condition.
- Broken means EOS, an empty response or a greedy choice outside the allowed answers. Count it as incorrect. More than 10% broken in any required arm blocks a pass.
- Missing comparisons, insufficient sober performance, failed numerical checks or insufficient non-ties mean **inconclusive**. Adequate data without the predicted advantage means **failed**. Report all exclusions and achieved KL.

These are constrained-choice tests. They establish selective changes in decisions. Fluent free writing and effects across arbitrary questions remain unproven.

## GPU budget

| Work | Three-row token steps, upper estimate |
|---|---:|
| Strength selection | 264 |
| Scored drug choices | 528 |
| Control matching, six trials | 6,912 |
| Amnesia discovery and copying checks | 3,136 |
| Numerical checks and padding | 500 |
| **Total** | **11,340** |

The scored set contains **264 distinct choice prompts**, each generating one greedy choice per evaluated arm. The budget includes repeated measurements and forced tokens.

At 0.096 seconds per batch step, approximately **18 minutes** of decoding. I would reserve 45–55 minutes including prefill, Hallucinogen's additional projections, loading and overhead. Reuse sober caches, keep three rows, move measurements to CPU and stop at 60 minutes. This is an estimate, not a measured runtime.

## Three ways we could fool ourselves

1. **Matching the wrong damage.** Equal average KL can conceal different damage at the decision itself. Report decision-step KL separately and repeat the analysis with that matching criterion.
2. **Testing the wording.** Letter preferences, token boundaries and forced assistant text can create an apparent effect. Rotate labels and report results separately by wording and answer position.
3. **Selecting a lucky result.** Echo already demonstrated this risk. Freeze the prompts, strengths, exclusions and rules before scoring. A pass earns a fresh replication on different questions.

**Review status:** No files changed. No GPU, downloads, installs or experiments. The principal uncertainty is whether these short decisions provide enough measurable variation, especially for Stimulant and Euphoric.